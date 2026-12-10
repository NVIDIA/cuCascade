/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/config.hpp>
#include <cucascade/io/datasource_factory.hpp>
#include <cucascade/io/rest/rest_reactor.hpp>
#include <cucascade/io/scan_cache.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/config.hpp>
#include <cucascade/memory/numa_region_pinned_host_allocator.hpp>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cucascade::io {

namespace {

constexpr std::size_t pool_bytes = 128UL << 20;  // size of one pinned pool

/// The NUMA node of the current CUDA device, or -1 if it cannot be found.
int current_device_numa_node()
{
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    CUCASCADE_LOG_WARN("scan_cache: no current CUDA device; leaving cache placement to the driver");
    return -1;
  }
  auto const node = memory::gpu_numa_node(device);
  if (node < 0) {
    CUCASCADE_LOG_WARN(
      "scan_cache: NUMA node of GPU {} is unknown; leaving cache placement to the driver", device);
  }
  return node;
}

/// Throw unless @p value is a share in [0, 1]; NaN is not.
void check_fraction(double value, char const* name)
{
  if (!(value >= 0.0 && value <= 1.0)) {
    throw std::invalid_argument(std::string{"scan_cache: "} + name + " must be in [0, 1]");
  }
}

}  // namespace

struct scan_cache::state {
  std::unique_ptr<cucascade::memory::memory_reservation_manager> memory;
  std::unique_ptr<io_context_registry> registry;
  std::shared_ptr<ioctx> context;
  std::shared_ptr<column_admission> admission;
  std::unique_ptr<object_cache> objects;
  /// The version each path was last opened at (its @c identity_cache_key), for objects with a
  /// strong tag: which version a registered layout describes. Never held while taking the
  /// admission policy's lock, which the policy holds while it calls back into here.
  std::mutex versions_mtx;
  std::unordered_map<std::string, std::string> version_of;

  /// Drop the layout registered for @p path, which describes @p version of it, and let that
  /// version's chunks age out: they are no longer charged to the budget.
  void forget_version(std::string const& path, std::string const& version)
  {
    auto const released = admission->forget_layout(path);
    if (!released.empty()) { context->cache()->lower_eviction_priority(version, released); }
  }

  state()                        = default;
  state(state const&)            = delete;
  state& operator=(state const&) = delete;
  ~state()
  {
    if (context) { context->shutdown_cache(); }
  }
};

scan_cache::scan_cache(scan_cache_config const& cfg) : _state(std::make_shared<state>())
{
  if (cfg.cache_bytes == 0) {
    throw std::invalid_argument("scan_cache: cache_bytes must be positive");
  }
  // Check everything the cache would reject before pinning memory and starting the REST context.
  auto const max_block_bytes = cache::chunk_state::max_chunk_bytes();
  if (cfg.block_bytes == 0 || (cfg.block_bytes & (cfg.block_bytes - 1)) != 0 ||
      cfg.block_bytes > max_block_bytes) {
    throw std::invalid_argument("scan_cache: block_bytes must be a power of two of at most " +
                                std::to_string(max_block_bytes) + " bytes");
  }
  if (cfg.cache_bytes < cfg.block_bytes) {
    throw std::invalid_argument("scan_cache: cache_bytes must hold at least one block");
  }
  check_fraction(cfg.eviction_threshold, "eviction_threshold");
  check_fraction(cfg.eviction_batch, "eviction_batch");
  check_fraction(cfg.admission_budget, "admission_budget");
  if (cfg.eviction_batch == 0.0) {
    throw std::invalid_argument("scan_cache: eviction_batch must be positive");
  }

  cucascade::memory::host_memory_space_config host;
  host.numa_id         = cfg.numa_node ? *cfg.numa_node : current_device_numa_node();
  host.memory_capacity = cfg.cache_bytes;
  // The default 0.9 would make only 90% of the cache usable.
  host.reservation_limit_fraction = 1.0;
  host.block_size                 = cfg.block_bytes;
  // Pin the whole cache now. A pool that grows on demand makes every cached read wait for it. Split
  // the blocks evenly across pools of at most 128 MiB, so the pools pin the cache size rounded up
  // to fewer than one block per pool, not to a whole pool.
  auto const blocks          = (cfg.cache_bytes + cfg.block_bytes - 1) / cfg.block_bytes;
  auto const max_pool_blocks = pool_bytes / cfg.block_bytes;
  host.initial_number_pools  = (blocks + max_pool_blocks - 1) / max_pool_blocks;
  host.pool_size             = (blocks + host.initial_number_pools - 1) / host.initial_number_pools;
  host.initial_pool_threads  = cfg.pinning_threads;
  // The pool dies with the last reader, so other components must not borrow from it.
  host.share_host_pool = false;
  std::vector<cucascade::memory::memory_space_config> spaces;
  spaces.emplace_back(host);
  _state->memory =
    std::make_unique<cucascade::memory::memory_reservation_manager>(std::move(spaces));

  io_config config;
  config.backend                           = io_backend::native;
  config.rest_n_reactors                   = cfg.reactors;
  config.rest                              = cfg.rest;
  config.cache.mode                        = cache::cache_mode::cucs;
  config.cache.eviction                    = cache::eviction_policy::lru;
  config.cache.eviction_threshold_fraction = cfg.eviction_threshold;
  config.cache.eviction_batch_fraction     = cfg.eviction_batch;
  config.cache.max_merged_fill_bytes       = cfg.rest.max_segment_bytes;
  config.object_store                      = cfg.object_store;
  config.apply_cache_mode();

  _state->registry = std::make_unique<io_context_registry>(config, *_state->memory);
  _state->context  = _state->registry->make_ioctx(io_context_type::restful);
  auto& context    = _state->context;
  if (!context) {
    throw std::runtime_error(
      "scan_cache: could not create the REST io context (check endpoint, region and credentials)");
  }
  context->start();
  if (config.cache.use_fs_cache()) {
    context->initialize_cache(*_state->memory, config.cache, nullptr);
  }
  if (context->cache() == nullptr) {
    throw std::runtime_error("scan_cache: could not create the prefetching cache (see the log)");
  }

  // The footer bytes a probe saved are the memory an opened handle holds. Without a strong tag
  // the reads are not conditional, so such a handle must not be reused.
  _state->objects = std::make_unique<object_cache>(
    cfg.footer_cache_bytes,
    [](io_object const& object) {
      auto const* rest = dynamic_cast<rest::rest_io_object const*>(&object);
      return rest != nullptr && rest->stash() ? rest->stash()->size() : std::size_t{0};
    },
    [](io_object const& object) { return object.validation_tag_is_strong(); });

  // Uncached device reads stage in the same pinned pool, up to one segment per GET, and only the
  // share above the eviction threshold is kept free for them.
  auto const headroom = static_cast<double>(cfg.cache_bytes) * (1.0 - cfg.eviction_threshold);
  auto const staging  = static_cast<double>(cfg.reactors * cfg.rest.max_segment_bytes);
  if (headroom < staging) {
    CUCASCADE_LOG_WARN(
      "scan_cache: {} bytes above the eviction threshold cannot stage one {}-byte segment per "
      "reactor; uncached device reads may fail when the cache is full",
      static_cast<std::size_t>(headroom),
      cfg.rest.max_segment_bytes);
  }

  _state->admission = std::make_shared<column_admission>(column_admission_config{
    .budget_bytes =
      static_cast<std::size_t>(static_cast<double>(cfg.cache_bytes) * cfg.admission_budget),
    .chunk_bytes     = context->cache()->chunk_size(),
    .min_chunk_bytes = cfg.min_advise_bytes});
}

scan_cache::~scan_cache() = default;

std::unique_ptr<advising_reader> scan_cache::open(std::string const& path)
{
  // An open resolves the file's size, version tag and footer with one request. The handle is kept,
  // so reopening needs none. The REST reactor sends the tag as If-Match on every data read, so a
  // read of an object overwritten since fails instead of mixing versions; the handle and the
  // file's layout are then dropped, and the next open asks for the current version. Chunks are
  // cached by version, so those of the old version are not read again.
  auto object = _state->objects->find_or_open(
    path, [&] { return _state->context->open_io_object(path, open_hint::parquet_footer_probe); });
  if (object->validation_tag_is_strong()) {
    // A new version of a path that was opened before: the registered layout describes the old one.
    auto version = object->identity_cache_key();
    std::string previous;
    {
      std::lock_guard lock(_state->versions_mtx);
      auto& recorded = _state->version_of[path];
      if (recorded != version) { previous = std::exchange(recorded, std::move(version)); }
    }
    if (!previous.empty()) { _state->forget_version(path, previous); }
  }
  // The reader's context shares ownership of the whole cache, so the reader may outlive this
  // object. The aliasing pointer keeps `state` alive, not the context alone: it is safe only while
  // everything the context borrows (the reservation manager, the registry) is owned by `state`.
  return std::make_unique<advising_reader>(
    std::shared_ptr<ioctx>(_state, _state->context.get()),
    std::move(object),
    _state->admission,
    reader_hooks{
      .on_object_changed =
        [state = _state, path](io_object const& changed) {
          state->objects->forget(path, changed);
          // Only if the layout still describes this version: a reader of an older version can
          // fail after a newer one was opened and registered.
          auto const version = changed.identity_cache_key();
          {
            std::lock_guard lock(state->versions_mtx);
            auto const it = state->version_of.find(path);
            if (it == state->version_of.end() || it->second != version) { return; }
            state->version_of.erase(it);
          }
          state->forget_version(path, version);
        },
      .on_released =
        [state = _state](std::string const& released_path, std::span<byte_range const> ranges) {
          std::string version;
          {
            std::lock_guard lock(state->versions_mtx);
            auto const it = state->version_of.find(released_path);
            if (it == state->version_of.end()) { return; }
            version = it->second;
          }
          state->context->cache()->lower_eviction_priority(version, ranges);
        }});
}

void scan_cache::register_layout(std::string const& path,
                                 std::string const& table,
                                 std::vector<std::string> const& columns,
                                 std::span<std::uint32_t const> column_of_chunk,
                                 std::span<std::uint64_t const> offsets,
                                 std::span<std::uint64_t const> sizes)
{
  _state->admission->register_layout(path, table, columns, column_of_chunk, offsets, sizes);
}

std::vector<column_stats> scan_cache::stats() const { return _state->admission->stats(); }

std::string scan_cache::summary() const { return _state->context->cache()->summary(); }

cache::fs_cache::counters_snapshot scan_cache::counters() const
{
  return _state->context->cache()->counters();
}

}  // namespace cucascade::io
