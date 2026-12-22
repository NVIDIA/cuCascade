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

#include <cucascade/io/file/driver_sets.hpp>
#include <cucascade/io/file/io_executor.hpp>
#include <cucascade/io/uri_parser.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/topology_discovery.hpp>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

namespace cucascade::io::file {
namespace {

/// What the calling thread said of itself (see io_executor::register_thread).
thread_local int thread_gpu   = -1;
thread_local int thread_index = -1;

[[nodiscard]] std::vector<staging_arena_manager::node> accounts(io_executor_options const& options)
{
  std::vector<staging_arena_manager::node> nodes;
  nodes.reserve(options.nodes.size());
  for (auto const& n : options.nodes) {
    nodes.push_back({n.numa, n.ticket_bytes});
  }
  return nodes;
}

/// The name of the worker of the set of @p key: its GPU and thread, or its NUMA node.
[[nodiscard]] std::string thread_name(std::string_view kind, std::tuple<int, int, int> const& key)
{
  auto const [gpu, numa, index] = key;
  std::string name{kind};
  name += gpu >= 0 ? "g" + std::to_string(gpu) : "n" + std::to_string(numa);
  if (index >= 0) { name += "t" + std::to_string(index); }
  return name;
}

/// Whether the host's GDS setup has a direct path for files of the file system of @p storage.
[[nodiscard]] bool gds_reads(memory::gds_setup_info const& gds,
                             memory::path_storage_info const& storage)
{
  if (!gds.kernel_path_present() || gds.force_compat_env ||
      storage.status != memory::path_storage_status::ok) {
    return false;
  }
  auto const denied = [](std::vector<std::string> const& list, std::string const& what) {
    return std::find(list.begin(), list.end(), what) != list.end();
  };
  auto const& fs       = storage.filesystem_type;
  auto const& settings = gds.cufile_json.settings;
  if (denied(settings.denied_filesystems, fs) ||
      denied(settings.denied_mounts, storage.mount_point)) {
    return false;
  }
  if (fs == "ext4" || fs == "xfs") { return storage.all_devices_nvme(); }
  if (fs == "gpfs") { return gds.gpfs_client_loaded; }
  if (fs == "lustre") { return gds.lustre_client_loaded; }
  if (fs == "wekafs") { return gds.wekafs_client_loaded; }
  if (fs == "beegfs") { return gds.beegfs_client_loaded; }
  if (fs == "nfs" || fs == "nfs4") { return gds.nfs_rdma_loaded; }
  return false;
}

}  // namespace

io_executor::io_executor(io_executor_options options)
  : _options(std::move(options)), _staging(accounts(_options)), _pressure(_options.nodes.size())
{
  if (_options.nodes.empty()) { throw std::invalid_argument("io_executor: no NUMA node"); }
  for (auto const& g : _options.gpus) {
    if (node(g.numa).staging == nullptr) {
      throw std::invalid_argument("io_executor: a GPU on a node without staging");
    }
  }
  if (_options.object_store.authorizer != nullptr) { _stores.push_back(_options.object_store); }
  _remover->_io = this;
}

io_executor::~io_executor()
{
  std::lock_guard const lock{_remover->_lock};
  _remover->_io = nullptr;
}

exec::semi_future<void> io_executor::remove(std::string const& uri, int store)
{
  auto object = parse(uri);
  if (object.scheme != "s3") {
    throw std::invalid_argument("io_executor: " + uri + " is not an object");
  }
  return s3_set(set_key{-1, _options.nodes.front().numa, -1}, store)
    ->remove(std::move(object.host), std::move(object.path));
}

void object_remover::remove(std::string const& uri, int store) noexcept
{
  bool counted = false;
  try {
    // Never under the lock when the callback is installed: it runs here, and takes the lock,
    // when the deletion is over already.
    std::optional<exec::semi_future<void>> removal;
    {
      std::lock_guard const lock{_lock};
      if (_io == nullptr) { return; }
      removal.emplace(_io->remove(uri, store));
      ++_pending;
      counted = true;
    }
    std::move(*removal).install_callback(
      [self = shared_from_this(), uri](exec::try_t<void>&& removed) noexcept {
        if (removed.has_exception()) { CUCASCADE_LOG_WARN("io_executor: {} was not removed", uri); }
        self->settled();
      });
  } catch (std::exception const& error) {
    CUCASCADE_LOG_WARN("io_executor: {} was not removed: {}", uri, error.what());
    if (counted) { settled(); }
  }
}

void object_remover::settled() noexcept
{
  std::lock_guard const lock{_lock};
  if (--_pending == 0) { _idle.notify_all(); }
}

bool object_remover::drain(std::chrono::milliseconds timeout)
{
  std::unique_lock lock{_lock};
  return _idle.wait_for(lock, timeout, [this] { return _pending == 0; });
}

void io_executor::register_thread(int gpu, int index) noexcept
{
  thread_gpu   = gpu;
  thread_index = index;
}

int io_executor::numa_of_gpu(int gpu) const
{
  for (auto const& g : _options.gpus) {
    if (g.device == gpu) { return g.numa; }
  }
  throw std::invalid_argument("io_executor: no GPU " + std::to_string(gpu));
}

io_executor_options::host_node const& io_executor::node(int numa) const
{
  for (auto const& n : _options.nodes) {
    if (n.numa == numa) { return n; }
  }
  throw std::invalid_argument("io_executor: no NUMA node " + std::to_string(numa));
}

std::atomic<std::uint64_t>* io_executor::pressure(int numa) noexcept
{
  for (std::size_t i = 0; i < _options.nodes.size(); ++i) {
    if (_options.nodes[i].numa == numa) { return &_pressure[i]; }
  }
  return nullptr;
}

local_driver_set* io_executor::local_set(set_key const& key)
{
  std::lock_guard const lock{_sets_lock};
  auto& set = _local[key];
  if (set == nullptr) {
    auto const [gpu, numa, index] = key;
    local_set_options options;
    options.device        = gpu;
    options.numa          = numa;
    options.staging       = node(numa).staging;
    options.staging_slots = _options.staging_slots;
    options.chunk_bytes   = _options.chunk_bytes;
    options.pressure      = pressure(numa);
    options.depth         = _options.ring_depth;
    options.thread.name   = thread_name("io", key);
    set                   = std::make_unique<local_driver_set>(std::move(options));
  }
  return set.get();
}

gds_driver_set* io_executor::gds_set(set_key const& key)
{
  std::lock_guard const lock{_sets_lock};
  auto& set = _gds[key];
  if (set == nullptr) {
    gds_set_options options;
    options.device        = std::get<0>(key);
    options.lanes         = _options.cufile_lanes;
    options.staging_slots = _options.cufile_slots;
    options.slot_bytes    = _options.cufile_slot_bytes;
    options.thread.name   = thread_name("gds", key);
    set                   = std::make_unique<gds_driver_set>(std::move(options));
  }
  return set.get();
}

int io_executor::add_store(driver::rest_options store)
{
  if (store.authorizer == nullptr) {
    throw std::invalid_argument("io_executor: a store without an authorizer");
  }
  std::lock_guard const lock{_sets_lock};
  _stores.push_back(std::move(store));
  return static_cast<int>(_stores.size() - 1);
}

s3_driver_set* io_executor::s3_set(set_key const& key, int store)
{
  std::lock_guard const lock{_sets_lock};
  if (store < 0 || static_cast<std::size_t>(store) >= _stores.size()) {
    throw std::invalid_argument("io_executor: no S3 store " + std::to_string(store));
  }
  auto& set = _s3[{key, store}];
  if (set == nullptr) {
    auto const [gpu, numa, index] = key;
    s3_set_options options;
    options.device             = gpu;
    options.numa               = numa;
    options.staging            = node(numa).staging;
    options.chunk_bytes        = _options.object_chunk_bytes;
    options.staging_slots      = _options.object_staging_slots;
    options.staging_keep_bytes = _options.object_staging_keep_bytes;
    options.pressure           = pressure(numa);
    options.rest               = _stores[static_cast<std::size_t>(store)];
    if (options.rest.thread.name.empty()) { options.rest.thread.name = thread_name("s3", key); }
    set = std::make_unique<s3_driver_set>(std::move(options));
  }
  return set.get();
}

driver::rest_reader& io_executor::object_reader(int store, int numa)
{
  if (numa < 0) { numa = thread_gpu >= 0 ? numa_of_gpu(thread_gpu) : _options.nodes.front().numa; }
  static_cast<void>(node(numa));
  return s3_set(set_key{-1, numa, -1}, store)->host_reader();
}

store_kind io_executor::warmup(std::string const& path, int store)
{
  constexpr std::string_view s3{"s3://"};
  if (path.starts_with(s3)) {
    auto const rest = std::string_view{path}.substr(s3.size());
    std::string const bucket{rest.substr(0, rest.find('/'))};
    if (bucket.empty()) { throw std::invalid_argument("io_executor: " + path + " has no bucket"); }
    std::vector<s3_driver_set*> sets;
    for (auto const& n : _options.nodes) {
      sets.push_back(s3_set(set_key{-1, n.numa, -1}, store));
    }
    {
      std::lock_guard const lock{_sets_lock};
      for (auto const& [key, set] : _s3) {
        if (key.second == store && std::find(sets.begin(), sets.end(), set.get()) == sets.end()) {
          sets.push_back(set.get());
        }
      }
    }
    for (auto* const set : sets) {
      set->host_reader().warm(bucket);
    }
    return store_kind::s3;
  }
  constexpr std::string_view file{"file://"};
  std::string_view local{path};
  if (local.starts_with(file)) {
    local.remove_prefix(file.size());
  } else if (local.find("://") != std::string_view::npos) {
    throw std::invalid_argument("io_executor: " + path + " is neither an object nor a file");
  }
  return gds_reads(memory::process_topology().gds,
                   memory::topology_discovery::discover_storage_for_path(local))
           ? store_kind::gds
           : store_kind::local;
}

io_handle io_executor::acquire_ticket(io_capabilities capabilities,
                                      io_intent intent,
                                      io_priority priority,
                                      std::size_t byte_size,
                                      std::size_t n_request,
                                      placement where,
                                      std::stop_token stop)
{
  // A job of host memory only runs on its NUMA node's set unless it names a GPU.
  if (where.gpu < 0 && capabilities != io_capabilities::HOST) { where.gpu = thread_gpu; }
  if (where.gpu < 0 && capabilities != io_capabilities::HOST) {
    throw std::invalid_argument("io_executor: device memory without a GPU");
  }
  if (where.gpu >= 0) {
    where.numa = numa_of_gpu(where.gpu);
  } else if (where.numa < 0) {
    where.numa = thread_gpu >= 0 ? numa_of_gpu(thread_gpu) : _options.nodes.front().numa;
  }
  auto const own = priority == io_priority::TASK && where.gpu >= 0 && where.gpu == thread_gpu;
  set_key const key{where.gpu, where.numa, own ? thread_index : -1};
  local_driver_set* local = nullptr;
  s3_driver_set* s3       = nullptr;
  gds_driver_set* gds     = nullptr;
  if (where.kind == store_kind::s3) {
    s3 = s3_set(key, where.store);
  } else {
    local = local_set(key);
    // Only device memory is read through cuFile: a job of host memory is a local one.
    if (where.kind == store_kind::gds && where.gpu >= 0) { gds = gds_set(key); }
  }

  auto const waits = priority == io_priority::PREFETCHING;
  auto staging =
    _staging.reserve({where.kind, where.fs_type, intent, capabilities, byte_size, n_request, 0},
                     where.numa,
                     waits,
                     stop);
  if (waits && stop.stop_requested()) {
    throw std::system_error(std::make_error_code(std::errc::operation_canceled),
                            "io_executor: ticket");
  }
  return {capabilities, intent, priority, where, std::move(staging), local, s3, gds};
}

std::unique_ptr<io_context> io_executor::acquire_io_context(io_handle ticket)
{
  return std::make_unique<io_context>(std::move(ticket));
}

}  // namespace cucascade::io::file
