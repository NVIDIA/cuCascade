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

#include <cucascade/io/advising_reader.hpp>
#include <cucascade/io/details/std_future.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/rest/rest_reactor.hpp>
#include <cucascade/log/logging.hpp>

#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

namespace cucascade::io {

advising_reader::advising_reader(std::shared_ptr<ioctx> context,
                                 std::shared_ptr<io_object> object,
                                 std::shared_ptr<column_admission> admission,
                                 std::size_t min_advise_bytes,
                                 reader_hooks hooks)
  : _context(std::move(context)),
    _object(std::move(object)),
    _admission(std::move(admission)),
    _min_advise_bytes(min_advise_bytes),
    _hooks(std::move(hooks))
{
  if (!_context || !_object || !_admission) {
    throw std::invalid_argument("advising_reader: context, object and admission must not be null");
  }
}

advising_reader::~advising_reader() = default;

std::size_t advising_reader::size() const { return _object->size(); }

bool advising_reader::supports_device_read() const { return _context->supports_device_read(); }

std::unique_ptr<cache::cache_handle> advising_reader::route(std::size_t offset,
                                                            std::size_t size,
                                                            bool wait_for_eviction,
                                                            bool host)
{
  if (_min_advise_bytes == 0) { return nullptr; }
  auto* cache = _context->cache();
  if (cache == nullptr || !_context->can_use_fs_cache()) { return nullptr; }
  // A host read inside the footer bytes the open saved is served from them without a request.
  // Advising it would fetch those bytes again to fill cache chunks.
  if (auto const* rest = dynamic_cast<rest::rest_io_object const*>(_object.get());
      host && rest != nullptr && rest->stash_covers(offset, size)) {
    return nullptr;
  }
  auto const& path = _object->object_path();
  if (size < _min_advise_bytes) {
    // Not worth caching, but a column read in small pieces is still read.
    _admission->record(path, offset, size, _object->size());
    return nullptr;
  }
  auto const advice = _admission->advise(path, offset, size, _object->size());
  // Chunks of replaced columns keep the priority of their last read until it is lowered, and would
  // outlive the chunks admitted in their place.
  for (auto const& released : advice.released) {
    auto const object = released.path == path ? _object
                        : _hooks.find_object  ? _hooks.find_object(released.path)
                                              : nullptr;
    if (object) { cache->lower_eviction_priority(*object, released.ranges); }
  }
  if (advice.ranges.empty()) { return nullptr; }
  // A read of chunks that are all cached needs no request: one per read would leave a record per
  // read for the evictor to track while the chunks stay cached.
  if (cache->refresh_if_cached(*_object, advice.ranges, advice.eviction_priority)) {
    return nullptr;
  }

  // An empty handle means the cache had no new work to enqueue (every range coalesced with an
  // existing request): the read then goes through the cache without one. Only the admitted ranges
  // are filled: bridging the gap between two of them would cache bytes the policy refused.
  auto handle = cache->initiate_prefetching_request(
    *_object, advice.ranges, std::nullopt, advice.eviction_priority, /*bridge_gaps=*/false);
  if (!handle) { return nullptr; }
  if (auto const prepared = cache->prepare(handle, wait_for_eviction);
      prepared != cache::prepare_result::prepared) {
    CUCASCADE_LOG_DEBUG("advising_reader: {} [{}, +{}) advised but not staged ({})",
                        path,
                        offset,
                        size,
                        static_cast<int>(prepared));
  }
  return std::make_unique<cache::cache_handle>(std::move(handle));
}

std::future<std::size_t> advising_reader::report_changes(std::future<std::size_t> read) const
{
  if (!_hooks.on_object_changed) { return read; }
  // Still deferred, and dropping it still joins the read: that drops `read`. Captures are destroyed
  // last first, so `read` is joined before `on_changed` can release the cache it reads through.
  return std::async(
    std::launch::deferred,
    [on_changed = _hooks.on_object_changed, object = _object, read = std::move(read)]() mutable {
      try {
        return read.get();
      } catch (object_changed_error const&) {
        on_changed(*object);
        throw;
      }
    });
}

std::size_t advising_reader::host_read(std::size_t offset, std::size_t size, std::uint8_t* dst)
{
  auto const handle = route(offset, size, /*wait_for_eviction=*/true, /*host=*/true);
  try {
    return std::move(_context->host_read_async(*_object, offset, size, dst, handle.get())).get();
  } catch (object_changed_error const&) {
    if (_hooks.on_object_changed) { _hooks.on_object_changed(*_object); }
    throw;
  }
}

std::future<std::size_t> advising_reader::host_read_async(std::size_t offset,
                                                          std::size_t size,
                                                          std::uint8_t* dst)
{
  auto const handle = route(offset, size, /*wait_for_eviction=*/false, /*host=*/true);
  return report_changes(bridge_semi_to_std(
    [&] { return _context->host_read_async(*_object, offset, size, dst, handle.get()); }));
}

std::future<std::size_t> advising_reader::device_read_async(std::size_t offset,
                                                            std::size_t size,
                                                            std::uint8_t* dst,
                                                            ::cuda::stream_ref stream)
{
  auto const handle = route(offset, size, /*wait_for_eviction=*/false, /*host=*/false);
  return report_changes(bridge_semi_to_std([&] {
    return _context->device_read_async(*_object, offset, size, dst, stream, handle.get());
  }));
}

}  // namespace cucascade::io
