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

#include "managed_execution.hpp"

#include <cucascade/io/execution/request_state.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/reactor_affinity.hpp>
#include <cucascade/io/templated_ioctx.hpp>

#include <algorithm>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <variant>

namespace cucascade::io {
namespace {

/// One public read: the parts it was split into and what they delivered.
struct read_join {
  exec::promise<std::size_t> promise;
  std::mutex mutex;
  std::size_t pending{1};  ///< parts still running, plus one while the read is being submitted
  std::size_t bytes{0};
  std::size_t expected{0};
  std::exception_ptr error;
  /// Stand-ins for per-thread default streams: alive until the last copy on them retired.
  std::vector<std::shared_ptr<void>> streams;
};

/// A part is over; the read settles with the last one.
void part_done(std::shared_ptr<read_join> const& join,
               std::size_t bytes,
               std::exception_ptr error) noexcept
{
  {
    std::lock_guard const lock(join->mutex);
    join->bytes += bytes;
    if (error != nullptr && join->error == nullptr) { join->error = std::move(error); }
    if (--join->pending != 0) { return; }
  }
  try {
    if (join->error != nullptr) {
      join->promise.set_exception(join->error);
    } else if (join->bytes != join->expected) {
      // The object is shorter than the size recorded when it was opened: never resolve with
      // bytes that were not written to the destination.
      join->promise.set_exception(std::make_exception_ptr(std::system_error(
        std::make_error_code(std::errc::io_error), "managed read: fewer bytes than requested")));
    } else {
      join->promise.set_value(std::size_t{join->bytes});
    }
  } catch (...) {  // a continuation failed; the result itself was delivered
  }
}

/// The reads of one request that share a route: every host destination, or the device
/// destinations of one stream and GPU.
struct read_group {
  routed_read request;
  int numa_node{-1};
};

/// One fragment of a scattered slice on its way: told the outcome of its slice's read.
struct pending_fragment {
  std::shared_ptr<host_fragment_completion> completion;
  bool in_object{false};  ///< it had bytes to read; a fragment past the end never succeeds
};

/// The extents of one scattered slice, clamped to an object of @p size bytes.
/// @throws std::invalid_argument for fragments that are null, unsorted or overlapping
[[nodiscard]] std::vector<rx_extent> attach_fragments(prepared_io_slice const& slice,
                                                      std::size_t size,
                                                      std::vector<pending_fragment>& pending)
{
  std::vector<rx_extent> extents;
  auto const fragments = slice.h_buffer.scattered();
  extents.reserve(fragments.size());
  pending.reserve(fragments.size());
  std::size_t end = 0;
  for (auto const& fragment : fragments) {
    if (fragment.data == nullptr || fragment.file.empty() || fragment.file.offset < end) {
      throw std::invalid_argument(
        "scattered host read: fragments must be non-empty, sorted and must not overlap");
    }
    end                = fragment.file.end();
    bool const in_file = fragment.file.offset < size;
    if (fragment.completion != nullptr) {
      pending.push_back(pending_fragment{fragment.completion, in_file});
    }
    if (!in_file) { continue; }
    auto const bytes = std::min(fragment.file.size, size - fragment.file.offset);
    rx_extent extent;
    extent.file    = range{fragment.file.offset, bytes};
    extent.storage = owned_span{fragment.data, bytes, fragment.owner};
    extents.push_back(std::move(extent));
  }
  return extents;
}

/**
 * @brief Clamp @p slices to the object, resolve their streams and GPUs, and read them through
 *        the route @p pick names for each group.
 *
 * @param device_of GPU of a device destination that names none, or null to ask CUDA
 * @param ordinary  class of a read that is not @c io_priority::low
 */
template <class Pick>
[[nodiscard]] exec::semi_future<std::size_t> read_prepared(
  io_object const& object,
  std::vector<prepared_io_slice>&& slices,
  std::function<int(std::uint8_t const*)> const* device_of,
  traffic_class ordinary,
  Pick&& pick) noexcept
{
  std::vector<prepared_io_slice> scattered;  // outside the try: settled on every way out
  try {
    auto owner      = object.shared_from_this();
    auto const size = object.size();
    auto join       = std::make_shared<read_join>();

    std::vector<prepared_io_slice> kept;
    kept.reserve(slices.size());
    bool has_device = false;
    for (auto& slice : slices) {
      if (slice.is_scattered()) {
        scattered.push_back(std::move(slice));
        continue;
      }
      if (slice.rng.size == 0 || slice.rng.offset >= size) { continue; }
      slice.rng.size = std::min(slice.rng.size, size - slice.rng.offset);
      if (slice.rng.size > std::numeric_limits<std::size_t>::max() - join->expected) {
        throw std::overflow_error("managed read byte count overflow");
      }
      join->expected += slice.rng.size;
      if (slice.has_device_request()) {
        has_device = true;
        if (slice.d_buffer.device_id < 0) {
          slice.d_buffer.device_id = device_of != nullptr && *device_of
                                       ? (*device_of)(slice.d_buffer.data)
                                       : buffer_device(slice.d_buffer.data, slice.d_buffer.stream);
        }
      }
      kept.push_back(std::move(slice));
    }
    // A default stream means the submitting thread's: order against it before a driver or a
    // copy thread sees the handle.
    if (has_device) { detail::resolve_default_streams(kept); }

    std::vector<read_group> groups;
    for (auto& slice : kept) {
      bool const device = slice.has_device_request();
      auto const stream =
        device ? static_cast<stream_handle>(slice.d_buffer.stream.get()) : nullptr;
      auto const gpu  = device ? slice.d_buffer.device_id : -1;
      auto const kind = device ? copy_kind::host_to_device : copy_kind::host_to_host;
      auto const traffic =
        slice.hint.priority == io_priority::low ? traffic_class::speculative : ordinary;
      auto found = std::find_if(groups.begin(), groups.end(), [&](read_group const& group) {
        return group.request.kind == kind && group.request.stream == stream &&
               group.request.device == gpu && group.request.traffic == traffic;
      });
      if (found == groups.end()) {
        read_group group;
        group.request.object  = owner;
        group.request.kind    = kind;
        group.request.stream  = stream;
        group.request.device  = gpu;
        group.request.traffic = traffic;
        group.numa_node       = slice.hint.preferred_numa;
        groups.push_back(std::move(group));
        found = groups.end() - 1;
      }
      auto* const dst =
        device ? slice.d_buffer.data : std::get<std::uint8_t*>(slice.h_buffer.buffer);
      found->request.destinations.push_back(logical_destination{slice.rng, dst});
      if (slice.d_buffer.stream_owner != nullptr) {
        join->streams.push_back(std::move(slice.d_buffer.stream_owner));
      }
    }

    // A scattered slice is read straight into its fragments, one request per slice.
    struct attached_read {
      read_group group;
      std::shared_ptr<std::vector<pending_fragment>> fragments;
    };
    std::vector<attached_read> attached;
    attached.reserve(scattered.size());
    for (auto const& slice : scattered) {
      attached_read next;
      next.fragments              = std::make_shared<std::vector<pending_fragment>>();
      next.group.request.attached = attach_fragments(slice, size, *next.fragments);
      next.group.request.object   = owner;
      next.group.request.traffic =
        slice.hint.priority == io_priority::low ? traffic_class::speculative : ordinary;
      next.group.numa_node = slice.hint.preferred_numa;
      for (auto const& extent : next.group.request.attached) {
        if (extent.file.size > std::numeric_limits<std::size_t>::max() - join->expected) {
          throw std::overflow_error("managed read byte count overflow");
        }
        join->expected += extent.file.size;
      }
      attached.push_back(std::move(next));
    }
    if (groups.empty() && attached.empty()) { return exec::make_semi_future<std::size_t>(0); }

    join->pending += groups.size() + attached.size();
    auto future = join->promise.get_semi_future();
    scattered.clear();  // from here on each slice's read settles its own fragments
    for (auto& next : attached) {
      auto const settle = [fragments = next.fragments](bool success) noexcept {
        for (auto const& fragment : *fragments) {
          fragment.completion->settle(success && fragment.in_object);
        }
      };
      if (next.group.request.attached.empty()) {  // every fragment lies past the end
        settle(false);
        part_done(join, 0, nullptr);
        continue;
      }
      try {
        auto& route    = pick(next.group);
        auto operation = route.read(std::move(next.group.request));
        operation->on_complete([join, settle](managed_read_result const& result) {
          settle(result.ok());
          part_done(join, result.bytes, result.error);
        });
      } catch (...) {
        settle(false);
        part_done(join, 0, std::current_exception());
      }
    }
    for (auto& group : groups) {
      try {
        auto& route    = pick(group);
        auto operation = route.read(std::move(group.request));
        operation->on_complete([join](managed_read_result const& result) {
          part_done(join, result.bytes, result.error);
        });
      } catch (...) {
        part_done(join, 0, std::current_exception());
      }
    }
    part_done(join, 0, nullptr);
    return future;
  } catch (...) {
    // Nothing was submitted: no fragment was filled.
    detail::settle_scattered(scattered, false);
    detail::settle_scattered(slices, false);
    return exec::make_semi_future<std::size_t>(std::current_exception());
  }
}

}  // namespace

namespace detail {

void settle_scattered(std::span<prepared_io_slice const> slices, bool success) noexcept
{
  for (auto const& slice : slices) {
    for (auto const& fragment : slice.h_buffer.scattered()) {
      if (fragment.completion != nullptr) { fragment.completion->settle(success); }
    }
  }
}

managed_execution::managed_execution(ioctx& owner, managed_execution_config config)
  : _device_of(std::move(config.device_of))
{
  if (config.copies == nullptr || !config.staging) {
    throw std::invalid_argument("managed execution needs a copy engine and staging");
  }
  for (auto const& context : owner.rx_contexts()) {
    if (!context->capabilities().rx_host) { continue; }
    auto pool = config.staging(*context);
    if (pool == nullptr) {
      throw std::invalid_argument("managed execution: no staging for an RX context");
    }
    auto const capacity = context->capacity();
    // Borrowed, not shared: see the class comment.
    std::shared_ptr<rx_context> borrowed{std::shared_ptr<void>{}, context.get()};
    entry next;
    next.reader =
      managed_reader::create(std::move(borrowed), config.copies, std::move(pool), config.reader);
    leased_route_config route;
    route.reader   = next.reader;
    next.route     = leased_route::create(std::move(route));
    next.device    = capacity.device;
    next.numa_node = capacity.numa_node;
    _entries.push_back(std::move(next));
  }
  if (_entries.empty()) {
    std::rethrow_exception(make_exec_error(
      io_exec_errc::not_supported, "this backend has no RX context that reads into host memory"));
  }
}

bool managed_execution::takes(std::span<prepared_io_slice const> slices) noexcept
{
  return std::all_of(slices.begin(), slices.end(), [](prepared_io_slice const& slice) {
    if (slice.kind != io_op_kind::read || slice.on_complete != nullptr ||
        slice.d_parts != nullptr) {
      return false;
    }
    // Caller memory on exactly one side: a slice that names both, or a cache chunk, keeps the
    // staging and the completion order of the reactor path.
    return slice.has_device_request() ? slice.needs_staging()
                                      : slice.is_contiguous() || slice.is_scattered();
  });
}

read_route& managed_execution::pick(routed_read const& request, int numa_node) noexcept
{
  // The driver that serves the destination's GPU, else its host node, else any: in turn.
  auto const turn  = _next.fetch_add(1, std::memory_order_relaxed);
  auto const among = [&](auto&& matches) -> entry* {
    std::size_t count = 0;
    for (auto const& candidate : _entries) {
      if (matches(candidate)) { ++count; }
    }
    if (count == 0) { return nullptr; }
    auto skip = turn % count;
    for (auto& candidate : _entries) {
      if (matches(candidate) && skip-- == 0) { return &candidate; }
    }
    return nullptr;
  };
  entry* chosen = nullptr;
  if (request.kind != copy_kind::host_to_host && request.device >= 0) {
    chosen = among([&](entry const& candidate) { return candidate.device == request.device; });
  }
  if (chosen == nullptr && numa_node >= 0) {
    chosen = among([&](entry const& candidate) { return candidate.numa_node == numa_node; });
  }
  if (chosen == nullptr) {
    chosen = among([](entry const&) { return true; });
  }
  return *chosen->route;
}

exec::semi_future<std::size_t> managed_execution::readv(
  io_object const& object, std::vector<prepared_io_slice>&& slices) noexcept
{
  return read_prepared(object,
                       std::move(slices),
                       &_device_of,
                       traffic_class::legacy,
                       [this](read_group const& group) -> read_route& {
                         return pick(group.request, group.numa_node);
                       });
}

void managed_execution::close() noexcept
{
  for (auto& current : _entries) {
    try {
      current.reader->close();
    } catch (...) {  // a consumer's callback failed while its read was being failed
    }
  }
}

}  // namespace detail

exec::semi_future<std::size_t> route_host_read(std::shared_ptr<read_route> route,
                                               std::shared_ptr<const io_object> object,
                                               std::span<const slice> slices,
                                               io_req_hint hint) noexcept
{
  try {
    if (route == nullptr || object == nullptr) {
      throw std::invalid_argument("routed read needs a route and an object");
    }
    std::vector<prepared_io_slice> prepared;
    prepared.reserve(slices.size());
    for (auto const& current : slices) {
      if (current.size() == 0) { continue; }
      if (current.dst == nullptr) { throw std::invalid_argument("host read destination is null"); }
      prepared.emplace_back(current.rng, host_buffer{current.dst});
      prepared.back().hint = hint.for_host_range(current.preferred_numa);
    }
    return read_prepared(*object,
                         std::move(prepared),
                         nullptr,
                         traffic_class::demand,
                         [&](read_group const&) -> read_route& { return *route; });
  } catch (...) {
    return exec::make_semi_future<std::size_t>(std::current_exception());
  }
}

exec::semi_future<std::size_t> route_device_read(std::shared_ptr<read_route> route,
                                                 std::shared_ptr<const io_object> object,
                                                 std::span<const slice> slices,
                                                 ::cuda::stream_ref stream,
                                                 io_priority priority,
                                                 int device) noexcept
{
  try {
    if (route == nullptr || object == nullptr) {
      throw std::invalid_argument("routed read needs a route and an object");
    }
    if (!route->supports_device_read()) {
      std::rethrow_exception(
        make_exec_error(io_exec_errc::not_supported, "this route cannot deliver to device memory"));
    }
    auto const resolved = resolve_priority(priority, io_priority::high);
    std::vector<prepared_io_slice> prepared;
    prepared.reserve(slices.size());
    for (auto const& current : slices) {
      if (current.size() == 0) { continue; }
      if (current.dst == nullptr) {
        throw std::invalid_argument("device read destination is null");
      }
      prepared.emplace_back(current.rng, device_buffer{current.dst, stream, device});
      prepared.back().hint.priority = resolved;
    }
    return read_prepared(*object,
                         std::move(prepared),
                         nullptr,
                         traffic_class::demand,
                         [&](read_group const&) -> read_route& { return *route; });
  } catch (...) {
    return exec::make_semi_future<std::size_t>(std::current_exception());
  }
}

}  // namespace cucascade::io
