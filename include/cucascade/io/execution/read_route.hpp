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

#pragma once

#include <cucascade/io/execution/context.hpp>
#include <cucascade/io/execution/copy.hpp>
#include <cucascade/io/execution/managed_reader.hpp>
#include <cucascade/io/execution/read_handle.hpp>
#include <cucascade/io/execution/staged_result.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

/**
 * @file read_route.hpp
 * @brief How a datasource reaches the context its reads were assigned to.
 *
 * A datasource without a route reads through its @c ioctx, which balances every call over the
 * backend's drivers and stages it there.  A datasource with a route hands every read to the
 * route instead: the call goes to one context, under the lease and into the storage the route was
 * built with, and never re-enters that balancing.  The cuDF bridge
 * (@c cucascade::io::datasource::bind_route) forwards to this interface and knows nothing else
 * about the execution contract; whoever owns admission implements it.
 *
 * @c leased_route is the implementation over a @c managed_reader.  Given a @c read_registry it
 * also lets a read meet whatever a speculative producer staged for the same bytes, extent by
 * extent, without ever waiting for bytes it did not ask for.
 */

namespace cucascade::io {

/// One read through a route.
struct routed_read {
  std::shared_ptr<const io_object> object;
  /// Where each file range goes.  Ranges may repeat or overlap.
  std::vector<logical_destination> destinations;
  /// Instead of @c destinations: storage the caller attached, to be read into directly (no
  /// staging, no copy).  Sorted by file offset, not overlapping; the spans' owners keep the
  /// memory alive.  Host memory only.
  std::vector<rx_extent> attached;
  /// @c host_to_host for host destinations, @c host_to_device for device destinations.
  copy_kind kind{copy_kind::host_to_host};
  stream_handle stream{nullptr};  ///< resolved by the caller, never a per-thread default
  int device{-1};                 ///< GPU of device destinations
  /// Class of the read when the route holds no lease: @c metadata for a footer read, @c legacy
  /// or @c speculative for an ordinary one.  A leased route reads under its lease's class.
  traffic_class traffic{traffic_class::demand};
};

/**
 * @brief The path of a datasource's reads.
 *
 * Thread safety: @ref read may be called from any thread, concurrently.  It never blocks on I/O;
 * the operation completes on a driver or copy-completion thread, or before @ref read returns.
 */
class read_route {
 public:
  virtual ~read_route() = default;

  /**
   * @brief Bring the bytes of @p request to their destinations.
   *
   * The operation completes when every destination is usable -- for device destinations after
   * the copies retired -- with the bytes delivered, or with the first error once nothing of the
   * read touches a destination any more.  Errors are reported through the operation.
   *
   * @throws std::bad_alloc before anything was accepted.
   */
  [[nodiscard]] virtual std::shared_ptr<managed_read_operation> read(routed_read request) = 0;

  /// Whether the route can deliver to device destinations.
  [[nodiscard]] virtual bool supports_device_read() const noexcept = 0;
};

namespace detail {

/// @p ranges sorted by offset with touching and overlapping ones merged; empty ones dropped.
[[nodiscard]] inline std::vector<range> merged_ranges(std::vector<range> ranges)
{
  std::erase_if(ranges, [](range const& r) { return r.empty(); });
  std::sort(ranges.begin(), ranges.end(), [](range const& lhs, range const& rhs) {
    return lhs.offset < rhs.offset;
  });
  std::vector<range> merged;
  merged.reserve(ranges.size());
  for (auto const& next : ranges) {
    if (!merged.empty() && next.offset <= merged.back().end()) {
      auto const end     = std::max(merged.back().end(), next.end());
      merged.back().size = end - merged.back().offset;
    } else {
      merged.push_back(next);
    }
  }
  return merged;
}

/// The bytes of @p from that are not in @p what.  Both sorted and merged; so is the result.
[[nodiscard]] inline std::vector<range> subtract_ranges(std::span<range const> from,
                                                        std::span<range const> what)
{
  std::vector<range> out;
  std::size_t w = 0;
  for (auto const& piece : from) {
    auto cursor    = piece.offset;
    auto const end = piece.end();
    while (w < what.size() && what[w].end() <= cursor) {
      ++w;
    }
    for (auto k = w; k < what.size() && what[k].offset < end && cursor < end; ++k) {
      if (what[k].offset > cursor) { out.push_back(range{cursor, what[k].offset - cursor}); }
      cursor = std::max(cursor, what[k].end());
    }
    if (cursor < end) { out.push_back(range{cursor, end - cursor}); }
  }
  return out;
}

/// The parts of @p destinations that lie in @p ranges (sorted and merged), each with the address
/// its bytes go to.
[[nodiscard]] inline std::vector<logical_destination> clip_destinations(
  std::span<logical_destination const> destinations, std::span<range const> ranges)
{
  std::vector<logical_destination> out;
  for (auto const& destination : destinations) {
    if (destination.file.empty()) { continue; }
    auto const first =
      std::lower_bound(ranges.begin(),
                       ranges.end(),
                       destination.file.offset,
                       [](range const& r, std::size_t offset) { return r.end() <= offset; });
    for (auto it = first; it != ranges.end() && it->offset < destination.file.end(); ++it) {
      auto const begin = std::max(it->offset, destination.file.offset);
      auto const end   = std::min(it->end(), destination.file.end());
      if (begin >= end) { continue; }
      out.push_back(logical_destination{range{begin, end - begin},
                                        destination.dst + (begin - destination.file.offset)});
    }
  }
  return out;
}

/// Whether two of @p destinations name the same file byte.
[[nodiscard]] inline bool destinations_overlap(std::vector<logical_destination> destinations)
{
  std::sort(destinations.begin(), destinations.end(), [](auto const& lhs, auto const& rhs) {
    return lhs.file.offset < rhs.file.offset;
  });
  std::size_t end = 0;
  for (auto const& destination : destinations) {
    if (destination.file.empty()) { continue; }
    if (destination.file.offset < end) { return true; }
    end = destination.file.end();
  }
  return false;
}

}  // namespace detail

/// What a @c leased_route reads with.
struct leased_route_config {
  /// The context, its copy engine and the staging the reads go through.
  std::shared_ptr<managed_reader> reader;
  /// The lease the reads run under.  Empty: reads are unleased, of the class each one names.
  lease_ref lease{};
  /**
   * @brief Where speculative producers of the same source publish what they staged, or null.
   *
   * With a registry, a read first looks at the extents of its ranges (@ref leased_route).
   * @c object names the source's bytes there.
   */
  std::shared_ptr<read_registry> registry{};
  object_generation object{};
  /// Size of the source, if known: the extents of a read are cut at it.
  std::size_t object_size{std::numeric_limits<std::size_t>::max()};
  /**
   * @brief Bytes somebody else already keeps for this source (a persistent cache), or unset.
   *
   * Called once per read, on the reading thread, with the read's ranges (sorted, merged); it
   * returns the valid extents it could pin without waiting, as @c fs_cache::pin_resident does.
   * The read copies from them, drops them when the copies retired, and looks elsewhere only for
   * the bytes they do not hold.  Must not block; if it throws, the read goes on without it.
   */
  std::function<std::vector<staged_extent>(std::span<range const>)> resident{};
};

/**
 * @brief A route over one context: its lease, its staging and, optionally, shared extents.
 *
 * Without a registry every read is a @c managed_reader read (host destinations that do not
 * overlap are read in place, without staging).  With @c resident set, the bytes a persistent
 * cache holds are copied from its pinned chunks first, and only the rest is read.
 *
 * With one, a read looks at each extent of its ranges once, when it starts:
 *
 * | Extent | What the read does |
 * |---|---|
 * | ready | pins it and copies from the shared block; no I/O |
 * | being read by another producer | joins that operation, then copies; if it failed, reads the
 * bytes itself | | anything else | takes the claim, so a speculative producer that had not
 * submitted backs out, and reads the bytes itself through its own staging |
 *
 * The three run side by side: a ready extent is copied while a miss is on the transport, and the
 * read waits for an in-flight extent only if it asked for bytes of that extent.  Bytes the read
 * fetched itself are not published to the registry: they sit in the reader's own window, which
 * goes back as soon as their copy retired.  The claims are released when the read is over.
 */
class leased_route final : public read_route, public std::enable_shared_from_this<leased_route> {
 public:
  /// @throws std::invalid_argument without a reader
  [[nodiscard]] static std::shared_ptr<leased_route> create(leased_route_config config)
  {
    if (config.reader == nullptr) { throw std::invalid_argument("leased_route needs a reader"); }
    return std::shared_ptr<leased_route>(new leased_route(std::move(config)));
  }

  [[nodiscard]] std::shared_ptr<managed_read_operation> read(routed_read request) override
  {
    if (!request.attached.empty()) {
      return _config.reader->read_attached(
        std::move(request.object), std::move(request.attached), request.traffic, _config.lease);
    }
    if (_config.registry == nullptr && !_config.resident) {
      return read_through(std::move(request));
    }
    return read_covered(std::move(request));
  }

  [[nodiscard]] bool supports_device_read() const noexcept override { return true; }

  [[nodiscard]] managed_reader& reader() noexcept { return *_config.reader; }
  [[nodiscard]] lease_ref const& lease() const noexcept { return _config.lease; }

 private:
  /// One covered read: what is still running and what it delivered so far.
  struct join_state {
    std::shared_ptr<managed_read_operation> operation{std::make_shared<managed_read_operation>()};
    routed_read request;
    read_handle claims;  ///< the read's extents: claims on what it fetches itself
    read_handle joined;  ///< the extents another producer is reading
    std::vector<range> joined_ranges;
    std::mutex mutex;
    std::size_t pending{1};  ///< parts still running, plus one while the read is being set up
    managed_read_result result;
  };

  explicit leased_route(leased_route_config config) : _config(std::move(config)) {}

  /// The read as the reader takes it: in place for plain host destinations, staged otherwise.
  [[nodiscard]] std::shared_ptr<managed_read_operation> read_through(routed_read request)
  {
    if (request.kind == copy_kind::host_to_host &&
        !detail::destinations_overlap(request.destinations)) {
      return _config.reader->read_host(
        std::move(request.object), std::move(request.destinations), request.traffic, _config.lease);
    }
    managed_read staged;
    staged.object       = std::move(request.object);
    staged.destinations = std::move(request.destinations);
    staged.kind         = request.kind;
    staged.stream       = request.stream;
    staged.device       = request.device;
    staged.traffic      = request.traffic;
    return _config.reader->read(std::move(staged), _config.lease);
  }

  [[nodiscard]] std::shared_ptr<managed_read_operation> read_covered(routed_read request)
  {
    std::vector<range> wanted;
    wanted.reserve(request.destinations.size());
    for (auto const& destination : request.destinations) {
      wanted.push_back(destination.file);
    }
    wanted = detail::merged_ranges(std::move(wanted));
    if (wanted.empty()) {
      auto operation = std::make_shared<managed_read_operation>();
      operation->complete(managed_read_result{});
      return operation;
    }

    auto state     = std::make_shared<join_state>();
    auto operation = state->operation;
    state->request = std::move(request);

    // What a persistent cache holds comes first: those bytes need no claim and no transport.
    if (_config.resident) {
      std::vector<staged_extent> held;
      try {
        held = _config.resident(wanted);
      } catch (...) {  // the cache cannot say: read as if it held nothing
      }
      std::erase_if(held, [](staged_extent const& extent) { return !extent.valid(); });
      std::vector<range> have;
      have.reserve(held.size());
      for (auto const& extent : held) {
        have.push_back(extent.file);
      }
      have = detail::merged_ranges(std::move(have));
      copy_from(state, std::move(held), have);
      wanted = detail::subtract_ranges(wanted, have);
    }
    if (_config.registry == nullptr || wanted.empty()) {
      fetch(state, wanted);
      part_done(state, managed_read_result{});  // the set-up part
      return operation;
    }

    auto const size = _config.object_size;
    state->claims   = read_handle{_config.registry, _config.object, wanted, size};
    // Whatever nobody submitted yet is this read's now: a late borrower finds nothing to issue.
    state->claims.promote();
    std::vector<range> ready;
    for (auto const& extent : state->claims.extents()) {
      if (extent.phase == extent_phase::reading) { state->joined_ranges.push_back(extent.file); }
    }
    auto pinned = state->claims.pin();
    ready.reserve(pinned.size());
    for (auto const& extent : pinned) {
      ready.push_back(extent.file);
    }
    ready = detail::merged_ranges(std::move(ready));
    state->joined_ranges =
      detail::subtract_ranges(detail::merged_ranges(std::move(state->joined_ranges)), ready);
    // An extent reaches past the bytes the read wants; only those are copied or fetched.
    auto const covered = detail::subtract_ranges(wanted, detail::subtract_ranges(wanted, ready));
    auto missing       = detail::subtract_ranges(wanted, ready);
    missing            = detail::subtract_ranges(missing, state->joined_ranges);

    copy_from(state, std::move(pinned), covered);
    fetch(state, missing);
    if (!state->joined_ranges.empty()) {
      state->joined = read_handle{_config.registry, _config.object, state->joined_ranges, size};
      add_part(*state);
      auto self = shared_from_this();
      state->joined.on_settled([self, state] { self->on_joined(state); });
    }
    part_done(state, managed_read_result{});  // the set-up part
    return operation;
  }

  /// The extents this read joined have settled: copy what is ready, fetch what failed.
  void on_joined(std::shared_ptr<join_state> const& state)
  {
    try {
      auto pinned = state->joined.pin();
      std::vector<range> ready;
      ready.reserve(pinned.size());
      for (auto const& extent : pinned) {
        ready.push_back(extent.file);
      }
      ready = detail::merged_ranges(std::move(ready));
      // Only the joined ranges: a neighbour that became ready meanwhile is fetched already.
      auto const mine = detail::subtract_ranges(
        state->joined_ranges, detail::subtract_ranges(state->joined_ranges, ready));
      copy_from(state, std::move(pinned), mine);
      fetch(state, detail::subtract_ranges(state->joined_ranges, ready));
      part_done(state, managed_read_result{});
    } catch (...) {
      managed_read_result failed;
      failed.error = std::current_exception();
      part_done(state, std::move(failed));
    }
  }

  /// Copy the bytes of @p ranges from the pinned @p extents to the read's destinations.
  void copy_from(std::shared_ptr<join_state> const& state,
                 std::vector<staged_extent> extents,
                 std::span<range const> ranges)
  {
    if (extents.empty() || ranges.empty()) { return; }
    auto const destinations = detail::clip_destinations(state->request.destinations, ranges);
    if (destinations.empty()) { return; }
    copy_request copy;
    copy.plan = plan_copies(extents, destinations);
    copy.plan.uncovered.clear();
    copy.kind   = state->request.kind;
    copy.stream = state->request.stream;
    copy.device = state->request.device;
    copy.sources.reserve(extents.size());
    for (auto& extent : extents) {
      copy.sources.push_back(std::move(extent.storage));
    }
    add_part(*state);
    std::shared_ptr<copy_operation> submitted;
    try {
      auto& engine = state->request.kind == copy_kind::host_to_host
                       ? static_cast<copy_engine&>(_host_copies)
                       : _config.reader->copies();
      submitted    = engine.submit(std::move(copy));
    } catch (...) {
      managed_read_result failed;
      failed.error = std::current_exception();
      part_done(state, std::move(failed));
      return;
    }
    auto self = shared_from_this();
    submitted->on_complete([self, state](copy_result const& copied) {
      managed_read_result part;
      part.bytes = copied.bytes;
      part.error = copied.error;
      self->part_done(state, std::move(part));
    });
  }

  /// Read the bytes of @p ranges through the reader's own staging.
  void fetch(std::shared_ptr<join_state> const& state, std::span<range const> ranges)
  {
    if (ranges.empty()) { return; }
    routed_read part;
    part.destinations = detail::clip_destinations(state->request.destinations, ranges);
    if (part.destinations.empty()) { return; }
    part.object  = state->request.object;
    part.kind    = state->request.kind;
    part.stream  = state->request.stream;
    part.device  = state->request.device;
    part.traffic = state->request.traffic;
    add_part(*state);
    std::shared_ptr<managed_read_operation> submitted;
    try {
      submitted = read_through(std::move(part));
    } catch (...) {
      managed_read_result failed;
      failed.error = std::current_exception();
      part_done(state, std::move(failed));
      return;
    }
    auto self = shared_from_this();
    submitted->on_complete(
      [self, state](managed_read_result const& fetched) { self->part_done(state, fetched); });
  }

  static void add_part(join_state& state)
  {
    std::lock_guard lock(state.mutex);
    ++state.pending;
  }

  /// One part of the read is over.  The read settles with the last one.
  void part_done(std::shared_ptr<join_state> const& state, managed_read_result part)
  {
    managed_read_result result;
    {
      std::lock_guard lock(state->mutex);
      state->result.bytes += part.bytes;
      state->result.windows += part.windows;
      state->result.physical_ops += part.physical_ops;
      state->result.physical_bytes += part.physical_bytes;
      if (part.error != nullptr && state->result.error == nullptr) {
        state->result.error = part.error;
      }
      if (--state->pending != 0) { return; }
      result = std::move(state->result);
    }
    // The read is over: its claims go back, so whoever still wants the extents can take them.
    state->claims.cancel();
    state->joined.cancel();
    try {
      state->operation->complete(std::move(result));
    } catch (...) {  // a consumer's callback failed; the result itself was delivered
    }
  }

  leased_route_config _config;
  host_copy_engine _host_copies;
};

}  // namespace cucascade::io
