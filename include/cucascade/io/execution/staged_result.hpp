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

#include <cucascade/io/execution/owned_span.hpp>
#include <cucascade/io/execution/types.hpp>
#include <cucascade/io/range.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <span>
#include <vector>

/**
 * @file staged_result.hpp
 * @brief What is submitted to an RX or TX context and what comes back.
 */

namespace cucascade::io {

class io_object;

/// Outcome of one extent of a request.
enum class extent_status : std::uint8_t {
  pending,    ///< not produced yet (only seen through a @c read_handle)
  valid,      ///< every byte of @c file is in @c storage
  failed,     ///< the transport failed; the storage holds nothing usable
  cancelled,  ///< never issued: interest was withdrawn, or an earlier failure stopped the request
};

[[nodiscard]] constexpr char const* to_string(extent_status value) noexcept
{
  switch (value) {
    case extent_status::pending: return "pending";
    case extent_status::valid: return "valid";
    case extent_status::failed: return "failed";
    case extent_status::cancelled: return "cancelled";
  }
  return "unknown";
}

/// One range to read and the storage it goes to: file byte <tt>file.offset + i</tt> lands at
/// <tt>storage.data[i]</tt>.  @c storage.size must be at least @c file.size.
struct rx_extent {
  range file;
  owned_span storage;
  std::uint64_t tag{0};  ///< the submitter's own cookie, returned unchanged
};

/**
 * @brief A read into attached storage.
 *
 * Extents are sorted by file offset and do not overlap.  The context plans the physical
 * operations itself: adjacent extents share an operation (up to its limits), and extents
 * separated by a gap share one only when @c scratch has room for the gap bytes -- those are read
 * and dropped, and never counted as logical bytes.
 */
struct rx_request {
  std::shared_ptr<const io_object> object;
  std::vector<rx_extent> extents;
  /// Room for bytes between extents that are cheaper to read than to skip; empty = never bridge.
  owned_span scratch;
  /// Size one physical operation should aim at; 0 = the context's own target.  A leased request
  /// is sized from this and the units its lease has idle, never from queue backlog.
  std::size_t target_op_bytes{0};
  /// Most physical operations of this request to run at once; 0 = every idle unit of the lease.
  std::size_t max_parallel{0};
  int preferred_numa{-1};
};

/// One extent of a result.  @c file is what the storage actually holds: the requested range, cut
/// at the end of the object when it reached past it (@c at_eof).
struct staged_extent {
  range file;
  owned_span storage;
  std::uint64_t tag{0};
  extent_status status{extent_status::pending};
  bool at_eof{false};
  std::exception_ptr error;  ///< why it is not valid, when it is not

  [[nodiscard]] bool valid() const noexcept { return status == extent_status::valid; }
};

/**
 * @brief Bytes a read produced, with their owners and where each file offset lives.
 *
 * Holding the result (or a copy of an extent's @c storage) holds the storage; the execution units
 * that produced it were returned before the result was delivered.
 */
struct staged_result {
  std::vector<staged_extent> extents;  ///< in the order they were submitted
  std::size_t logical_bytes{0};        ///< bytes of the valid extents
  std::size_t physical_bytes{0};       ///< bytes the transport moved, gaps and over-read included
  std::size_t physical_ops{0};         ///< physical operations issued
  std::exception_ptr error;            ///< first failure, or null when every extent is valid

  [[nodiscard]] bool ok() const noexcept { return error == nullptr; }

  /// The parts of @p wanted that no valid extent holds, in file order.
  [[nodiscard]] std::vector<range> uncovered(range wanted) const;

  /// Whether valid extents hold every byte of @p wanted.
  [[nodiscard]] bool covers(range wanted) const { return uncovered(wanted).empty(); }
};

/// One place bytes are wanted: file range @c file goes to @c dst (host or device memory).
struct logical_destination {
  range file;
  std::uint8_t* dst{nullptr};
};

/// One contiguous copy out of staged storage.
struct copy_segment {
  std::uint8_t const* src{nullptr};
  std::uint8_t* dst{nullptr};
  std::size_t size{0};
  std::size_t extent{0};       ///< index of the source extent
  std::size_t destination{0};  ///< index of the destination
};

/// The copies that move staged bytes to their destinations: logical intersections only, so gap
/// and over-read bytes are never copied.
struct copy_plan {
  std::vector<copy_segment> segments;
  std::size_t bytes{0};          ///< bytes the segments copy
  std::vector<range> uncovered;  ///< destination bytes no valid extent holds

  [[nodiscard]] bool complete() const noexcept { return uncovered.empty(); }
};

namespace detail {

/// Indices of the valid extents of @p extents, sorted by file offset.
[[nodiscard]] inline std::vector<std::size_t> valid_extent_order(
  std::span<staged_extent const> extents)
{
  std::vector<std::size_t> order;
  order.reserve(extents.size());
  for (std::size_t i = 0; i < extents.size(); ++i) {
    if (extents[i].valid() && !extents[i].file.empty()) { order.push_back(i); }
  }
  std::sort(order.begin(), order.end(), [&](std::size_t lhs, std::size_t rhs) {
    return extents[lhs].file.offset < extents[rhs].file.offset;
  });
  return order;
}

/**
 * @brief Walk the parts of @p wanted that the valid extents hold and the parts they do not.
 *
 * @param order   @ref valid_extent_order of @p extents
 * @param covered called as <tt>covered(extent_index, range)</tt> for each held part
 * @param missing called as <tt>missing(range)</tt> for each part nothing holds
 */
template <class Covered, class Missing>
void walk_coverage(std::span<staged_extent const> extents,
                   std::span<std::size_t const> order,
                   range wanted,
                   Covered&& covered,
                   Missing&& missing)
{
  auto cursor    = wanted.offset;
  auto const end = wanted.end();
  // First extent that ends after the cursor.
  auto it = std::partition_point(order.begin(), order.end(), [&](std::size_t index) {
    return extents[index].file.end() <= cursor;
  });
  for (; it != order.end() && cursor < end; ++it) {
    auto const& extent = extents[*it];
    if (extent.file.offset >= end) { break; }
    if (extent.file.offset > cursor) {
      missing(range{cursor, extent.file.offset - cursor});
      cursor = extent.file.offset;
    }
    auto const stop = std::min(end, extent.file.end());
    if (stop > cursor) {
      covered(*it, range{cursor, stop - cursor});
      cursor = stop;
    }
  }
  if (cursor < end) { missing(range{cursor, end - cursor}); }
}

}  // namespace detail

inline std::vector<range> staged_result::uncovered(range wanted) const
{
  std::vector<range> out;
  if (wanted.empty()) { return out; }
  auto const order = detail::valid_extent_order(extents);
  detail::walk_coverage(
    extents, order, wanted, [](std::size_t, range) {}, [&](range gap) { out.push_back(gap); });
  return out;
}

/**
 * @brief Plan the copies from staged extents to logical destinations.
 *
 * Each destination is served on its own, so the same file range may be wanted at several
 * addresses.  Extents may come from several results (cache hits and fresh reads) in any order;
 * only valid ones are used, and where two hold the same byte the one starting first wins.
 */
[[nodiscard]] inline copy_plan plan_copies(std::span<staged_extent const> extents,
                                           std::span<logical_destination const> destinations)
{
  copy_plan plan;
  auto const order = detail::valid_extent_order(extents);
  for (std::size_t d = 0; d < destinations.size(); ++d) {
    auto const& destination = destinations[d];
    if (destination.file.empty()) { continue; }
    detail::walk_coverage(
      extents,
      order,
      destination.file,
      [&](std::size_t index, range part) {
        auto const& extent = extents[index];
        plan.segments.push_back(
          copy_segment{extent.storage.data + (part.offset - extent.file.offset),
                       destination.dst + (part.offset - destination.file.offset),
                       part.size,
                       index,
                       d});
        plan.bytes += part.size;
      },
      [&](range gap) { plan.uncovered.push_back(gap); });
  }
  return plan;
}

/// One range to write and the bytes to write there: <tt>source.data[i]</tt> goes to file byte
/// <tt>file.offset + i</tt>.  The source is only read.
struct tx_extent {
  range file;
  owned_span source;
  std::uint64_t tag{0};
};

/// A write from attached storage.  Extents do not overlap.  With @c flush the context makes the
/// writes (and every write completed before them) durable before it reports success.
struct tx_request {
  std::shared_ptr<const io_object> object;
  std::vector<tx_extent> extents;
  bool flush{false};
};

/// Outcome of a write.  An extent is @c valid only when every byte of it is in the file.
struct tx_result {
  std::vector<extent_status> extents;  ///< in the order they were submitted
  std::size_t bytes{0};                ///< bytes of the valid extents
  std::size_t physical_ops{0};
  bool flushed{false};
  std::exception_ptr error;

  [[nodiscard]] bool ok() const noexcept { return error == nullptr; }
};

}  // namespace cucascade::io
