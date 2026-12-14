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

#include <cucascade/io/range.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

/**
 * @file range_planner.hpp
 * @brief Backend-neutral planning of physical reads over a list of destination extents.
 *
 * The same planner serves prepared cache buffers and demand fallback, so both issue the same
 * physical ranges for the same extents: the geometry of a request does not depend on which
 * allocator its blocks came from.
 *
 * Sizing never looks at queue backlog.  A run of adjacent extents becomes as few operations as
 * the limits allow -- eight adjacent 1 MiB blocks with an 8 MiB target and one usable unit are one
 * 8 MiB read -- and is cut into more only to use units that would otherwise idle, while every
 * piece still holds @c min_op_bytes.
 */

namespace cucascade::io {

/// What bounds the physical operations of one plan.
struct plan_limits {
  /// Size one operation aims at; 0 = as large as @c max_op_bytes allows.
  std::size_t target_op_bytes{0};
  /// Hard cap of one operation (a segment cap, the largest GET); 0 = none.
  std::size_t max_op_bytes{0};
  /// Smallest piece worth cutting a run into for the sake of parallelism; 0 = never cut for it.
  std::size_t min_op_bytes{0};
  /// Spans one operation may fill (an iovec limit); 0 = none.
  std::size_t max_spans_per_op{0};
  /// Units that can run operations of this plan at once.
  std::size_t parallelism{1};
  /// Largest gap between two extents worth reading through; 0 = adjacent extents only.
  std::size_t max_gap_bytes{0};
  /// Scratch available for gap bytes over the whole plan; gaps are bridged only while it lasts.
  std::size_t scratch_bytes{0};
  /// Cuts inside a run fall on multiples of this file offset (direct I/O); 1 = anywhere.
  std::size_t alignment{1};
  /// Size of the object: nothing is planned at or past it.
  std::size_t eof{std::numeric_limits<std::size_t>::max()};
};

/// One piece of a physical operation, in file order.
struct planned_part {
  /// Index of the extent the bytes go to, or @c gap for bytes that go to scratch.
  std::size_t extent{0};
  /// Offset of the piece inside the extent's storage, or inside the scratch for a gap.
  std::size_t offset{0};
  std::size_t size{0};

  static constexpr std::size_t gap = std::numeric_limits<std::size_t>::max();
  [[nodiscard]] constexpr bool is_gap() const noexcept { return extent == gap; }
};

/// One physical operation: read @c file, filling @c parts in order.
struct planned_op {
  range file;
  std::vector<planned_part> parts;
  std::size_t logical_bytes{0};  ///< bytes that land in extents
  std::size_t gap_bytes{0};      ///< bytes that land in scratch
};

/// The physical operations for a list of extents.
struct read_plan {
  std::vector<planned_op> ops;
  /// Per extent: the range that is actually read (the extent cut at EOF; empty when it lies
  /// wholly past it).
  std::vector<range> clamped;
  /// Per extent: how many operations fill it.  An extent is complete when that many finished.
  std::vector<std::size_t> ops_per_extent;
  std::size_t logical_bytes{0};
  std::size_t physical_bytes{0};
  std::size_t scratch_bytes{0};  ///< scratch the plan uses
};

/**
 * @brief Plan the physical reads that fill @p extents.
 *
 * @param extents file ranges sorted by offset, not overlapping
 * @throws std::invalid_argument if the extents are unsorted or overlap
 */
[[nodiscard]] inline read_plan plan_physical_reads(std::span<range const> extents,
                                                   plan_limits const& limits)
{
  read_plan plan;
  plan.clamped.resize(extents.size());
  plan.ops_per_extent.assign(extents.size(), 0);

  for (std::size_t i = 0; i < extents.size(); ++i) {
    if (i != 0 && extents[i].offset < extents[i - 1].end()) {
      throw std::invalid_argument("plan_physical_reads: extents must be sorted and disjoint");
    }
    auto const begin = std::min(extents[i].offset, limits.eof);
    auto const end   = std::min(extents[i].end(), limits.eof);
    plan.clamped[i]  = range{begin, end - begin};
  }

  auto const alignment = std::max<std::size_t>(limits.alignment, 1);
  auto const cap =
    limits.max_op_bytes == 0 ? std::numeric_limits<std::size_t>::max() : limits.max_op_bytes;
  auto const target    = limits.target_op_bytes == 0 ? cap : std::min(limits.target_op_bytes, cap);
  auto const max_spans = limits.max_spans_per_op == 0 ? std::numeric_limits<std::size_t>::max()
                                                      : limits.max_spans_per_op;
  auto scratch_left    = limits.scratch_bytes;

  // A run: extents [first, last) that one operation could cover, gaps included.
  std::size_t first = 0;
  while (first < extents.size()) {
    if (plan.clamped[first].empty()) {
      ++first;
      continue;
    }
    std::size_t last     = first + 1;
    std::size_t run_end  = plan.clamped[first].end();
    std::size_t run_gaps = 0;
    while (last < extents.size() && !plan.clamped[last].empty()) {
      auto const gap = plan.clamped[last].offset - run_end;
      if (gap != 0) {
        if (gap > limits.max_gap_bytes || gap > scratch_left - run_gaps) { break; }
        run_gaps += gap;
      }
      run_end = plan.clamped[last].end();
      ++last;
    }
    scratch_left -= run_gaps;

    auto const run_begin = plan.clamped[first].offset;
    auto const run_bytes = run_end - run_begin;

    // How many operations: as few as the target allows, more only to use idle units.
    std::size_t count = 1 + (run_bytes - 1) / target;
    if (limits.parallelism > 1 && limits.min_op_bytes != 0) {
      count = std::max(count, std::min(limits.parallelism, run_bytes / limits.min_op_bytes));
    }
    count             = std::max<std::size_t>(count, 1);
    std::size_t piece = 1 + (run_bytes - 1) / count;
    if (alignment > 1) {
      // Round the piece up so cuts stay aligned; never past the cap, which wins.
      auto const rounded = piece + (alignment - piece % alignment) % alignment;
      piece              = rounded <= cap ? rounded : std::max(alignment, cap - cap % alignment);
    }
    piece = std::min(std::max<std::size_t>(piece, 1), cap);

    // Emit the operations by walking the run.
    std::size_t extent = first;
    std::size_t cursor = run_begin;
    while (cursor < run_end) {
      planned_op op;
      op.file.offset = cursor;
      // An aligned cut is measured from the file origin, not from the run.
      auto limit = cursor + piece;
      if (alignment > 1 && limit < run_end) {
        auto const aligned = limit - limit % alignment;
        if (aligned > cursor) { limit = aligned; }
      }
      limit = std::min(limit, run_end);
      while (cursor < limit && op.parts.size() < max_spans) {
        auto const& current = plan.clamped[extent];
        if (cursor < current.offset) {
          // Bridge the gap in front of this extent into scratch.
          auto const size = std::min(current.offset, limit) - cursor;
          op.parts.push_back(planned_part{planned_part::gap, plan.scratch_bytes, size});
          plan.scratch_bytes += size;
          op.gap_bytes += size;
          cursor += size;
          continue;
        }
        auto const size = std::min(current.end(), limit) - cursor;
        op.parts.push_back(planned_part{extent, cursor - current.offset, size});
        ++plan.ops_per_extent[extent];
        op.logical_bytes += size;
        cursor += size;
        if (cursor == current.end()) { ++extent; }
      }
      // An operation never ends in a gap: the bytes would be read for nothing.
      while (!op.parts.empty() && op.parts.back().is_gap()) {
        plan.scratch_bytes -= op.parts.back().size;
        op.gap_bytes -= op.parts.back().size;
        op.parts.pop_back();
      }
      std::size_t op_bytes = 0;
      for (auto const& part : op.parts) {
        op_bytes += part.size;
      }
      op.file.size = op_bytes;
      // Skip a gap the next operation would otherwise start with.
      if (extent < last && cursor < plan.clamped[extent].offset) {
        cursor = plan.clamped[extent].offset;
      }
      if (op.parts.empty()) { continue; }
      plan.logical_bytes += op.logical_bytes;
      plan.physical_bytes += op.file.size;
      plan.ops.push_back(std::move(op));
    }
    first = last;
  }
  return plan;
}

}  // namespace cucascade::io
