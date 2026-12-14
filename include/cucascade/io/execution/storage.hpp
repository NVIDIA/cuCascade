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

#include <cucascade/io/execution/notifier.hpp>
#include <cucascade/io/execution/owned_span.hpp>
#include <cucascade/io/execution/staged_result.hpp>
#include <cucascade/io/range.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

/**
 * @file storage.hpp
 * @brief Backed storage: real allocator blocks checked out before a read is admitted.
 *
 * A window is only worth admitting a read against when every byte of it is a block that was
 * actually handed out: a reservation that could not be backed, or a partial claim, is not a
 * window.  So the pool hands out blocks, says how many it really got and where they really live,
 * and each block goes back to the arena and reservation it came from when its last reference
 * goes -- which is after the last copy out of it retired, and has nothing to do with when the
 * read's execution units were returned.
 */

namespace cucascade::io {

/**
 * @brief A source of equally sized storage blocks.
 */
class storage_pool {
 public:
  virtual ~storage_pool() = default;

  /// Size of one block.
  [[nodiscard]] virtual std::size_t block_bytes() const noexcept = 0;

  /**
   * @brief Check out up to @p blocks blocks without waiting.
   *
   * Each returned span is one whole block; its @c placement says where it actually lives, which
   * may not be where the pool prefers.  The block returns to the arena (and reservation) it was
   * taken from when the last copy of its span is gone.
   *
   * @return the blocks obtained: fewer than asked, possibly none, under pressure.  Never throws
   *         for lack of memory in the pool.
   */
  [[nodiscard]] virtual std::vector<owned_span> checkout(std::size_t blocks) = 0;

  /// Blocks checked out and not returned yet.
  [[nodiscard]] virtual std::size_t outstanding_blocks() const noexcept = 0;

  /// Fires when a block came back.  Separate from any context's execution-return notifier.
  [[nodiscard]] virtual capacity_notifier& storage_returned() noexcept = 0;
};

/**
 * @brief Some checked-out blocks used as one staging area.
 *
 * The window keeps a reference to each block, so the blocks stay out of the pool for as long as
 * the window lives: a task that holds one window can always drain it and read into it again,
 * with no fresh allocation.  Extents laid out in the window share the blocks' owners.
 */
class backed_window {
 public:
  backed_window() noexcept = default;
  explicit backed_window(std::vector<owned_span> blocks) noexcept : _blocks(std::move(blocks)) {}

  [[nodiscard]] bool empty() const noexcept { return _blocks.empty(); }
  [[nodiscard]] std::size_t blocks() const noexcept { return _blocks.size(); }
  [[nodiscard]] std::size_t block_bytes() const noexcept
  {
    return _blocks.empty() ? 0 : _blocks.front().size;
  }
  /// Bytes the window can stage.
  [[nodiscard]] std::size_t capacity() const noexcept { return _blocks.size() * block_bytes(); }
  [[nodiscard]] std::span<owned_span const> spans() const noexcept { return _blocks; }

  /// What @ref lay_out placed.
  struct layout {
    std::vector<rx_extent> extents;  ///< sorted by file offset; each inside one block
    std::size_t bytes{0};            ///< file bytes placed
    /// Where the next window continues: index of the first range not fully placed, and how many
    /// of its bytes were placed.
    std::size_t next_range{0};
    std::size_t next_offset{0};
  };

  /**
   * @brief Pack file ranges into the window from its start and return the extents to read.
   *
   * @param ranges sorted by offset, not overlapping
   * @param first  index of the first range to place
   * @param skip   bytes of @p ranges[first] placed by an earlier window
   *
   * Ranges are placed back to back, so adjacent file ranges stay adjacent in adjacent blocks and
   * the context can fuse them into one physical read.  A range crossing a block boundary becomes
   * one extent per block.  Placement stops when the window is full.
   */
  [[nodiscard]] layout lay_out(std::span<range const> ranges,
                               std::size_t first = 0,
                               std::size_t skip  = 0) const
  {
    layout out;
    out.next_range        = first;
    out.next_offset       = skip;
    auto const block_size = block_bytes();
    if (block_size == 0) { return out; }
    std::size_t block = 0;  // current block
    std::size_t used  = 0;  // bytes used in it
    while (out.next_range < ranges.size() && block < _blocks.size()) {
      auto const& wanted = ranges[out.next_range];
      if (out.next_offset >= wanted.size) {
        ++out.next_range;
        out.next_offset = 0;
        continue;
      }
      auto const room = block_size - used;
      auto const size = std::min(room, wanted.size - out.next_offset);
      rx_extent extent;
      extent.file    = range{wanted.offset + out.next_offset, size};
      extent.storage = _blocks[block].subspan(used, size);
      extent.tag     = out.next_range;
      out.extents.push_back(std::move(extent));
      out.bytes += size;
      out.next_offset += size;
      used += size;
      if (used == block_size) {
        ++block;
        used = 0;
      }
    }
    if (out.next_range < ranges.size() && out.next_offset >= ranges[out.next_range].size) {
      ++out.next_range;
      out.next_offset = 0;
    }
    return out;
  }

  /**
   * @brief Cover file ranges with block-aligned file windows, one per block.
   *
   * For a context that has a direct path for aligned operations (@c io_capabilities::alignment:
   * @c O_DIRECT, cuFile).  Where @ref lay_out packs the wanted bytes back to back -- and so
   * starts every read wherever a range happens to start -- this gives each block the file window
   * that begins on the alignment boundary below the next wanted byte and holds what follows it:
   *
   *  - an extent starts and ends on a multiple of @p alignment (its end may lie past the end of
   *    the object; the context cuts it there) and fills its block from the start, so offsets,
   *    lengths and addresses are all aligned when the blocks are;
   *  - ranges separated by at most @p max_gap bytes share a window, the gap read and never
   *    copied; a range that begins inside the padding of the previous one comes for free;
   *  - extents never overlap, and adjacent windows are adjacent in the file, so a context that
   *    gathers can still fuse them.
   *
   * The extents hold more than the wanted bytes: copy the logical intersections out of them
   * (@c plan_copies), never whole extents.  Falls back to @ref lay_out when the blocks are not a
   * multiple of @p alignment.
   *
   * @param ranges sorted by offset, not overlapping
   * @param first  index of the first range to place
   * @param skip   bytes of @p ranges[first] placed by an earlier window
   */
  [[nodiscard]] layout lay_out_aligned(std::span<range const> ranges,
                                       std::size_t first,
                                       std::size_t skip,
                                       std::size_t alignment,
                                       std::size_t max_gap = 0) const
  {
    auto const block_size = block_bytes();
    if (alignment <= 1 || block_size == 0 || block_size % alignment != 0) {
      return lay_out(ranges, first, skip);
    }
    auto const down = [alignment](std::size_t value) { return value - value % alignment; };
    auto const up   = [alignment](std::size_t value) {
      auto const rest = value % alignment;
      return rest == 0 ? value : value + (alignment - rest);
    };
    layout out;
    out.next_range    = first;
    out.next_offset   = skip;
    std::size_t floor = 0;  // end of the previous window: the next one starts at or after it
    for (std::size_t block = 0; block < _blocks.size(); ++block) {
      while (out.next_range < ranges.size() && out.next_offset >= ranges[out.next_range].size) {
        ++out.next_range;
        out.next_offset = 0;
      }
      if (out.next_range >= ranges.size()) { break; }
      auto const position = ranges[out.next_range].offset + out.next_offset;
      auto const start    = std::max(down(position), floor);
      auto const cap      = start + block_size;
      auto end            = position;  // end of the wanted bytes the window holds so far
      auto index          = out.next_range;
      auto offset         = out.next_offset;
      while (index < ranges.size()) {
        auto const& wanted = ranges[index];
        auto const begin   = wanted.offset + offset;
        if (begin >= cap) { break; }
        // A gap is read through when it is small, or lies in bytes the alignment reads anyway.
        if (begin > end && begin - end > max_gap && begin >= up(end)) { break; }
        auto const stop = std::min(wanted.end(), cap);
        out.bytes += stop - begin;
        end = std::max(end, stop);
        if (stop < wanted.end()) {
          offset = stop - wanted.offset;  // the block is full
          break;
        }
        ++index;
        offset = 0;
      }
      rx_extent extent;
      extent.file    = range{start, std::min(up(end), cap) - start};
      extent.storage = _blocks[block].subspan(0, extent.file.size);
      extent.tag     = out.next_range;
      floor          = extent.file.end();
      out.extents.push_back(std::move(extent));
      out.next_range  = index;
      out.next_offset = offset;
    }
    if (out.next_range < ranges.size() && out.next_offset >= ranges[out.next_range].size) {
      ++out.next_range;
      out.next_offset = 0;
    }
    return out;
  }

 private:
  std::vector<owned_span> _blocks;
};

}  // namespace cucascade::io
