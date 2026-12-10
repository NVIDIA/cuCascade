/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

/**
 * @file
 * Compile-time size classes of @ref cucascade::memory::pinned_host_tcache_resource.
 *
 * The classes are constants (not configuration) so that every instance maps a
 * `(bytes, alignment)` pair to the same class, which lets any instance free a
 * block another instance allocated.
 */

namespace cucascade {
namespace memory {
namespace detail {
namespace tcache {

/// Smallest block size; every request of at most this many bytes gets it.
inline constexpr std::size_t min_block_size = 64;
/// Largest block size, and the largest value of the small-path threshold.
inline constexpr std::size_t max_small_size = std::size_t{32} << 10;
/// Unit of memory a size class is assigned to; blocks never straddle spans.
inline constexpr std::size_t span_size = std::size_t{64} << 10;
/// Largest alignment a block (and a large allocation) can have.
inline constexpr std::size_t max_alignment = 256;
/// Requests with an alignment up to this are served by the size class alone.
inline constexpr std::size_t natural_alignment = 16;
/// Four classes per doubling from 64 B to 32 KiB, plus the 64 B class.
inline constexpr unsigned num_classes = 37;

/// Block size of class @p c (64, 80, 96, 112, 128, 160, ..., 28672, 32768).
[[nodiscard]] constexpr std::size_t class_size(unsigned c) noexcept
{
  if (c == 0) { return min_block_size; }
  unsigned const k = (c - 1) / 4;
  unsigned const s = (c - 1) % 4;
  return (min_block_size << k) + (s + 1) * ((min_block_size / 4) << k);
}

/// Smallest class whose block holds @p bytes; @p bytes must be in [1, max_small_size].
[[nodiscard]] constexpr unsigned class_of(std::size_t bytes) noexcept
{
  // 1..64 -> 63 -> class 0; otherwise the msb picks the doubling and the next
  // two bits the quarter step.
  std::size_t const n = (bytes > min_block_size ? bytes : min_block_size) - 1;
  auto const msb      = static_cast<unsigned>(std::bit_width(n) - 1);  // >= 5
  auto const sub      = static_cast<unsigned>((n >> (msb - 2)) & 3U);
  return (msb - 6) * 4 + sub + 1;
}

/// Alignment every block of class @p c has: the largest power of two dividing
/// its size, capped at @ref max_alignment (span payloads are 256-aligned).
[[nodiscard]] constexpr std::size_t class_alignment(unsigned c) noexcept
{
  std::size_t const size   = class_size(c);
  std::size_t const lowbit = size & (~size + 1);
  return lowbit < max_alignment ? lowbit : max_alignment;
}

/// Blocks of class @p c that fit in one span.
[[nodiscard]] constexpr unsigned blocks_per_span(unsigned c) noexcept
{
  return static_cast<unsigned>(span_size / class_size(c));
}

namespace table_detail {
constexpr std::array<std::array<std::uint8_t, 4>, num_classes> make_aligned_classes() noexcept
{
  std::array<std::array<std::uint8_t, 4>, num_classes> table{};
  for (unsigned c = 0; c < num_classes; ++c) {
    for (unsigned k = 0; k < 4; ++k) {
      std::size_t const alignment = std::size_t{32} << k;
      unsigned found              = num_classes - 1;
      for (unsigned d = c; d < num_classes; ++d) {
        if (class_size(d) % alignment == 0) {
          found = d;
          break;
        }
      }
      table[c][k] = static_cast<std::uint8_t>(found);
    }
  }
  return table;
}
}  // namespace table_detail

/// For class c and alignment 32 << k (k = 0..3): the first class >= c whose
/// block size is a multiple of that alignment.
inline constexpr auto aligned_classes = table_detail::make_aligned_classes();

/**
 * @brief Class for @p bytes with @p alignment.
 *
 * @p bytes must be in [1, max_small_size]; @p alignment must be a power of two
 * no larger than @ref max_alignment (callers validate it).
 */
[[nodiscard]] constexpr unsigned class_for(std::size_t bytes, std::size_t alignment) noexcept
{
  unsigned const c = class_of(bytes);
  if (alignment <= natural_alignment) { return c; }
  auto const k = static_cast<unsigned>(std::countr_zero(alignment)) - 5;  // 32 -> 0
  return aligned_classes[c][k];
}

/// Whether @p alignment is a power of two the small path can honour.
[[nodiscard]] constexpr bool valid_alignment(std::size_t alignment) noexcept
{
  return alignment != 0 && (alignment & (alignment - 1)) == 0 && alignment <= max_alignment;
}

static_assert(class_size(num_classes - 1) == max_small_size);
static_assert(class_of(max_small_size) == num_classes - 1);
static_assert(class_of(1) == 0 && class_of(64) == 0 && class_of(65) == 1 && class_of(128) == 4);
static_assert(blocks_per_span(0) == 1024 && blocks_per_span(num_classes - 1) == 2);
static_assert(max_small_size % max_alignment == 0, "every alignment has a class at the top");

}  // namespace tcache
}  // namespace detail
}  // namespace memory
}  // namespace cucascade
