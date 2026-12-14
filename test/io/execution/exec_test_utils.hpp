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

#include <cucascade/io/execution/testing/fake_backend.hpp>
#include <cucascade/io/execution/testing/fake_storage.hpp>
#include <cucascade/io/io_execution.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <span>
#include <utility>
#include <vector>

/// Helpers shared by the host-only tests of the I/O execution contract.
namespace cucascade::io::exec_test {

inline constexpr std::size_t KiB = std::size_t{1} << 10;
inline constexpr std::size_t MiB = std::size_t{1} << 20;

/// How long a test waits for something that must happen.  Generous: it is a failure bound, not
/// a pace.
inline constexpr std::chrono::seconds wait_bound{20};

/// @p bytes of heap memory as an owned span.
[[nodiscard]] inline owned_span make_span(std::size_t bytes)
{
  auto holder = std::make_shared<std::vector<std::uint8_t>>(bytes, std::uint8_t{0xEE});
  return owned_span{holder->data(), bytes, holder};
}

/// Extents for @p ranges, each with its own storage.
[[nodiscard]] inline std::vector<rx_extent> extents_for(std::span<range const> ranges)
{
  std::vector<rx_extent> out;
  out.reserve(ranges.size());
  for (std::size_t i = 0; i < ranges.size(); ++i) {
    rx_extent extent;
    extent.file    = ranges[i];
    extent.storage = make_span(ranges[i].size);
    extent.tag     = i;
    out.push_back(std::move(extent));
  }
  return out;
}

/// Whether @p data holds the fake object's bytes of file range [@p offset, @p offset + @p size).
[[nodiscard]] inline bool holds_fake_bytes(std::uint8_t const* data,
                                           std::size_t offset,
                                           std::size_t size,
                                           std::uint64_t seed = 0)
{
  for (std::size_t i = 0; i < size; ++i) {
    if (data[i] != testing::fake_byte(seed, offset + i)) { return false; }
  }
  return true;
}

/// Whether every valid extent of @p result holds the right bytes.
[[nodiscard]] inline bool extents_hold_fake_bytes(staged_result const& result,
                                                  std::uint64_t seed = 0)
{
  for (auto const& extent : result.extents) {
    if (!extent.valid()) { continue; }
    if (!holds_fake_bytes(extent.storage.data, extent.file.offset, extent.file.size, seed)) {
      return false;
    }
  }
  return true;
}

}  // namespace cucascade::io::exec_test
