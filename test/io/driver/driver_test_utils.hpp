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

// What the tests of the I/O drivers share: patterned scratch files, aligned memory and waits
// with a limit.

#include <catch2/catch_all.hpp>
#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace cucascade::test::driver {

/// No test waits longer than this for a future.
inline constexpr std::chrono::seconds patience{20};

/// The byte file offset @p offset holds in every file these tests write.
[[nodiscard]] constexpr std::uint8_t file_byte(std::size_t offset) noexcept
{
  return static_cast<std::uint8_t>((offset * 131) ^ (offset >> 9));
}

[[nodiscard]] inline bool holds_file_bytes(std::uint8_t const* data,
                                           std::size_t offset,
                                           std::size_t size)
{
  for (std::size_t i = 0; i < size; ++i) {
    if (data[i] != file_byte(offset + i)) { return false; }
  }
  return true;
}

/// A file of its own for one test case, removed with it.
struct scratch_file {
  /// @p bytes patterned bytes, opened with @p flags.  Where the file system has no O_DIRECT the
  /// file is opened without it, and `direct` says so.
  scratch_file(std::size_t bytes, int flags)
  {
    static std::atomic<int> counter{0};
    path = (std::filesystem::temp_directory_path() /
            ("cucascade_io_driver_" + std::to_string(::getpid()) + "_" +
             std::to_string(counter.fetch_add(1))))
             .string();
    {
      std::vector<std::uint8_t> content(bytes);
      for (std::size_t i = 0; i < bytes; ++i) {
        content[i] = file_byte(i);
      }
      std::ofstream out(path, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<char const*>(content.data()),
                static_cast<std::streamsize>(content.size()));
    }
    fd = ::open(path.c_str(), flags | O_CLOEXEC);
    if (fd < 0 && (flags & O_DIRECT) != 0) {
      direct = false;
      fd     = ::open(path.c_str(), (flags & ~O_DIRECT) | O_CLOEXEC);
    } else {
      direct = (flags & O_DIRECT) != 0;
    }
    REQUIRE(fd >= 0);
  }
  ~scratch_file()
  {
    ::close(fd);
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
  }
  scratch_file(scratch_file const&)            = delete;
  scratch_file& operator=(scratch_file const&) = delete;

  /// What the file holds now.
  [[nodiscard]] std::vector<std::uint8_t> contents() const
  {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  }

  std::string path;
  int fd{-1};
  bool direct{false};  ///< opened with O_DIRECT
};

/// A pipe: a read of `in` stays in flight until something is written to `out`, and meets the
/// end once `out` is closed.
struct slow_device {
  slow_device() { REQUIRE(::pipe2(ends.data(), O_CLOEXEC) == 0); }
  ~slow_device()
  {
    ::close(ends[0]);
    finish();
  }
  slow_device(slow_device const&)            = delete;
  slow_device& operator=(slow_device const&) = delete;

  void feed(std::uint8_t byte) const { REQUIRE(::write(ends[1], &byte, 1) == 1); }
  /// Nothing more comes: reads in flight get what was fed.
  void finish()
  {
    if (ends[1] >= 0) { ::close(ends[1]); }
    ends[1] = -1;
  }
  [[nodiscard]] int in() const noexcept { return ends[0]; }

  std::array<int, 2> ends{-1, -1};
};

/// Page-aligned memory, as O_DIRECT wants it.
using aligned_bytes = std::unique_ptr<std::byte, void (*)(void*)>;

[[nodiscard]] inline aligned_bytes aligned(std::size_t bytes)
{
  aligned_bytes block{static_cast<std::byte*>(std::aligned_alloc(4096, bytes)), std::free};
  REQUIRE(block != nullptr);
  return block;
}

[[nodiscard]] inline std::uint8_t const* as_bytes(std::byte const* data) noexcept
{
  return reinterpret_cast<std::uint8_t const*>(data);
}

/// Wait up to `patience` for @p done to hold.
template <class predicate_t>
[[nodiscard]] bool eventually(predicate_t done)
{
  auto const deadline = std::chrono::steady_clock::now() + patience;
  while (!done()) {
    if (std::chrono::steady_clock::now() > deadline) { return false; }
    std::this_thread::sleep_for(std::chrono::microseconds{100});
  }
  return true;
}

}  // namespace cucascade::test::driver
