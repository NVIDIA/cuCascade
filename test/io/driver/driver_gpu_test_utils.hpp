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

// What the tests of the drivers that move device memory share: a device buffer with a stream of
// its own, and a way to hold a stream up.

#include "io/driver/driver_test_utils.hpp"

#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/driver/segment.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace cucascade::test::driver {

/// True when a GPU is visible.
[[nodiscard]] inline bool gpu_visible()
{
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::ignore = cudaGetLastError();
    return false;
  }
  return true;
}

/// Device memory of the current GPU, filled with `untouched`, and a stream for work on it.  It
/// starts at a multiple of 4 KiB, which cudaMalloc does not promise and cuFile's aligned streams
/// insist on.
///
/// The test's own fills and copies run on a second stream and are waited for there.  Not on the
/// default stream: such a call may return before its bytes are in place, and the drivers' work,
/// on non-blocking streams, does not wait for it.  Not on `stream`, unless the test asks what
/// the work queued there leaves: a test may be holding it.  They go through pinned memory
/// allocated with the buffer: a copy of pageable memory, like a pinned allocation, waits while
/// a host function runs, which is how a test holds a stream.
struct device_bytes {
  static constexpr std::uint8_t untouched = 0xEE;

  explicit device_bytes(std::size_t bytes) : size(bytes)
  {
    REQUIRE(cudaMalloc(&allocation, bytes + 4096) == cudaSuccess);
    auto const start = reinterpret_cast<std::uintptr_t>(allocation);
    data             = reinterpret_cast<std::byte*>((start + 4095) / 4096 * 4096);
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    REQUIRE(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking) == cudaSuccess);
    REQUIRE(cudaMallocHost(&pinned, bytes) == cudaSuccess);
    REQUIRE(cudaMemsetAsync(data, untouched, bytes, side) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(side) == cudaSuccess);
  }
  ~device_bytes()
  {
    std::ignore = cudaStreamSynchronize(stream);
    std::ignore = cudaStreamDestroy(stream);
    std::ignore = cudaStreamDestroy(side);
    std::ignore = cudaFreeHost(pinned);
    std::ignore = cudaFree(allocation);
  }
  device_bytes(device_bytes const&)            = delete;
  device_bytes& operator=(device_bytes const&) = delete;

  /// The bytes as they are now, whatever is queued on `stream`.
  [[nodiscard]] std::vector<std::uint8_t> download() const { return download(side); }

  /// The bytes as the work queued on @p behind leaves them (null: the default stream).
  [[nodiscard]] std::vector<std::uint8_t> download(cudaStream_t behind) const
  {
    REQUIRE(cudaMemcpyAsync(pinned, data, size, cudaMemcpyDeviceToHost, behind) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(behind) == cudaSuccess);
    auto const* const bytes = static_cast<std::uint8_t const*>(pinned);
    return {bytes, bytes + size};
  }

  void upload(std::vector<std::uint8_t> const& bytes) const
  {
    REQUIRE(bytes.size() <= size);
    std::copy(bytes.begin(), bytes.end(), static_cast<std::uint8_t*>(pinned));
    REQUIRE(cudaMemcpyAsync(data, pinned, bytes.size(), cudaMemcpyHostToDevice, side) ==
            cudaSuccess);
    REQUIRE(cudaStreamSynchronize(side) == cudaSuccess);
  }

  std::size_t size;
  void* allocation{};
  std::byte* data{};
  cudaStream_t stream{};
  cudaStream_t side{};  ///< the test's own, for its fills and copies
  void* pinned{};       ///< host memory those copies go through
};

/// File ranges (offset, size) and the device memory they are read into or written from, one
/// after the other.
struct device_ranges {
  using list                                   = std::vector<std::pair<std::size_t, std::size_t>>;
  static constexpr std::uint8_t untouched_byte = device_bytes::untouched;

  explicit device_ranges(list file_ranges)
    : ranges(std::move(file_ranges)), memory(total(ranges) + 1)
  {
    std::size_t at = 0;
    for (auto const& [offset, size] : ranges) {
      segments.push_back({offset, size, memory.data + at});
      at += size;
    }
  }

  [[nodiscard]] static std::size_t total(list const& ranges)
  {
    std::size_t bytes = 0;
    for (auto const& range : ranges) {
      bytes += range.second;
    }
    return bytes;
  }

  /// True when the memory of each range holds the bytes a file of @p file_size has there, and
  /// what lies past the end of the file, like the byte behind the last range, was left alone.
  /// The memory is looked at behind the work queued on its stream, as that stream's next work
  /// finds it.
  [[nodiscard]] bool holds(std::size_t file_size) const { return holds(file_size, memory.stream); }

  /// The same of the memory as it is now, whatever is queued on its stream.
  [[nodiscard]] bool holds_now(std::size_t file_size) const
  {
    return holds(file_size, memory.side);
  }

  /// The same of the memory behind the work queued on @p behind (null: the default stream).
  [[nodiscard]] bool holds(std::size_t file_size, cudaStream_t behind) const
  {
    auto const got = memory.download(behind);
    std::size_t at = 0;
    for (auto const& [offset, size] : ranges) {
      auto const present = offset >= file_size ? 0 : std::min(size, file_size - offset);
      for (std::size_t i = 0; i < size; ++i) {
        auto const wanted = i < present ? file_byte(offset + i) : untouched_byte;
        if (got[at + i] != wanted) {
          UNSCOPED_INFO("byte " << i << " of the range at file offset " << offset << " (" << size
                                << " bytes) is " << int{got[at + i]} << ", not " << int{wanted});
          return false;
        }
      }
      at += size;
    }
    return got[at] == untouched_byte;
  }

  /// What a write of the ranges puts in the file: not what the scratch file holds there.
  [[nodiscard]] static constexpr std::uint8_t written_byte(std::size_t offset) noexcept
  {
    return static_cast<std::uint8_t>(~file_byte(offset));
  }

  /// The bytes to write, as host memory.
  [[nodiscard]] std::vector<std::uint8_t> payload() const
  {
    std::vector<std::uint8_t> bytes(memory.size, device_bytes::untouched);
    std::size_t at = 0;
    for (auto const& [offset, size] : ranges) {
      for (std::size_t i = 0; i < size; ++i) {
        bytes[at + i] = written_byte(offset + i);
      }
      at += size;
    }
    return bytes;
  }

  /// True when @p file holds the written bytes in every range and what the scratch file held
  /// everywhere else.
  [[nodiscard]] bool wrote(std::vector<std::uint8_t> const& file) const
  {
    std::vector<bool> expected(file.size(), false);
    for (auto const& [offset, size] : ranges) {
      if (offset + size > file.size()) { return false; }
      std::fill_n(expected.begin() + static_cast<std::ptrdiff_t>(offset), size, true);
    }
    for (std::size_t i = 0; i < file.size(); ++i) {
      if (file[i] != (expected[i] ? written_byte(i) : file_byte(i))) { return false; }
    }
    return true;
  }

  list ranges;
  device_bytes memory;
  std::vector<io::driver::segment> segments;
};

/// Holds a stream: work queued on it after the hold waits until release() or the end of the
/// scope.  Declare it after everything that synchronizes the stream on destruction.
class stream_hold {
 public:
  explicit stream_hold(cudaStream_t stream)
  {
    REQUIRE(cudaLaunchHostFunc(
              stream,
              [](void* held) {
                auto const limit = std::chrono::steady_clock::now() + std::chrono::seconds{30};
                while (static_cast<std::atomic<bool>*>(held)->load() &&
                       std::chrono::steady_clock::now() < limit) {
                  std::this_thread::sleep_for(std::chrono::milliseconds{1});
                }
              },
              &_held) == cudaSuccess);
  }
  ~stream_hold() { release(); }
  stream_hold(stream_hold const&)            = delete;
  stream_hold& operator=(stream_hold const&) = delete;

  void release() { _held = false; }

 private:
  std::atomic<bool> _held{true};
};

/// The worker of a planner's reader, played by a test case: it keeps the reads the planner asks
/// for, and the case makes the passes and has the bytes arrive.  It outlives the planner.
class script {
 public:
  /// One pass of the worker, with room for @p free transfers.  True when the planner wants the
  /// next pass at once.
  bool pass(std::size_t free) { return (*_hook)(free); }

  /// How many bytes each of the first @p most reads not answered yet asks for, in the order
  /// asked; the bytes a file has there then arrive.
  [[nodiscard]] std::vector<std::size_t> answer(std::size_t most = ~std::size_t{0})
  {
    std::vector<std::size_t> sizes;
    most = std::min(most, _reads.size());
    for (std::size_t r = 0; r < most; ++r) {
      auto const& read  = _reads[r];
      std::size_t bytes = 0;
      for (auto const& part : read->host) {
        auto* const to = static_cast<std::uint8_t*>(part.buffer);
        for (std::size_t i = 0; i < part.size; ++i) {
          to[i] = file_byte(part.offset + i);
        }
        bytes += part.size;
      }
      sizes.push_back(bytes);
      read->done.set_value(std::span<io::driver::segment>{read->host});
    }
    _reads.erase(_reads.begin(), _reads.begin() + static_cast<std::ptrdiff_t>(most));
    return sizes;
  }

  /// Have the bytes arrive and make passes until the planner has nothing in flight, which its
  /// destructor waits for.
  [[nodiscard]] bool drain(std::size_t free)
  {
    return eventually([&] {
      std::ignore     = answer();
      auto const more = pass(free);
      return !more && _reads.empty();
    });
  }

 private:
  template <class request_t>
  friend class scripted_reader;

  struct asked {
    std::span<io::driver::segment> host;
    exec::promise<std::span<io::driver::segment>> done;
  };

  std::optional<io::driver::reap_hook> _hook;
  std::vector<std::unique_ptr<asked>> _reads;
};

/// A reader for a planner, whose worker is a @ref script.
/// @tparam request_t What the planner asks its reader with: `segments` is the read.
template <class request_t>
class scripted_reader {
 public:
  /// @param depth How many transfers the reader says it runs at once.
  scripted_reader(script& worker, std::size_t depth) : _worker(&worker), _depth(depth) {}

  [[nodiscard]] std::size_t depth() const noexcept { return _depth; }
  void on_reap(io::driver::reap_hook hook) noexcept { _worker->_hook.emplace(hook); }
  [[nodiscard]] bool poke() const noexcept { return true; }
  [[nodiscard]] exec::semi_future<std::span<io::driver::segment>> enqueue(request_t request)
  {
    auto& read = _worker->_reads.emplace_back(std::make_unique<script::asked>());
    read->host = request.segments;
    return read->done.get_semi_future();
  }

 private:
  script* _worker;
  std::size_t _depth;
};

/// Runs @p last when the scope ends, however it ends.
template <class last_t>
struct at_exit {
  explicit at_exit(last_t then) : last(std::move(then)) {}
  ~at_exit() { last(); }
  at_exit(at_exit const&)            = delete;
  at_exit& operator=(at_exit const&) = delete;

  last_t last;
};

}  // namespace cucascade::test::driver
