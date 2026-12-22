/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <cucascade/cuda/stream.hpp>
#include <cucascade/memory/detail/fifo_ring_buffer.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>

#include <condition_variable>
#include <cstddef>
#include <mutex>

namespace cucascade {
namespace memory {

class exclusive_stream_pool;

class borrowed_stream {
 public:
  friend class exclusive_stream_pool;

  [[nodiscard]] ::cuda::stream_ref get() const noexcept;
  [[nodiscard]] const rmm::cuda_stream* operator->() const noexcept;
  [[nodiscard]] const rmm::cuda_stream* operator->() noexcept;
  operator ::cuda::stream_ref() const noexcept;

  ~borrowed_stream() noexcept;

  borrowed_stream(borrowed_stream&& other) noexcept;
  borrowed_stream& operator=(borrowed_stream&& other) noexcept;
  borrowed_stream(borrowed_stream const&)            = delete;
  borrowed_stream& operator=(borrowed_stream const&) = delete;

  void reset() noexcept;

 private:
  borrowed_stream(rmm::cuda_stream s, exclusive_stream_pool* pool) noexcept;

  rmm::cuda_stream _stream;
  // Non-owning pointer back to the owning pool; null when moved-from or already released.
  exclusive_stream_pool* _pool{nullptr};
};

class exclusive_stream_pool {
 public:
  static constexpr std::size_t default_size{16};

  enum class stream_acquire_policy { GROW, BLOCK };

  /**
   * @brief Construct a new cuda stream pool object of the given non-zero size
   *
   * @throws logic_error if `pool_size` is zero
   * @param device_id The device ID to create streams on
   * @param pool_size The number of streams in the pool
   * @param flags Flags used when creating streams in the pool.
   */
  explicit exclusive_stream_pool(
    rmm::cuda_device_id device_id = {},
    std::size_t pool_size         = default_size,
    rmm::cuda_stream::flags flags = rmm::cuda_stream::flags::non_blocking);

  ~exclusive_stream_pool() = default;

  exclusive_stream_pool(exclusive_stream_pool&&)                 = delete;
  exclusive_stream_pool(exclusive_stream_pool const&)            = delete;
  exclusive_stream_pool& operator=(exclusive_stream_pool&&)      = delete;
  exclusive_stream_pool& operator=(exclusive_stream_pool const&) = delete;

  /**
   * @brief Acquire an exclusive stream lease from the pool.
   *
   * This function is thread safe with respect to other calls to the same function.
   * Under BLOCK, no host memory allocations occur. Under GROW, backing storage is
   * reserved before creating and handing out a new stream so returning the lease
   * never allocates.
   *
   * @throws rmm::cuda_error if creating a stream under GROW fails.
   * @throws std::bad_alloc if growing pool storage under GROW fails.
   * @return An exclusive stream lease.
   */
  [[nodiscard]] borrowed_stream acquire_stream(
    stream_acquire_policy policy = stream_acquire_policy::BLOCK);

  /// @brief Return the number of currently idle streams available in the pool.
  [[nodiscard]] std::size_t size() const noexcept;

 private:
  friend void borrowed_stream::reset() noexcept;

  void release_stream(rmm::cuda_stream&& s) noexcept;

  mutable std::mutex _mutex;
  std::condition_variable _cv;
  rmm::cuda_device_id _device_id;
  rmm::cuda_stream::flags _flags;
  // Streams are acquired from the front and returned to the back so the pool cycles through
  // all streams round-robin, rather than repeatedly reusing the most-recently-returned one.
  // Capacity is always >= _total_streams so release_stream() never allocates.
  detail::fifo_ring_buffer<rmm::cuda_stream> _streams;
  std::size_t _total_streams{0};
};

}  // namespace memory
}  // namespace cucascade
