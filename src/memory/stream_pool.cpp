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

#include <cucascade/memory/stream_pool.hpp>

#include <rmm/cuda_device.hpp>

#include <limits>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace cucascade {
namespace memory {

static_assert(std::is_nothrow_move_constructible_v<rmm::cuda_stream>,
              "rmm::cuda_stream must be nothrow move-constructible for noexcept stream return");
static_assert(std::is_nothrow_destructible_v<rmm::cuda_stream>,
              "rmm::cuda_stream must be nothrow destructible for noexcept stream return");

borrowed_stream::borrowed_stream(rmm::cuda_stream s, exclusive_stream_pool* pool) noexcept
  : _stream(std::move(s)), _pool(pool)
{
}

borrowed_stream::~borrowed_stream() noexcept { reset(); }

borrowed_stream::borrowed_stream(borrowed_stream&& other) noexcept
  : _stream(std::move(other._stream)), _pool(std::exchange(other._pool, nullptr))
{
}

borrowed_stream& borrowed_stream::operator=(borrowed_stream&& other) noexcept
{
  if (this != &other) {
    reset();
    _stream = std::move(other._stream);
    _pool   = std::exchange(other._pool, nullptr);
  }
  return *this;
}

borrowed_stream::operator ::cuda::stream_ref() const noexcept { return _stream; }

void borrowed_stream::reset() noexcept
{
  if (_pool != nullptr) { std::exchange(_pool, nullptr)->release_stream(std::move(_stream)); }
}

::cuda::stream_ref borrowed_stream::get() const noexcept { return _stream; }
const rmm::cuda_stream* borrowed_stream::operator->() const noexcept { return &_stream; }
const rmm::cuda_stream* borrowed_stream::operator->() noexcept { return &_stream; }

exclusive_stream_pool::exclusive_stream_pool(rmm::cuda_device_id device_id,
                                             std::size_t pool_size,
                                             rmm::cuda_stream::flags flags)
  : _device_id(device_id), _flags(flags)
{
  if (pool_size == 0) { throw std::logic_error("Stream pool size must be greater than zero"); }
  rmm::cuda_set_device_raii set_device{_device_id};

  _streams.reserve_capacity(pool_size);
  for (std::size_t i = 0; i < pool_size; ++i) {
    _streams.push_back(rmm::cuda_stream(_flags));
  }
  _total_streams = pool_size;
}

borrowed_stream exclusive_stream_pool::acquire_stream(stream_acquire_policy policy)
{
  std::unique_lock lock(_mutex);
  if (_streams.empty()) {
    if (policy == stream_acquire_policy::GROW) {
      if (_total_streams == std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("Stream pool capacity overflow");
      }
      // Reserve a return slot before creating and handing out the new stream so
      // release_stream() can always push back without allocating.
      _streams.reserve_capacity(_total_streams + 1);
      rmm::cuda_set_device_raii set_device{_device_id};
      rmm::cuda_stream stream(_flags);
      ++_total_streams;
      return borrowed_stream(std::move(stream), this);
    }
    _cv.wait(lock, [this]() { return !_streams.empty(); });
  }
  // Acquire from the front; release_stream() returns to the back. This cycles through all
  // streams round-robin so every stream's prior async work has maximal time to drain before
  // it is handed out again, instead of hammering the most-recently-returned stream.
  return borrowed_stream(_streams.pop_front(), this);
}

std::size_t exclusive_stream_pool::size() const noexcept
{
  std::lock_guard lock(_mutex);
  return _streams.size();
}

void exclusive_stream_pool::release_stream(rmm::cuda_stream&& s) noexcept
{
  std::lock_guard lock(_mutex);
  _streams.push_back(std::move(s));
  _cv.notify_one();
}

}  // namespace memory
}  // namespace cucascade
