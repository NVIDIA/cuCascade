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

#include <cucascade/io/execution/copy.hpp>
#include <cucascade/io/execution/storage.hpp>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

/**
 * @file fake_storage.hpp
 * @brief Host-only stand-ins for the storage pool and the device copy engine.
 */

namespace cucascade::io::testing {

/**
 * @brief A storage pool of @p capacity malloc'ed blocks.  Counts what is out and refuses more.
 */
class fake_storage_pool final : public storage_pool {
 public:
  fake_storage_pool(std::size_t capacity_blocks, std::size_t block_bytes, int numa_node = 0)
    : _state(std::make_shared<state>(capacity_blocks, block_bytes, numa_node))
  {
  }

  [[nodiscard]] std::size_t block_bytes() const noexcept override { return _state->block_bytes; }

  [[nodiscard]] std::vector<owned_span> checkout(std::size_t blocks) override
  {
    std::vector<owned_span> out;
    std::lock_guard lock(_state->mutex);
    auto const room  = _state->capacity - _state->outstanding;
    auto const count = _state->refuse ? std::size_t{0} : std::min(blocks, room);
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      auto owner = std::make_shared<block>(_state);
      out.emplace_back(owner->data,
                       _state->block_bytes,
                       owner,
                       storage_placement{storage_kind::host_pinned, _state->numa_node, -1});
      ++_state->outstanding;
      ++_state->checkouts;
      _state->peak = std::max(_state->peak, _state->outstanding);
    }
    return out;
  }

  [[nodiscard]] std::size_t outstanding_blocks() const noexcept override
  {
    std::lock_guard lock(_state->mutex);
    return _state->outstanding;
  }

  [[nodiscard]] capacity_notifier& storage_returned() noexcept override { return _state->returned; }

  /// Refuse every later checkout (HOST pressure), or stop refusing.
  void refuse_checkouts(bool refuse)
  {
    std::lock_guard lock(_state->mutex);
    _state->refuse = refuse;
  }

  /// Blocks handed out over the pool's life.
  [[nodiscard]] std::size_t total_checkouts() const
  {
    std::lock_guard lock(_state->mutex);
    return _state->checkouts;
  }

  /// Most blocks out at once.
  [[nodiscard]] std::size_t peak_outstanding() const
  {
    std::lock_guard lock(_state->mutex);
    return _state->peak;
  }

 private:
  struct state {
    state(std::size_t c, std::size_t b, int n) : capacity(c), block_bytes(b), numa_node(n) {}
    mutable std::mutex mutex;
    std::size_t capacity;
    std::size_t block_bytes;
    int numa_node;
    std::size_t outstanding{0};
    std::size_t checkouts{0};
    std::size_t peak{0};
    bool refuse{false};
    capacity_notifier returned;
  };

  struct block {
    explicit block(std::shared_ptr<state> s)
      : pool(std::move(s)), data(static_cast<std::uint8_t*>(std::malloc(pool->block_bytes)))
    {
      if (data == nullptr) { throw std::bad_alloc(); }
      std::memset(data, 0xA5, pool->block_bytes);
    }
    block(block const&)            = delete;
    block& operator=(block const&) = delete;
    ~block()
    {
      // Poison, so a reader of returned storage sees garbage rather than stale good bytes.
      std::memset(data, 0xDD, pool->block_bytes);
      std::free(data);
      {
        std::lock_guard lock(pool->mutex);
        --pool->outstanding;
      }
      pool->returned.notify();
    }
    std::shared_ptr<state> pool;
    std::uint8_t* data;
  };

  std::shared_ptr<state> _state;
};

/**
 * @brief A copy engine whose copies stay pending until the test retires them.
 *
 * Stands in for H2D/D2D: @c submit queues, @c poll retires what was released (doing the copy
 * with @c memcpy at that moment, as the DMA would).  The sources stay referenced until then.
 */
class gated_copy_engine final : public copy_engine {
 public:
  /// With @p held false, copies retire on the next @c poll without a release.
  explicit gated_copy_engine(bool held = true) : _held(held) {}

  [[nodiscard]] std::shared_ptr<copy_operation> submit(copy_request request) override
  {
    auto operation = std::make_shared<copy_operation>();
    std::lock_guard lock(_mutex);
    if (_fail_submit != 0) {
      --_fail_submit;
      throw std::runtime_error("gated_copy_engine: copy setup failed");
    }
    _queue.push_back(entry{std::move(request), operation});
    ++_submitted;
    return operation;
  }

  std::size_t poll() override
  {
    std::size_t retired = 0;
    for (;;) {
      entry next;
      {
        std::lock_guard lock(_mutex);
        if (_queue.empty()) { break; }
        if (_held) {
          if (_credits == 0) { break; }
          --_credits;
        }
        next = std::move(_queue.front());
        _queue.pop_front();
      }
      copy_result result;
      bool fail = false;
      {
        std::lock_guard lock(_mutex);
        if (_fail_retire != 0) {
          --_fail_retire;
          fail = true;
        }
      }
      if (fail) {
        result.error =
          std::make_exception_ptr(std::runtime_error("gated_copy_engine: copy failed"));
      } else {
        for (auto const& segment : next.request.plan.segments) {
          std::memcpy(segment.dst, segment.src, segment.size);
        }
        result.bytes = next.request.plan.bytes;
      }
      next.request.sources.clear();  // storage goes back before the copy reports
      next.request.plan = {};
      next.operation->complete(std::move(result));
      ++retired;
    }
    return retired;
  }

  [[nodiscard]] std::size_t pending() const noexcept override
  {
    std::lock_guard lock(_mutex);
    return _queue.size();
  }

  /// Let @p count pending copies retire on the next @c poll.
  void release(std::size_t count = std::numeric_limits<std::size_t>::max())
  {
    std::lock_guard lock(_mutex);
    _credits = count > std::numeric_limits<std::size_t>::max() - _credits
                 ? std::numeric_limits<std::size_t>::max()
                 : _credits + count;
  }

  void hold(bool held)
  {
    std::lock_guard lock(_mutex);
    _held = held;
  }

  /// Make the next @p count submissions throw (copy setup failure).
  void fail_next_submit(std::size_t count)
  {
    std::lock_guard lock(_mutex);
    _fail_submit = count;
  }

  /// Make the next @p count retirements report an error.
  void fail_next_retire(std::size_t count)
  {
    std::lock_guard lock(_mutex);
    _fail_retire = count;
  }

  [[nodiscard]] std::size_t submitted() const
  {
    std::lock_guard lock(_mutex);
    return _submitted;
  }

 private:
  struct entry {
    copy_request request;
    std::shared_ptr<copy_operation> operation;
  };

  mutable std::mutex _mutex;
  std::deque<entry> _queue;
  std::size_t _credits{0};
  std::size_t _fail_submit{0};
  std::size_t _fail_retire{0};
  std::size_t _submitted{0};
  bool _held;
};

}  // namespace cucascade::io::testing
