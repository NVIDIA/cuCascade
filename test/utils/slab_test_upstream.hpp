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

#include <rmm/error.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace cucascade::test {

/**
 * @brief Host upstream for fixed_size_host_memory_resource tests: malloc-backed, byte-capped,
 * recording and optionally gated.
 *
 * - Every allocation is recorded (base, size); a deallocation of an unknown base or with a size
 *   other than the one allocated is counted in @c bad_deallocations.
 * - A hard byte cap: an allocation that would take the live bytes past @c byte_cap throws
 *   rmm::out_of_memory, so a runaway test fails instead of eating the machine's memory.
 * - Bases are deliberately only 16-byte aligned (never page aligned), so the resource under test
 *   cannot rely on aligned slabs.
 * - A released range is overwritten with @c poison before it is freed, so a test that still
 *   holds a block inside it sees its pattern destroyed.
 * - The gate: once closed, allocate() blocks until it is opened again (bounded by
 *   @c gate_timeout so a broken test cannot hang).
 */
class slab_test_upstream {
 public:
  static constexpr std::uint64_t poison = 0xDEADBEEFDEADBEEFULL;

  struct state {
    explicit state(std::size_t cap) : byte_cap(cap)
    {
      deallocations.reserve(std::size_t{1} << 14);  // recording a release does not allocate
    }

    std::size_t const byte_cap;
    std::mutex mutex;
    std::map<std::uintptr_t, std::pair<std::size_t, void*>> live;  ///< base -> (bytes, malloc ptr)
    std::size_t live_bytes{0};
    std::size_t peak_live_bytes{0};
    std::vector<std::pair<std::uintptr_t, std::size_t>> deallocations;  ///< in order
    std::atomic<std::size_t> allocations{0};
    std::atomic<std::size_t> bad_deallocations{0};
    std::atomic<int> fail_after{-1};  ///< allocations that succeed before each later one throws

    // Gate
    std::mutex gate_mutex;
    std::condition_variable gate_cv;
    bool gate_open{true};
    std::atomic<int> waiting_at_gate{0};
    std::chrono::milliseconds gate_timeout{std::chrono::seconds(30)};

    void close_gate()
    {
      std::lock_guard lock(gate_mutex);
      gate_open = false;
    }

    void open_gate()
    {
      {
        std::lock_guard lock(gate_mutex);
        gate_open = true;
      }
      gate_cv.notify_all();
    }

    /// Wait (bounded) until @p n threads are blocked at the closed gate.
    bool wait_for_waiters(int n, std::chrono::milliseconds timeout)
    {
      auto const deadline = std::chrono::steady_clock::now() + timeout;
      while (waiting_at_gate.load() < n) {
        if (std::chrono::steady_clock::now() > deadline) { return false; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      return true;
    }

    [[nodiscard]] std::size_t live_count()
    {
      std::lock_guard lock(mutex);
      return live.size();
    }

    [[nodiscard]] std::size_t current_live_bytes()
    {
      std::lock_guard lock(mutex);
      return live_bytes;
    }

    /// Whether [p, p + bytes) lies inside one live upstream allocation.
    [[nodiscard]] bool is_live(void const* p, std::size_t bytes)
    {
      auto const a = reinterpret_cast<std::uintptr_t>(p);
      std::lock_guard lock(mutex);
      auto it = live.upper_bound(a);
      if (it == live.begin()) { return false; }
      --it;
      return a >= it->first && a + bytes <= it->first + it->second.first;
    }
  };

  explicit slab_test_upstream(std::shared_ptr<state> s) : _s(std::move(s)) {}

  void* allocate(::cuda::stream_ref, std::size_t bytes, std::size_t = alignof(std::max_align_t))
  {
    {
      std::unique_lock lock(_s->gate_mutex);
      if (!_s->gate_open) {
        _s->waiting_at_gate.fetch_add(1);
        _s->gate_cv.wait_for(lock, _s->gate_timeout, [&] { return _s->gate_open; });
        _s->waiting_at_gate.fetch_sub(1);
      }
    }
    auto const n          = _s->allocations.fetch_add(1);
    auto const fail_after = _s->fail_after.load();
    if (fail_after >= 0 && n >= static_cast<std::size_t>(fail_after)) {
      throw rmm::bad_alloc("slab_test_upstream: injected failure");
    }
    std::lock_guard lock(_s->mutex);
    if (_s->live_bytes + bytes > _s->byte_cap) {
      throw rmm::out_of_memory("slab_test_upstream: byte cap reached");
    }
    // 16 bytes past a malloc'ed base: aligned to 16, never to a page.
    void* raw = std::malloc(bytes + 32);
    if (raw == nullptr) { throw rmm::out_of_memory("slab_test_upstream: malloc failed"); }
    auto const base = ((reinterpret_cast<std::uintptr_t>(raw) + 15) & ~std::uintptr_t{15}) + 16;
    _s->live.emplace(base, std::make_pair(bytes, raw));
    _s->live_bytes += bytes;
    if (_s->live_bytes > _s->peak_live_bytes) { _s->peak_live_bytes = _s->live_bytes; }
    return reinterpret_cast<void*>(base);
  }

  void deallocate(::cuda::stream_ref,
                  void* p,
                  std::size_t bytes,
                  std::size_t = alignof(std::max_align_t)) noexcept
  {
    std::lock_guard lock(_s->mutex);
    auto const base = reinterpret_cast<std::uintptr_t>(p);
    auto it         = _s->live.find(base);
    if (it == _s->live.end() || it->second.first != bytes) {
      _s->bad_deallocations.fetch_add(1);
      return;
    }
    for (std::size_t off = 0; off + sizeof(std::uint64_t) <= bytes; off += sizeof(std::uint64_t)) {
      std::uint64_t const word = poison;
      std::memcpy(static_cast<std::byte*>(p) + off, &word, sizeof(word));
    }
    std::free(it->second.second);
    _s->live_bytes -= bytes;
    _s->live.erase(it);
    if (_s->deallocations.size() < _s->deallocations.capacity()) {
      _s->deallocations.emplace_back(base, bytes);
    }
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment = alignof(std::max_align_t))
  {
    return allocate(::cuda::stream_ref{cudaStream_t{nullptr}}, bytes, alignment);
  }

  void deallocate_sync(void* p,
                       std::size_t bytes,
                       std::size_t alignment = alignof(std::max_align_t)) noexcept
  {
    deallocate(::cuda::stream_ref{cudaStream_t{nullptr}}, p, bytes, alignment);
  }

  bool operator==(slab_test_upstream const& other) const noexcept { return _s == other._s; }

  friend void get_property(slab_test_upstream const&, ::cuda::mr::device_accessible) noexcept {}
  friend void get_property(slab_test_upstream const&, ::cuda::mr::host_accessible) noexcept {}

 private:
  std::shared_ptr<state> _s;
};

}  // namespace cucascade::test
