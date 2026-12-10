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

/**
 * @file
 * The fast paths of pinned_host_tcache_resource, inline so that a wrapper
 * holding a validated thread cache (numa_pinned_host_tcache_resource, a
 * friend) runs them without another call layer.
 */

#include "pinned_host_tcache_internal.hpp"

#include <cucascade/error.hpp>
#include <cucascade/memory/pinned_host_tcache_resource.hpp>

#include <cuda_runtime_api.h>

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>

namespace cucascade {
namespace memory {
namespace detail {
namespace tcache {

/// Identifies the calling thread for cached-heap callers; a thread pointer is
/// unique among live threads, which is all a stale-cache check needs.
[[nodiscard]] inline std::uintptr_t thread_pointer() noexcept
{
#if defined(__GNUC__) && (defined(__aarch64__) || defined(__x86_64__))
  return reinterpret_cast<std::uintptr_t>(__builtin_thread_pointer());
#else
  static thread_local char marker;
  return reinterpret_cast<std::uintptr_t>(&marker);
#endif
}

[[nodiscard]] inline bool small_alignment(std::size_t alignment) noexcept
{
  return alignment - 1 < natural_alignment && (alignment & (alignment - 1)) == 0;
}

/// The class of (bytes, alignment) for an alignment above 16.
/// @throws std::invalid_argument if the alignment is not a power of two <= 256.
[[nodiscard]] unsigned checked_class(std::size_t bytes, std::size_t alignment);

}  // namespace tcache
}  // namespace detail

namespace tc = detail::tcache;

inline void* pinned_host_tcache_resource::allocate_impl(
  thread_cache* cache, cudaStream_t stream, bool sync, std::size_t bytes, std::size_t alignment)
{
  if (bytes - 1 < _small_threshold) [[likely]] {
    unsigned const c =
      tc::small_alignment(alignment) ? tc::class_of(bytes) : tc::checked_class(bytes, alignment);
    if (cache != nullptr) [[likely]] {
      // I2(a): a stream-bin block only for its own stream; otherwise clean.
      if (!sync && cache->bound == stream) {
        tc::block_set* const set = cache->active.load(std::memory_order_relaxed);
        auto& b                  = set->bins[c];
        std::uint32_t const n    = b.size();
        if (n != 0) {
          b.set_size(n - 1);
          set->bytes -= tc::class_size(c);
          return b.slots[n - 1];
        }
      } else if (!sync && cache->bound != tc::unbound_stream() && cache->alloc_miss != stream)
        [[unlikely]] {
        // A stream switch: the slow path reuses the stream's parked blocks and
        // tops up block sets (it may allocate; the free that rebinds may not).
        return _impl->allocate_small(cache, c, stream, sync);
      }
      auto& b               = cache->clean[c];
      std::uint32_t const n = b.size();
      if (n != 0) [[likely]] {
        b.set_size(n - 1);
        return b.slots[n - 1];
      }
    }
    return _impl->allocate_small(cache, c, stream, sync);
  }
  if (bytes == 0) { return nullptr; }
  if (_upstream->uses_malloc(bytes)) {
    // The upstream serves these from malloc (pageable-memory-access hosts): as it would.
    return sync ? _upstream->allocate_sync(bytes, alignment)
                : _upstream->allocate(::cuda::stream_ref{stream}, bytes, alignment);
  }
  if (!sync) { return allocate_large(stream, bytes, alignment); }
  cudaStream_t const per_thread = cudaStreamPerThread;
  void* ptr                     = allocate_large(per_thread, bytes, alignment);
  auto const status             = ::cudaStreamSynchronize(per_thread);
  if (status != cudaSuccess) {
    (void)::cudaGetLastError();
    deallocate_large(per_thread, ptr, bytes);
    CUCASCADE_CUDA_TRY(status);
  }
  return ptr;
}

inline void pinned_host_tcache_resource::deallocate_impl(thread_cache* cache,
                                                         cudaStream_t stream,
                                                         bool sync,
                                                         void* ptr,
                                                         std::size_t bytes,
                                                         std::size_t alignment) noexcept
{
  if (ptr == nullptr) { return; }
  if (bytes - 1 < _small_threshold) [[likely]] {
    unsigned c = 0;
    if (tc::small_alignment(alignment)) [[likely]] {
      c = tc::class_of(bytes);
    } else {
      // I5: the class comes from (bytes, alignment) exactly as allocate derived
      // it; an alignment allocate rejected cannot name a block.
      assert(tc::valid_alignment(alignment));
      if (!tc::valid_alignment(alignment)) { return; }
      c = tc::class_for(bytes, alignment);
    }
    if (cache != nullptr) [[likely]] {
      if (sync) {
        auto& b               = cache->clean[c];
        std::uint32_t const n = b.size();
        if (n < b.cap) [[likely]] {
          b.slots[n] = ptr;
          b.set_size(n + 1);
          return;
        }
      } else if (cache->bound == stream) [[likely]] {
        tc::block_set* const set = cache->active.load(std::memory_order_relaxed);
        auto& b                  = set->bins[c];
        std::uint32_t const n    = b.size();
        std::size_t const size   = tc::class_size(c);
        if (n < b.cap && set->bytes + size <= _stream_cache_bytes) [[likely]] {
          b.slots[n] = ptr;
          b.set_size(n + 1);
          set->bytes += size;
          return;
        }
      }
    }
    _impl->deallocate_small(cache, ptr, c, stream, sync);
    return;
  }
  if (_upstream->uses_malloc(bytes)) {
    if (sync) {
      _upstream->deallocate_sync(ptr, bytes, alignment);
    } else {
      _upstream->deallocate(::cuda::stream_ref{stream}, ptr, bytes, alignment);
    }
    return;
  }
  deallocate_large(sync ? cudaStream_t{cudaStreamPerThread} : stream, ptr, bytes);
}

}  // namespace memory
}  // namespace cucascade
