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

#include <cucascade/cuda/stream.hpp>

#include <cuda.h>
#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <memory>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace cucascade {
namespace memory {

struct pinned_host_pool_options;

namespace detail {

/**
 * @brief Destroys a `cudaMemPool_t`; failures are logged, never thrown.
 */
struct pool_deleter {
  void operator()(cudaMemPool_t pool) const noexcept;
};

/**
 * @brief Sole owner of one `cudaMemPool_t`.
 */
using pool_handle = std::unique_ptr<std::remove_pointer_t<cudaMemPool_t>, pool_deleter>;

/**
 * @brief Releases one retain of a device's primary context; failures are logged, never thrown.
 */
struct primary_context_deleter {
  CUdevice _device{};
  void operator()(CUcontext context) const noexcept;
};

/**
 * @brief Sole owner of one retain of a device's primary context.
 */
using primary_context_handle =
  std::unique_ptr<std::remove_pointer_t<CUcontext>, primary_context_deleter>;

/**
 * @brief Destroys a `cudaStream_t`; failures are logged, never thrown.
 */
struct stream_deleter {
  void operator()(cudaStream_t stream) const noexcept;
};

/**
 * @brief Sole owner of one `cudaStream_t`.
 */
using stream_handle = std::unique_ptr<std::remove_pointer_t<cudaStream_t>, stream_deleter>;

/**
 * @brief Owns the non-blocking stream used for pre-growth and synchronous calls, together with
 *        one retain of the primary context of the device it belongs to.
 *
 * Member order destroys `_stream` before releasing `_context`.
 */
class private_stream {
 public:
  explicit private_stream(int device, std::string_view component);

  [[nodiscard]] CUcontext context() const noexcept { return _context.get(); }
  [[nodiscard]] cudaStream_t get() const noexcept { return _stream.get(); }
  [[nodiscard]] ::cuda::stream_ref ref() const noexcept
  {
    return ::cuda::stream_ref{_stream.get()};
  }

 private:
  primary_context_handle _context;
  stream_handle _stream;
};

/**
 * @brief The shared state behind every copy of a `pinned_host_pool_memory_resource` handle.
 *
 * `pinned_host_pool_memory_resource` holds one `pinned_host_pool_memory_resource_impl` inside a
 * `::cuda::mr::shared_resource` block, so all copies of a handle use the same object, which owns
 * the CUDA HostNuma memory pool (`cudaMemPool_t`) and a private stream for the synchronous calls,
 * and turns every CUDA failure into a cuCascade or RMM exception. Apart from the atomic count of
 * allocated bytes, its state never changes after construction, so every member is thread-safe.
 * Alignments are checked against `pinned_host_pool_memory_resource::pool_alignment`.
 */
class pinned_host_pool_memory_resource_impl {
 public:
  /**
   * @brief Validates the arguments, then creates the pool, sets each visible device's access to
   *        it, and pre-grows the pool on its private stream on the lowest id in
   *        `accessing_devices()`.
   *
   * @param numa_node The NUMA node requested for the pool's memory; 0 or more.
   * @param max_pool_bytes The most bytes that may be allocated to callers at once; not 0.
   * @param options The optional settings.
   * @throws cucascade::logic_error if an argument is invalid.
   * @throws cucascade::cuda_error if a CUDA step of construction fails, e.g., when no GPU is
   *         visible.
   */
  pinned_host_pool_memory_resource_impl(int numa_node,
                                        std::size_t max_pool_bytes,
                                        pinned_host_pool_options const& options);

  ~pinned_host_pool_memory_resource_impl()                                            = default;
  pinned_host_pool_memory_resource_impl(pinned_host_pool_memory_resource_impl const&) = delete;
  pinned_host_pool_memory_resource_impl& operator=(pinned_host_pool_memory_resource_impl const&) =
    delete;
  pinned_host_pool_memory_resource_impl(pinned_host_pool_memory_resource_impl&&) = delete;
  pinned_host_pool_memory_resource_impl& operator=(pinned_host_pool_memory_resource_impl&&) =
    delete;

  /**
   * @brief Allocates `bytes` ordered on `stream`.
   *
   * @param stream The stream the allocation is ordered on.
   * @param bytes The size of the allocation.
   * @param alignment The requested alignment; a power of two no larger than
   *        `pinned_host_pool_memory_resource::pool_alignment`.
   * @return The allocated memory, or `nullptr` if `bytes` is 0.
   * @throws cucascade::logic_error if `alignment` is invalid.
   * @throws rmm::out_of_memory if `bytes` would raise `allocated_bytes()` above
   *         `max_pool_bytes()`, or the pool or host memory is exhausted.
   * @throws rmm::bad_alloc on any other CUDA failure.
   */
  [[nodiscard]] void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment);

  /**
   * @brief Enqueues a free of `ptr` ordered on `stream` and subtracts `bytes` from
   *        `allocated_bytes()` on success; returns `cudaSuccess` for `nullptr` or 0 bytes.
   *
   * Does not log, assert, or clear CUDA's sticky error on failure, leaving the allocation live and
   * counted so an internal caller can handle the status.
   *
   * @param stream The stream the free is ordered on.
   * @param ptr The memory to free.
   * @param bytes The size passed to the matching allocation.
   * @param alignment The alignment passed to the matching allocation; checked only in debug builds.
   * @return `cudaSuccess`, or the failed CUDA runtime status without changing `allocated_bytes()`.
   */
  [[nodiscard]] cudaError_t try_deallocate(::cuda::stream_ref stream,
                                           void* ptr,
                                           std::size_t bytes,
                                           std::size_t alignment) noexcept;

  /**
   * @brief Frees `ptr` ordered on `stream`; does nothing for `nullptr` or 0 bytes.
   *
   * @param stream The stream the free is ordered on.
   * @param ptr The memory to free.
   * @param bytes The size passed to the matching allocation.
   * @param alignment The alignment passed to the matching allocation; checked only in debug builds.
   */
  void deallocate(::cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment) noexcept;

  /**
   * @brief Allocates `bytes` on the private stream and waits for it.
   *
   * @param bytes The size of the allocation.
   * @param alignment The requested alignment; a power of two no larger than
   *        `pinned_host_pool_memory_resource::pool_alignment`.
   * @return The allocated memory, usable by the host at once, or `nullptr` if `bytes` is 0.
   * @throws cucascade::logic_error if `alignment` is invalid.
   * @throws rmm::out_of_memory if `bytes` would raise `allocated_bytes()` above
   *         `max_pool_bytes()`, or the pool or host memory is exhausted.
   * @throws rmm::bad_alloc on any other CUDA failure.
   */
  [[nodiscard]] void* allocate_sync(std::size_t bytes, std::size_t alignment);

  /**
   * @brief Frees `ptr` on the private stream and waits for it; does nothing for `nullptr` or 0
   *        bytes.
   *
   * @param ptr The memory to free; every use of it must have finished.
   * @param bytes The size passed to the matching allocation.
   * @param alignment The alignment passed to the matching allocation; checked only in debug builds.
   */
  void deallocate_sync(void* ptr, std::size_t bytes, std::size_t alignment) noexcept;

  /**
   * @brief Returns idle memory to the operating system while keeping at least `bytes` reserved.
   *
   * @param bytes The reserved bytes to keep.
   * @throws cucascade::cuda_error if the CUDA call fails.
   */
  void trim_to(std::size_t bytes);

  /**
   * @brief Returns the configured byte limit.
   *
   * @return `max_pool_bytes` as given at construction.
   */
  [[nodiscard]] std::size_t max_pool_bytes() const noexcept { return _max_pool_bytes; }

  /**
   * @brief Returns the bytes allocated to callers and not yet freed.
   *
   * @return The sum of the sizes of the live allocations; never more than `max_pool_bytes()`.
   */
  [[nodiscard]] std::size_t allocated_bytes() const noexcept
  {
    return _allocated_bytes.load(std::memory_order_relaxed);
  }

  /**
   * @brief Returns the bytes the pool holds from the operating system, in use or idle.
   *
   * @return The pool's current reserved size in bytes.
   * @throws cucascade::cuda_error if the CUDA query fails.
   */
  [[nodiscard]] std::size_t reserved_bytes() const;

  /**
   * @brief Returns the bytes of the pool allocated to callers.
   *
   * @return The pool's current used size in bytes.
   * @throws cucascade::cuda_error if the CUDA query fails.
   */
  [[nodiscard]] std::size_t used_bytes() const;

  /**
   * @brief Returns the GPUs that may access the pool's memory.
   *
   * @return The resolved device ids, sorted and without duplicates.
   */
  [[nodiscard]] std::span<int const> accessing_devices() const noexcept
  {
    return _accessing_devices;
  }

  /**
   * @brief Asks CUDA whether `device` currently has read-write access to the pool's memory.
   *
   * @param device A visible device id.
   * @return `true` if CUDA reports read-write access for `device`.
   * @throws cucascade::logic_error if `device` is not a visible device id.
   * @throws cucascade::cuda_error if a CUDA query fails.
   */
  [[nodiscard]] bool is_accessible_from(int device) const;

  /**
   * @brief Compares two implementation objects by identity.
   *
   * `::cuda::mr::shared_resource` calls this only for handles that hold different blocks, which
   * always own different pools.
   *
   * @param other The object to compare with.
   * @return `true` only if `other` is this object.
   */
  [[nodiscard]] bool operator==(pinned_host_pool_memory_resource_impl const& other) const noexcept
  {
    return this == &other;
  }

  /**
   * @brief Declares that the GPUs in `accessing_devices()` may access the pool's memory.
   */
  friend constexpr void get_property(pinned_host_pool_memory_resource_impl const&,
                                     ::cuda::mr::device_accessible) noexcept
  {
  }

  /**
   * @brief Declares that the host may access the pool's memory.
   */
  friend constexpr void get_property(pinned_host_pool_memory_resource_impl const&,
                                     ::cuda::mr::host_accessible) noexcept
  {
  }

 private:
  struct validated_tag {};

  /**
   * @brief Validates every constructor rule that needs no CUDA query.
   */
  [[nodiscard]] static validated_tag validate_arguments(int numa_node,
                                                        std::size_t max_pool_bytes,
                                                        pinned_host_pool_options const& options);

  pinned_host_pool_memory_resource_impl(validated_tag,
                                        int numa_node,
                                        std::size_t max_pool_bytes,
                                        pinned_host_pool_options const& options);

  /**
   * @brief Adds `bytes` to `allocated_bytes()`.
   *
   * @throws rmm::out_of_memory if the sum would exceed `max_pool_bytes()`.
   */
  void reserve_bytes(std::size_t bytes);

  /**
   * @brief Subtracts `bytes` from `allocated_bytes()`.
   */
  void release_bytes(std::size_t bytes) noexcept;

  /**
   * @brief Allocates `bytes` from the pool on `stream`, whose bytes `reserve_bytes` has already
   *        added to `allocated_bytes()`.
   *
   * Releases the reserved bytes if the allocation fails.
   *
   * @throws rmm::out_of_memory or rmm::bad_alloc on a CUDA failure.
   */
  [[nodiscard]] void* allocate_reserved(::cuda::stream_ref stream, std::size_t bytes);

  /**
   * @brief Enqueues a free of `ptr` on `_private_stream`, waits for it, and subtracts `bytes`
   *        from `allocated_bytes()` on success.
   *
   * @return `cudaSuccess`, or the first failed CUDA runtime status without changing
   *         `allocated_bytes()`.
   */
  [[nodiscard]] cudaError_t free_on_private_stream(void* ptr, std::size_t bytes) noexcept;

  // Members are destroyed in reverse order: `_private_stream` (stream, then retained primary
  // context) before `_pool`.
  std::size_t const _max_pool_bytes;
  int const _visible_device_count;
  std::vector<int> const _accessing_devices;
  pool_handle const _pool;
  private_stream const _private_stream;
  std::atomic<std::size_t> _allocated_bytes{0};
};

}  // namespace detail
}  // namespace memory
}  // namespace cucascade
