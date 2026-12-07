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

#include <cucascade/error.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/pinned_host_pool_memory_resource.hpp>
#include <cucascade/nvtx.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace cucascade {
namespace memory {
namespace detail {

namespace {

void require_at_most(std::string_view name,
                     std::size_t value,
                     std::string_view limit_name,
                     std::size_t limit)
{
  if (value > limit) {
    CUCASCADE_FAIL("pinned_host_pool: " + std::string{name} + "=" + std::to_string(value) +
                   " exceeds " + std::string{limit_name} + "=" + std::to_string(limit));
  }
}

void validate(int numa_node, std::size_t max_pool_bytes, pinned_host_pool_options const& options)
{
  if (numa_node < 0) {
    CUCASCADE_FAIL("pinned_host_pool: numa_node must be 0 or more, got " +
                   std::to_string(numa_node));
  }
  if (max_pool_bytes == 0) { CUCASCADE_FAIL("pinned_host_pool: max_pool_bytes must not be 0"); }
  require_at_most(
    "initial_pool_bytes", options.initial_pool_bytes, "max_pool_bytes", max_pool_bytes);
  require_at_most("initial_pool_bytes",
                  options.initial_pool_bytes,
                  "release_threshold",
                  options.release_threshold);
}

/**
 * @brief Builds the message of every CUDA failure this file reports.
 *
 * @param context What failed, e.g., "allocation of 1024 bytes".
 * @param detail The description of the failure.
 * @return "pinned_host_pool: <context> failed: <detail>".
 */
[[nodiscard]] std::string failure_message(std::string_view context, std::string_view detail)
{
  std::string message{"pinned_host_pool: "};
  message.append(context).append(" failed: ").append(detail);
  return message;
}

/**
 * @brief Returns "<status name>: <status description>".
 */
[[nodiscard]] std::string describe(cudaError_t status)
{
  std::string description{cudaGetErrorName(status)};
  description.append(": ").append(cudaGetErrorString(status));
  return description;
}

/**
 * @brief Clears the failed `status` from the thread's last CUDA error, then throws
 *        `cucascade::cuda_error` describing it.
 */
[[noreturn]] void throw_cuda_error(cudaError_t status, std::string_view context)
{
  (void)cudaGetLastError();
  throw cucascade::cuda_error{failure_message(context, describe(status))};
}

/**
 * @brief Clears the failed `status` from the thread's last CUDA error, then throws the RMM
 *        exception that matches it.
 *
 * The type depends only on the status code: `cudaErrorMemoryAllocation` (the pool limit or host
 * memory is exhausted) becomes `rmm::out_of_memory`, and every other status becomes
 * `rmm::bad_alloc`.
 */
[[noreturn]] void throw_allocation_failure(cudaError_t status, std::size_t bytes)
{
  (void)cudaGetLastError();
  auto const message =
    failure_message("allocation of " + std::to_string(bytes) + " bytes", describe(status));
  if (status == cudaErrorMemoryAllocation) { throw rmm::out_of_memory{message}; }
  throw rmm::bad_alloc{message};
}

/**
 * @brief Logs a failed `status` from a `noexcept` path and clears it from the thread's last CUDA
 *        error, so a later unrelated `cudaGetLastError` does not see it.
 */
void report_failure(cudaError_t status) noexcept
{
  if (status != cudaSuccess) {
    (void)cudaGetLastError();
    CUCASCADE_ASSERT_CUDA_SUCCESS(status);
  }
}

/**
 * @brief The set of alignments the CUDA pool accepts; 0 is excluded by `std::has_single_bit`.
 */
[[nodiscard]] constexpr bool is_valid_alignment(std::size_t alignment) noexcept
{
  return std::has_single_bit(alignment) &&
         alignment <= pinned_host_pool_memory_resource::pool_alignment;
}

void require_valid_alignment(std::size_t alignment)
{
  if (!is_valid_alignment(alignment)) {
    CUCASCADE_FAIL("pinned_host_pool: alignment must be a power of two from 1 to " +
                   std::to_string(pinned_host_pool_memory_resource::pool_alignment) + ", got " +
                   std::to_string(alignment));
  }
}

[[nodiscard]] pool_handle create_pool(int numa_node, std::size_t max_pool_bytes)
{
  cudaMemPoolProps props{};
  props.allocType     = cudaMemAllocationTypePinned;
  props.handleTypes   = cudaMemHandleTypeNone;
  props.location.type = cudaMemLocationTypeHostNuma;
  props.location.id   = numa_node;
  props.maxSize       = max_pool_bytes;

  cudaMemPool_t pool{};
  if (auto const status = cudaMemPoolCreate(&pool, &props); status != cudaSuccess) {
    throw_cuda_error(status, "pool creation on NUMA node " + std::to_string(numa_node));
  }
  return pool_handle{pool};
}

/**
 * @brief Sets the reserved-byte threshold above which synchronization tries to release idle memory.
 */
void set_release_threshold(cudaMemPool_t pool, std::size_t release_threshold, int numa_node)
{
  std::uint64_t threshold = release_threshold;
  if (auto const status =
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);
      status != cudaSuccess) {
    throw_cuda_error(status, "release threshold setup on NUMA node " + std::to_string(numa_node));
  }
}

/**
 * @brief Gives every visible device read-write access to the pool.
 *
 * @return The number of visible devices.
 */
[[nodiscard]] int grant_device_access(cudaMemPool_t pool, int numa_node)
{
  int device_count{};
  if (auto const status = cudaGetDeviceCount(&device_count); status != cudaSuccess) {
    throw_cuda_error(status, "device count query on NUMA node " + std::to_string(numa_node));
  }
  for (int device = 0; device < device_count; ++device) {
    cudaMemAccessDesc desc{};
    desc.location.type = cudaMemLocationTypeDevice;
    desc.location.id   = device;
    desc.flags         = cudaMemAccessFlagsProtReadWrite;
    if (auto const status = cudaMemPoolSetAccess(pool, &desc, 1); status != cudaSuccess) {
      throw_cuda_error(status,
                       "access grant for device " + std::to_string(device) + " on NUMA node " +
                         std::to_string(numa_node));
    }
  }
  return device_count;
}

/**
 * @brief Makes device 0 the calling thread's current device for the guard's lifetime, then
 *        restores the previous device.
 *
 * A failed switch throws, so work started under the guard never runs on the caller's device by
 * mistake. When device 0 is already current, the guard changes nothing, which keeps a non-primary
 * context the caller made current on device 0.
 */
class device_zero_guard {
 public:
  explicit device_zero_guard(std::string_view operation) : _operation{operation}
  {
    if (auto const status = cudaGetDevice(&_previous_device); status != cudaSuccess) {
      throw_cuda_error(status, "current device query before " + std::string{_operation});
    }
    if (_previous_device != 0) {
      if (auto const status = cudaSetDevice(0); status != cudaSuccess) {
        throw_cuda_error(status, "switch to device 0 for " + std::string{_operation});
      }
      _switched = true;
    }
  }

  void restore()
  {
    if (_switched) {
      _switched = false;
      if (auto const status = cudaSetDevice(_previous_device); status != cudaSuccess) {
        throw_cuda_error(status,
                         "restore of device " + std::to_string(_previous_device) + " after " +
                           std::string{_operation});
      }
    }
  }

  ~device_zero_guard()
  {
    if (_switched) { report_failure(cudaSetDevice(_previous_device)); }
  }

  device_zero_guard(device_zero_guard const&)            = delete;
  device_zero_guard& operator=(device_zero_guard const&) = delete;
  device_zero_guard(device_zero_guard&&)                 = delete;
  device_zero_guard& operator=(device_zero_guard&&)      = delete;

 private:
  std::string_view _operation;
  int _previous_device{};
  bool _switched{false};
};

/**
 * @brief Creates the non-blocking private stream on device 0, leaving the caller's current device
 *        unchanged.
 *
 * RMM reports failures as `rmm::cuda_error`, which is translated to `cucascade::cuda_error`.
 */
[[nodiscard]] rmm::cuda_stream make_private_stream(int numa_node)
{
  auto const operation =
    "private stream creation on device 0 for NUMA node " + std::to_string(numa_node);
  device_zero_guard guard{operation};
  std::optional<rmm::cuda_stream> stream;
  try {
    stream.emplace(rmm::cuda_stream::flags::non_blocking);
  } catch (rmm::cuda_error const& e) {
    throw cucascade::cuda_error{failure_message(operation, e.what())};
  }
  guard.restore();
  return std::move(*stream);
}

/**
 * @brief Grows the pool by `bytes` by allocating and freeing them on `stream`, then waits for
 *        `stream`, so the memory is reserved and idle when the function returns.
 *
 * Does nothing for 0 bytes. The pre-grow bypasses `allocated_bytes()`, since no caller holds it.
 */
void pre_grow(cudaMemPool_t pool, cudaStream_t stream, std::size_t bytes, int numa_node)
{
  if (bytes == 0) { return; }
  CUCASCADE_FUNC_RANGE();
  auto const context =
    "pre-grow of " + std::to_string(bytes) + " bytes on NUMA node " + std::to_string(numa_node);
  device_zero_guard guard{context};
  void* ptr{};
  if (auto const status = cudaMallocFromPoolAsync(&ptr, bytes, pool, stream);
      status != cudaSuccess) {
    throw_cuda_error(status, context);
  }
  if (auto const status = cudaFreeAsync(ptr, stream); status != cudaSuccess) {
    // Best-effort release, so a destroyed pool is not kept alive by an allocation nobody holds.
    // `cudaFree` does not wait for `stream`, so wait for the allocation on `stream` first;
    // `device_zero_guard` ensures the synchronous free runs on device 0.
    if (cudaStreamSynchronize(stream) == cudaSuccess) { (void)cudaFree(ptr); }
    throw_cuda_error(status, context);
  }
  if (auto const status = cudaStreamSynchronize(stream); status != cudaSuccess) {
    throw_cuda_error(status, context);
  }
  guard.restore();
}

[[nodiscard]] std::size_t read_attribute(cudaMemPool_t pool,
                                         cudaMemPoolAttr attribute,
                                         char const* name)
{
  std::uint64_t value{};
  if (auto const status = cudaMemPoolGetAttribute(pool, attribute, &value); status != cudaSuccess) {
    throw_cuda_error(status, std::string{name} + " query");
  }
  return static_cast<std::size_t>(value);
}

}  // namespace

void pool_deleter::operator()(cudaMemPool_t pool) const noexcept
{
  report_failure(cudaMemPoolDestroy(pool));
}

struct pinned_host_pool_memory_resource_impl::created_pool {
  pool_handle pool;
  int device_count{};

  /**
   * @brief Validates the arguments before invoking the driver, then creates and sets up the pool.
   *
   * The pool is owned from the moment it is created, so a failure in a later step destroys it.
   */
  [[nodiscard]] static created_pool make(int numa_node,
                                         std::size_t max_pool_bytes,
                                         pinned_host_pool_options const& options)
  {
    validate(numa_node, max_pool_bytes, options);
    auto pool                           = create_pool(numa_node, max_pool_bytes);
    auto constexpr no_release_threshold = std::numeric_limits<std::size_t>::max();
    // The driver releases whole growth chunks, which can exceed a low release threshold, so the
    // synchronization that ends the pre-grow could release everything it reserved. When
    // pre-growing, keep all idle memory (via `no_release_threshold`) until the constructor sets the
    // configured threshold afterwards.
    auto const initial_threshold =
      (options.initial_pool_bytes > 0) ? no_release_threshold : options.release_threshold;
    set_release_threshold(pool.get(), initial_threshold, numa_node);
    auto const device_count = grant_device_access(pool.get(), numa_node);
    return created_pool{std::move(pool), device_count};
  }
};

pinned_host_pool_memory_resource_impl::pinned_host_pool_memory_resource_impl(
  int numa_node, std::size_t max_pool_bytes, pinned_host_pool_options const& options)
  : pinned_host_pool_memory_resource_impl{
      numa_node, max_pool_bytes, options, created_pool::make(numa_node, max_pool_bytes, options)}
{
}

pinned_host_pool_memory_resource_impl::pinned_host_pool_memory_resource_impl(
  int numa_node,
  std::size_t max_pool_bytes,
  pinned_host_pool_options const& options,
  created_pool created)
  : _max_pool_bytes{max_pool_bytes},
    _pool{std::move(created.pool)},
    _private_stream{make_private_stream(numa_node)}
{
  if (options.initial_pool_bytes > 0) {
    pre_grow(_pool.get(), _private_stream.value(), options.initial_pool_bytes, numa_node);
    if (options.release_threshold != std::numeric_limits<std::size_t>::max()) {
      set_release_threshold(_pool.get(), options.release_threshold, numa_node);
    }
  }
  CUCASCADE_LOG_DEBUG(
    "pinned_host_pool: created on NUMA node {} with max_pool_bytes={}, release_threshold={}, "
    "initial_pool_bytes={}, accessible from {} visible devices",
    numa_node,
    max_pool_bytes,
    options.release_threshold,
    options.initial_pool_bytes,
    created.device_count);
}

void pinned_host_pool_memory_resource_impl::reserve_bytes(std::size_t bytes)
{
  auto allocated = _allocated_bytes.load(std::memory_order_relaxed);
  do {
    if (bytes > _max_pool_bytes - allocated) {
      throw rmm::out_of_memory{
        "pinned_host_pool: allocation of " + std::to_string(bytes) + " bytes with " +
        std::to_string(allocated) +
        " bytes allocated exceeds max_pool_bytes=" + std::to_string(_max_pool_bytes)};
    }
  } while (!_allocated_bytes.compare_exchange_weak(
    allocated, allocated + bytes, std::memory_order_relaxed));
}

void pinned_host_pool_memory_resource_impl::release_bytes(std::size_t bytes) noexcept
{
  [[maybe_unused]] auto const previous =
    _allocated_bytes.fetch_sub(bytes, std::memory_order_relaxed);
  assert(previous >= bytes);
}

::cuda::stream_ref pinned_host_pool_memory_resource_impl::private_stream() const noexcept
{
  return ::cuda::stream_ref{_private_stream.value()};
}

void* pinned_host_pool_memory_resource_impl::allocate(::cuda::stream_ref stream,
                                                      std::size_t bytes,
                                                      std::size_t alignment)
{
  CUCASCADE_FUNC_RANGE();
  require_valid_alignment(alignment);
  if (bytes == 0) { return nullptr; }
  // The driver rounds up the pool size, so it cannot enforce the exact limit; the counter does.
  reserve_bytes(bytes);
  void* ptr{};
  if (auto const status = cudaMallocFromPoolAsync(&ptr, bytes, _pool.get(), stream.get());
      status != cudaSuccess) {
    release_bytes(bytes);
    throw_allocation_failure(status, bytes);
  }
  assert(reinterpret_cast<std::uintptr_t>(ptr) % pinned_host_pool_memory_resource::pool_alignment ==
         0);
  return ptr;
}

void pinned_host_pool_memory_resource_impl::deallocate(
  ::cuda::stream_ref stream,
  void* ptr,
  std::size_t bytes,
  [[maybe_unused]] std::size_t alignment) noexcept
{
  CUCASCADE_FUNC_RANGE();
  assert(is_valid_alignment(alignment));
  if (ptr == nullptr || bytes == 0) { return; }
  // A failed free leaves the allocation live in the pool, so keep its bytes counted.
  if (auto const status = cudaFreeAsync(ptr, stream.get()); status == cudaSuccess) {
    release_bytes(bytes);
  } else {
    report_failure(status);
  }
}

void* pinned_host_pool_memory_resource_impl::allocate_sync(std::size_t bytes, std::size_t alignment)
{
  CUCASCADE_FUNC_RANGE();
  void* const ptr = allocate(private_stream(), bytes, alignment);
  if (ptr == nullptr) { return nullptr; }
  if (auto const status = cudaStreamSynchronize(_private_stream.value()); status != cudaSuccess) {
    // Best-effort rollback: release the counter only if the free is enqueued and completes.
    if (auto const free_status = cudaFreeAsync(ptr, _private_stream.value());
        free_status == cudaSuccess) {
      if (auto const sync_status = cudaStreamSynchronize(_private_stream.value());
          sync_status == cudaSuccess) {
        release_bytes(bytes);
      } else {
        (void)cudaGetLastError();
      }
    } else {
      (void)cudaGetLastError();
    }
    throw_allocation_failure(status, bytes);
  }
  return ptr;
}

void pinned_host_pool_memory_resource_impl::deallocate_sync(
  void* ptr, std::size_t bytes, [[maybe_unused]] std::size_t alignment) noexcept
{
  CUCASCADE_FUNC_RANGE();
  assert(is_valid_alignment(alignment));
  if (ptr == nullptr || bytes == 0) { return; }
  if (auto const free_status = cudaFreeAsync(ptr, _private_stream.value());
      free_status == cudaSuccess) {
    if (auto const sync_status = cudaStreamSynchronize(_private_stream.value());
        sync_status == cudaSuccess) {
      release_bytes(bytes);
    } else {
      report_failure(sync_status);
    }
  } else {
    report_failure(free_status);
  }
}

void pinned_host_pool_memory_resource_impl::trim_to(std::size_t bytes)
{
  CUCASCADE_FUNC_RANGE();
  if (auto const status = cudaMemPoolTrimTo(_pool.get(), bytes); status != cudaSuccess) {
    throw_cuda_error(status, "trim to " + std::to_string(bytes) + " bytes");
  }
}

std::size_t pinned_host_pool_memory_resource_impl::reserved_bytes() const
{
  return read_attribute(_pool.get(), cudaMemPoolAttrReservedMemCurrent, "reserved_bytes");
}

std::size_t pinned_host_pool_memory_resource_impl::used_bytes() const
{
  return read_attribute(_pool.get(), cudaMemPoolAttrUsedMemCurrent, "used_bytes");
}

}  // namespace detail

pinned_host_pool_memory_resource::pinned_host_pool_memory_resource(
  int numa_node, std::size_t max_pool_bytes, pinned_host_pool_options const& options)
  : shared_base{[&] {
      nvtx3::scoped_range_in<libcucascade_domain> const range{"pinned_host_pool_memory_resource"};
      return ::cuda::mr::make_shared_resource<detail::pinned_host_pool_memory_resource_impl>(
        numa_node, max_pool_bytes, options);
    }()}
{
}

}  // namespace memory
}  // namespace cucascade
