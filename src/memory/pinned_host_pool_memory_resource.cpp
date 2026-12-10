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

#include "driver_stream.hpp"

#include <cucascade/error.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/pinned_host_pool_memory_resource.hpp>
#include <cucascade/nvtx.hpp>

#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

namespace cucascade {
namespace memory {
namespace detail {

namespace {

constexpr std::string_view pool_component = "pinned_host_pool";
constexpr auto no_release_threshold       = std::numeric_limits<std::size_t>::max();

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

/**
 * @brief Returns the number of visible devices.
 *
 * @param context What the count is needed for, e.g., "pool setup on NUMA node 0".
 */
[[nodiscard]] int visible_device_count(std::string_view context)
{
  int device_count{};
  if (auto const status = cudaGetDeviceCount(&device_count); status != cudaSuccess) {
    throw_cuda_error(pool_component, status, "device count query for " + std::string{context});
  }
  return device_count;
}

/**
 * @brief Throws `cucascade::logic_error` unless `device` is in `[0, device_count)`.
 */
void require_visible_device(int device, int device_count)
{
  if (device < 0 || device >= device_count) {
    CUCASCADE_FAIL("pinned_host_pool: device " + std::to_string(device) +
                   " is not a visible device; expected an id from 0 to " +
                   std::to_string(device_count - 1));
  }
}

/**
 * @brief Checks the requested device ids, then returns the devices that may access the pool,
 *        sorted and without duplicates.
 *
 * @param requested `pinned_host_pool_options::accessing_devices`; empty means every visible
 *        device.
 * @param device_count The number of visible devices.
 */
[[nodiscard]] std::vector<int> resolve_accessing_devices(std::vector<int> requested,
                                                         int device_count)
{
  // `cudaGetDeviceCount` fails rather than report no devices, so the result is never empty.
  assert(device_count > 0);
  if (requested.empty()) {
    requested.resize(static_cast<std::size_t>(device_count));
    std::iota(requested.begin(), requested.end(), 0);
    return requested;
  }
  for (int const device : requested) {
    require_visible_device(device, device_count);
  }
  std::ranges::sort(requested);
  auto const duplicates = std::ranges::unique(requested);
  requested.erase(duplicates.begin(), duplicates.end());
  return requested;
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
    throw_cuda_error(
      pool_component, status, "pool creation on NUMA node " + std::to_string(numa_node));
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
    throw_cuda_error(
      pool_component, status, "release threshold setup on NUMA node " + std::to_string(numa_node));
  }
}

[[nodiscard]] cudaMemLocation device_location(int device) noexcept
{
  cudaMemLocation location{};
  location.type = cudaMemLocationTypeDevice;
  location.id   = device;
  return location;
}

[[nodiscard]] cudaMemAccessFlags read_access(cudaMemPool_t pool, int device)
{
  auto location = device_location(device);
  cudaMemAccessFlags flags{};
  if (auto const status = cudaMemPoolGetAccess(&flags, pool, &location); status != cudaSuccess) {
    throw_cuda_error(pool_component, status, "access query for device " + std::to_string(device));
  }
  return flags;
}

/**
 * @brief Gives each device in `accessing_devices` read-write access to the pool and revokes any
 *        access the other visible devices have.
 *
 * Unlisted devices are queried first and revoked only if they have access, so an unlisted device is
 * left untouched when it has none.
 */
void set_device_access(cudaMemPool_t pool,
                       std::vector<int> const& accessing_devices,
                       int device_count,
                       int numa_node)
{
  for (int device = 0; device < device_count; ++device) {
    bool const listed = std::ranges::binary_search(accessing_devices, device);
    if (!listed && read_access(pool, device) == cudaMemAccessFlagsProtNone) { continue; }
    cudaMemAccessDesc desc{};
    desc.location = device_location(device);
    desc.flags    = listed ? cudaMemAccessFlagsProtReadWrite : cudaMemAccessFlagsProtNone;
    if (auto const status = cudaMemPoolSetAccess(pool, &desc, 1); status != cudaSuccess) {
      throw_cuda_error(pool_component,
                       status,
                       std::string{listed ? "access grant" : "access revocation"} + " for device " +
                         std::to_string(device) + " on NUMA node " + std::to_string(numa_node));
    }
  }
}

/**
 * @brief Returns the device ids separated by ", ".
 */
[[nodiscard]] std::string join(std::vector<int> const& devices)
{
  std::string joined;
  for (int const device : devices) {
    if (!joined.empty()) { joined.append(", "); }
    joined.append(std::to_string(device));
  }
  return joined;
}

/**
 * @brief Creates and sets up the pool.
 *
 * The pool is owned from the moment it is created, so a failure in a later step destroys it.
 */
[[nodiscard]] pool_handle make_pool(int numa_node,
                                    std::size_t max_pool_bytes,
                                    pinned_host_pool_options const& options,
                                    std::vector<int> const& accessing_devices,
                                    int device_count)
{
  auto pool = create_pool(numa_node, max_pool_bytes);
  // The driver releases whole growth steps, so a finite threshold could reclaim the pre-grown
  // backing at its own synchronization. Apply the requested threshold after pre-growth instead.
  auto const initial_threshold =
    options.initial_pool_bytes > 0 ? no_release_threshold : options.release_threshold;
  set_release_threshold(pool.get(), initial_threshold, numa_node);
  set_device_access(pool.get(), accessing_devices, device_count, numa_node);
  return pool;
}

/**
 * @brief Grows the pool by `bytes` by allocating and freeing them on `stream`, then waits for
 *        `stream`, so the memory is reserved and idle when the function returns.
 *
 * Runs in `stream`'s primary context and bypasses `allocated_bytes()`, since no caller holds it.
 */
void pre_grow(cudaMemPool_t pool, private_stream const& stream, std::size_t bytes, int numa_node)
{
  CUCASCADE_FUNC_RANGE();
  auto const operation =
    "pre-grow of " + std::to_string(bytes) + " bytes on NUMA node " + std::to_string(numa_node);
  in_context(stream.context(), pool_component, operation, [&] {
    void* ptr{};
    if (auto const status = cudaMallocFromPoolAsync(&ptr, bytes, pool, stream.get());
        status != cudaSuccess) {
      throw_cuda_error(pool_component, status, operation);
    }
    if (auto const status = cudaFreeAsync(ptr, stream.get()); status != cudaSuccess) {
      // Best-effort release, so a destroyed pool is not kept alive by an allocation nobody holds.
      // `cudaFree` does not wait for `stream`, so wait for the allocation on `stream` first.
      if (cudaStreamSynchronize(stream.get()) == cudaSuccess) { (void)cudaFree(ptr); }
      throw_cuda_error(pool_component, status, operation);
    }
    if (auto const status = cudaStreamSynchronize(stream.get()); status != cudaSuccess) {
      throw_cuda_error(pool_component, status, operation);
    }
  });
}

[[nodiscard]] std::size_t read_attribute(cudaMemPool_t pool,
                                         cudaMemPoolAttr attribute,
                                         char const* name)
{
  std::uint64_t value{};
  if (auto const status = cudaMemPoolGetAttribute(pool, attribute, &value); status != cudaSuccess) {
    throw_cuda_error(pool_component, status, std::string{name} + " query");
  }
  return static_cast<std::size_t>(value);
}

}  // namespace

void pool_deleter::operator()(cudaMemPool_t pool) const noexcept
{
  report_failure(cudaMemPoolDestroy(pool));
}

pinned_host_pool_memory_resource_impl::validated_tag
pinned_host_pool_memory_resource_impl::validate_arguments(int numa_node,
                                                          std::size_t max_pool_bytes,
                                                          pinned_host_pool_options const& options)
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
  for (int const device : options.accessing_devices) {
    if (device < 0) {
      CUCASCADE_FAIL("pinned_host_pool: device " + std::to_string(device) +
                     " is not a visible device; expected a non-negative id");
    }
  }
  return validated_tag{};
}

pinned_host_pool_memory_resource_impl::pinned_host_pool_memory_resource_impl(
  int numa_node, std::size_t max_pool_bytes, pinned_host_pool_options const& options)
  : pinned_host_pool_memory_resource_impl{
      validate_arguments(numa_node, max_pool_bytes, options), numa_node, max_pool_bytes, options}
{
}

pinned_host_pool_memory_resource_impl::pinned_host_pool_memory_resource_impl(
  validated_tag, int numa_node, std::size_t max_pool_bytes, pinned_host_pool_options const& options)
  : _max_pool_bytes{max_pool_bytes},
    _visible_device_count{
      visible_device_count("pool setup on NUMA node " + std::to_string(numa_node))},
    _accessing_devices{resolve_accessing_devices(options.accessing_devices, _visible_device_count)},
    _pool{
      make_pool(numa_node, _max_pool_bytes, options, _accessing_devices, _visible_device_count)},
    _private_stream{_accessing_devices.front(), pool_component}
{
  if (options.initial_pool_bytes > 0) {
    pre_grow(_pool.get(), _private_stream, options.initial_pool_bytes, numa_node);
    if (options.release_threshold != no_release_threshold) {
      set_release_threshold(_pool.get(), options.release_threshold, numa_node);
    }
  }
  CUCASCADE_LOG_DEBUG(
    "pinned_host_pool: created on NUMA node {} with max_pool_bytes={}, release_threshold={}, "
    "initial_pool_bytes={}, accessible from devices [{}]",
    numa_node,
    max_pool_bytes,
    options.release_threshold,
    options.initial_pool_bytes,
    join(_accessing_devices));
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

cudaError_t pinned_host_pool_memory_resource_impl::free_on_private_stream(
  void* ptr, std::size_t bytes) noexcept
{
  if (auto const status = cudaFreeAsync(ptr, _private_stream.get()); status != cudaSuccess) {
    return status;
  }
  if (auto const status = cudaStreamSynchronize(_private_stream.get()); status != cudaSuccess) {
    return status;
  }
  release_bytes(bytes);
  return cudaSuccess;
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
  return allocate_reserved(stream, bytes);
}

void* pinned_host_pool_memory_resource_impl::allocate_reserved(::cuda::stream_ref stream,
                                                               std::size_t bytes)
{
  void* ptr{};
  if (auto const status = cudaMallocFromPoolAsync(&ptr, bytes, _pool.get(), stream.get());
      status != cudaSuccess) {
    release_bytes(bytes);
    throw_allocation_failure(
      pool_component, status, "allocation of " + std::to_string(bytes) + " bytes");
  }
  assert(reinterpret_cast<std::uintptr_t>(ptr) % pinned_host_pool_memory_resource::pool_alignment ==
         0);
  return ptr;
}

cudaError_t pinned_host_pool_memory_resource_impl::try_deallocate(
  ::cuda::stream_ref stream,
  void* ptr,
  std::size_t bytes,
  [[maybe_unused]] std::size_t alignment) noexcept
{
  CUCASCADE_FUNC_RANGE();
  assert(is_valid_alignment(alignment));
  if (ptr == nullptr || bytes == 0) { return cudaSuccess; }
  // A failed free leaves the allocation live in the pool, so keep its bytes counted.
  if (auto const status = cudaFreeAsync(ptr, stream.get()); status != cudaSuccess) {
    return status;
  }
  release_bytes(bytes);
  return cudaSuccess;
}

void pinned_host_pool_memory_resource_impl::deallocate(::cuda::stream_ref stream,
                                                       void* ptr,
                                                       std::size_t bytes,
                                                       std::size_t alignment) noexcept
{
  CUCASCADE_FUNC_RANGE();
  report_failure(try_deallocate(stream, ptr, bytes, alignment));
}

void* pinned_host_pool_memory_resource_impl::allocate_sync(std::size_t bytes, std::size_t alignment)
{
  CUCASCADE_FUNC_RANGE();
  require_valid_alignment(alignment);
  if (bytes == 0) { return nullptr; }
  // Reserve before switching context so an over-limit request throws out_of_memory without any
  // CUDA call.
  reserve_bytes(bytes);
  context_scope scope{_private_stream.context()};
  if (auto const status = scope.status(); status != CUDA_SUCCESS) {
    release_bytes(bytes);
    throw rmm::bad_alloc{
      failure_message(pool_component,
                      "switch to the private stream's context for an allocation of " +
                        std::to_string(bytes) + " bytes",
                      describe(status))};
  }
  void* const ptr = allocate_reserved(_private_stream.ref(), bytes);
  if (auto const status = cudaStreamSynchronize(_private_stream.get()); status != cudaSuccess) {
    // Best-effort rollback: release the counter only if the free is enqueued and completes.
    if (free_on_private_stream(ptr, bytes) != cudaSuccess) { (void)cudaGetLastError(); }
    throw_allocation_failure(
      pool_component, status, "allocation of " + std::to_string(bytes) + " bytes");
  }
  if (auto const status = scope.restore(); status != CUDA_SUCCESS) {
    // Re-enter the private stream's context for best-effort rollback so a runtime free cannot
    // lazily create a context on device 0 when the thread was left without a current context.
    context_scope const rollback_scope{_private_stream.context()};
    if (rollback_scope.status() == CUDA_SUCCESS &&
        free_on_private_stream(ptr, bytes) != cudaSuccess) {
      (void)cudaGetLastError();
    }
    throw rmm::bad_alloc{
      failure_message(pool_component,
                      "restore the calling thread's context after an allocation of " +
                        std::to_string(bytes) + " bytes",
                      describe(status))};
  }
  return ptr;
}

void pinned_host_pool_memory_resource_impl::deallocate_sync(
  void* ptr, std::size_t bytes, [[maybe_unused]] std::size_t alignment) noexcept
{
  CUCASCADE_FUNC_RANGE();
  assert(is_valid_alignment(alignment));
  if (ptr == nullptr || bytes == 0) { return; }
  context_scope const scope{_private_stream.context()};
  if (scope.status() != CUDA_SUCCESS) {
    report_failure(scope.status());
    return;
  }
  // A failed free leaves the allocation live in the pool, so keep its bytes counted.
  report_failure(free_on_private_stream(ptr, bytes));
}

void pinned_host_pool_memory_resource_impl::trim_to(std::size_t bytes)
{
  CUCASCADE_FUNC_RANGE();
  if (auto const status = cudaMemPoolTrimTo(_pool.get(), bytes); status != cudaSuccess) {
    throw_cuda_error(pool_component, status, "trim to " + std::to_string(bytes) + " bytes");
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

bool pinned_host_pool_memory_resource_impl::is_accessible_from(int device) const
{
  require_visible_device(device, _visible_device_count);
  return read_access(_pool.get(), device) == cudaMemAccessFlagsProtReadWrite;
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
