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
#include <cucascade/memory/pinned_host_mempool_resource.hpp>

#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace cucascade {
namespace memory {

namespace {

[[nodiscard]] int visible_device_count() noexcept
{
  int count = 0;
  if (::cudaGetDeviceCount(&count) != cudaSuccess) {
    (void)::cudaGetLastError();
    return 0;
  }
  return count;
}

/// Whether every visible device reports @p attribute as non-zero.
[[nodiscard]] bool all_devices_have(cudaDeviceAttr attribute) noexcept
{
  int const count = visible_device_count();
  if (count == 0) { return false; }
  for (int device = 0; device < count; ++device) {
    int value = 0;
    if (::cudaDeviceGetAttribute(&value, attribute, device) != cudaSuccess) {
      (void)::cudaGetLastError();
      return false;
    }
    if (value == 0) { return false; }
  }
  return true;
}

[[nodiscard]] bool is_power_of_two(std::size_t value) noexcept
{
  return value != 0 && (value & (value - 1)) == 0;
}

}  // namespace

bool pinned_host_mempool_resource::is_supported() noexcept
{
  return all_devices_have(cudaDevAttrMemoryPoolsSupported) &&
         all_devices_have(cudaDevAttrHostNumaMemoryPoolsSupported);
}

bool pinned_host_mempool_resource::pageable_memory_access_supported() noexcept
{
  return all_devices_have(cudaDevAttrPageableMemoryAccess);
}

pinned_host_mempool_resource::pinned_host_mempool_resource(pinned_host_mempool_config config)
  : _config(std::move(config)),
    _malloc_threshold(_config.malloc_threshold),
    _numa_refresh_interval(_config.numa_refresh_interval)
{
  if (_config.numa_nodes.empty()) {
    throw std::invalid_argument("pinned_host_mempool_resource: no NUMA nodes configured");
  }
  if (_config.fallback_numa_node < 0) { _config.fallback_numa_node = _config.numa_nodes.front(); }
  if (std::ranges::find(_config.numa_nodes, _config.fallback_numa_node) ==
      _config.numa_nodes.end()) {
    throw std::invalid_argument("pinned_host_mempool_resource: fallback NUMA node " +
                                std::to_string(_config.fallback_numa_node) +
                                " is not one of the configured nodes");
  }

  int const device_count = visible_device_count();
  if (device_count == 0) {
    throw std::invalid_argument("pinned_host_mempool_resource: no CUDA devices are visible");
  }
  std::vector<cudaMemAccessDesc> access(static_cast<std::size_t>(device_count));
  for (int device = 0; device < device_count; ++device) {
    auto& desc         = access[static_cast<std::size_t>(device)];
    desc.location.type = cudaMemLocationTypeDevice;
    desc.location.id   = device;
    desc.flags         = cudaMemAccessFlagsProtReadWrite;
  }

  // Room for every pool first, so a created pool is never lost to a failed push_back.
  _pools.reserve(_config.numa_nodes.size());
  try {
    for (int const node : _config.numa_nodes) {
      if (std::ranges::any_of(_pools, [&](pool_entry const& e) { return e.numa_node == node; })) {
        continue;  // a node listed twice shares its pool
      }
      cudaMemPoolProps props{};
      props.allocType     = cudaMemAllocationTypePinned;
      props.handleTypes   = cudaMemHandleTypeNone;
      props.location.type = cudaMemLocationTypeHostNuma;
      // A host without NUMA ids has everything on node 0.
      props.location.id = std::max(node, 0);
      props.maxSize     = _config.max_pool_size;

      cudaMemPool_t pool = nullptr;
      CUCASCADE_CUDA_TRY(::cudaMemPoolCreate(&pool, &props));
      _pools.push_back(pool_entry{node, pool});

      // Host-located pools are only host-accessible by default.
      CUCASCADE_CUDA_TRY(::cudaMemPoolSetAccess(pool, access.data(), access.size()));
      // Never trim at synchronization points: a trimmed pool would grow back
      // through the driver on the hot path, which is what this class avoids.
      std::uint64_t release_threshold = std::numeric_limits<std::uint64_t>::max();
      CUCASCADE_CUDA_TRY(
        ::cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &release_threshold));
    }

    // Index the pools by node for a branch-light lookup on the hot path.
    int max_node = -1;
    for (auto const& entry : _pools) {
      max_node = std::max(max_node, entry.numa_node);
    }
    _pool_by_node.assign(static_cast<std::size_t>(max_node + 1), nullptr);
    for (auto const& entry : _pools) {
      if (entry.numa_node >= 0) {
        _pool_by_node[static_cast<std::size_t>(entry.numa_node)] = entry.pool;
      }
      if (entry.numa_node == _config.fallback_numa_node) { _fallback_pool = entry.pool; }
    }

    // Pre-reserve: one allocation per pool, freed straight back. The memory
    // stays with the pool (unbounded release threshold) for later allocations
    // of any size to be carved from.
    auto const initial = _config.max_pool_size == 0
                           ? _config.initial_pool_size
                           : std::min(_config.initial_pool_size, _config.max_pool_size);
    if (initial > 0) {
      cudaStream_t const stream = cudaStreamPerThread;
      for (auto const& entry : _pools) {
        void* ptr = nullptr;
        CUCASCADE_CUDA_TRY(::cudaMallocFromPoolAsync(&ptr, initial, entry.pool, stream));
        CUCASCADE_CUDA_TRY(::cudaFreeAsync(ptr, stream));
      }
      CUCASCADE_CUDA_TRY(::cudaStreamSynchronize(stream));
    }
  } catch (...) {
    destroy_pools();
    throw;
  }
}

pinned_host_mempool_resource::~pinned_host_mempool_resource() { destroy_pools(); }

void pinned_host_mempool_resource::destroy_pools() noexcept
{
  for (auto const& entry : _pools) {
    // Outstanding allocations keep the pool's memory alive until they are
    // freed; the driver releases the pool afterwards.
    if (::cudaMemPoolDestroy(entry.pool) != cudaSuccess) { (void)::cudaGetLastError(); }
  }
  _pools.clear();
  _pool_by_node.clear();
  _fallback_pool = nullptr;
}

cudaMemPool_t pinned_host_mempool_resource::pool_for_numa_node(int numa_node) const noexcept
{
  if (numa_node >= 0 && static_cast<std::size_t>(numa_node) < _pool_by_node.size()) {
    if (auto* pool = _pool_by_node[static_cast<std::size_t>(numa_node)]; pool != nullptr) {
      return pool;
    }
  }
  return _fallback_pool;
}

cudaMemPool_t pinned_host_mempool_resource::pool_for_current_thread() const noexcept
{
  return pool_for_numa_node(cached_thread_numa_node(_numa_refresh_interval));
}

void* pinned_host_mempool_resource::allocate(::cuda::stream_ref stream,
                                             std::size_t bytes,
                                             std::size_t alignment)
{
  if (bytes == 0) { return nullptr; }
  if (!is_power_of_two(alignment)) {
    throw std::invalid_argument("pinned_host_mempool_resource: alignment " +
                                std::to_string(alignment) + " is not a power of two");
  }

  if (uses_malloc(bytes)) {
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, std::max(alignment, alignof(std::max_align_t)), bytes) != 0) {
      throw pinned_host_pool_exhausted("pinned_host_mempool_resource: malloc of " +
                                       std::to_string(bytes) + " bytes failed");
    }
    return ptr;
  }

  if (alignment > max_pool_alignment) {
    throw std::invalid_argument("pinned_host_mempool_resource: alignment " +
                                std::to_string(alignment) + " exceeds the pool's " +
                                std::to_string(max_pool_alignment));
  }
  void* ptr = nullptr;
  auto const status =
    ::cudaMallocFromPoolAsync(&ptr, bytes, pool_for_current_thread(), stream.get());
  if (status != cudaSuccess) {
    (void)::cudaGetLastError();
    auto message = "pinned_host_mempool_resource: allocating " + std::to_string(bytes) +
                   " bytes failed: " + ::cudaGetErrorString(status);
    if (status == cudaErrorMemoryAllocation) { throw pinned_host_pool_exhausted(message); }
    throw rmm::bad_alloc(message);
  }
  // Pool blocks are at least max_pool_alignment aligned; check rather than trust.
  if ((reinterpret_cast<std::uintptr_t>(ptr) & (alignment - 1)) != 0) {
    deallocate(stream, ptr, bytes, alignment);
    throw rmm::bad_alloc("pinned_host_mempool_resource: pool returned memory aligned below " +
                         std::to_string(alignment));
  }
  return ptr;
}

void pinned_host_mempool_resource::deallocate(::cuda::stream_ref stream,
                                              void* ptr,
                                              std::size_t bytes,
                                              [[maybe_unused]] std::size_t alignment) noexcept
{
  if (ptr == nullptr) { return; }
  if (uses_malloc(bytes)) {
    // Stream-ordered like a pool free: work queued on @p stream may still read
    // the buffer (e.g. a kernel through HMM/ATS), so free it once that work is
    // done. The host function only calls free(), which makes no CUDA call.
    auto const release = [](void* p) {
      std::free(p);  // NOLINT(cppcoreguidelines-no-malloc): paired with posix_memalign
    };
    if (::cudaLaunchHostFunc(stream.get(), release, ptr) != cudaSuccess) {
      (void)::cudaGetLastError();
      // Cannot enqueue: wait for the stream instead. If even that fails the
      // stream's state is unknown, so leak the buffer rather than risk a read
      // of freed memory.
      if (::cudaStreamSynchronize(stream.get()) != cudaSuccess) {
        (void)::cudaGetLastError();
        return;
      }
      release(ptr);
    }
    return;
  }
  // The pool is found from the pointer, so a block goes home whichever thread
  // or NUMA node frees it.
  if (::cudaFreeAsync(ptr, stream.get()) != cudaSuccess) {
    // Nothing to report to from here; the block stays with its pool, which the
    // driver frees with the pool. Clear the error so it is not misattributed.
    (void)::cudaGetLastError();
  }
}

void* pinned_host_mempool_resource::allocate_sync(std::size_t bytes, std::size_t alignment)
{
  ::cuda::stream_ref const stream{cudaStreamPerThread};
  void* ptr = allocate(stream, bytes, alignment);
  if (ptr == nullptr || uses_malloc(bytes)) { return ptr; }
  auto const status = ::cudaStreamSynchronize(stream.get());
  if (status != cudaSuccess) {
    (void)::cudaGetLastError();
    deallocate(stream, ptr, bytes, alignment);
    CUCASCADE_CUDA_TRY(status);
  }
  return ptr;
}

void pinned_host_mempool_resource::deallocate_sync(void* ptr,
                                                   std::size_t bytes,
                                                   std::size_t alignment) noexcept
{
  deallocate(::cuda::stream_ref{cudaStreamPerThread}, ptr, bytes, alignment);
}

pinned_host_mempool_node_view::pinned_host_mempool_node_view(pinned_host_mempool_resource& resource,
                                                             int numa_node) noexcept
  // Aliasing constructor with an empty owner: borrows the resource.
  : _resource(std::shared_ptr<pinned_host_mempool_resource>{}, &resource),
    _numa_node(numa_node),
    _pool(resource.pool_for_numa_node(numa_node))
{
}

pinned_host_mempool_node_view::pinned_host_mempool_node_view(
  std::shared_ptr<pinned_host_mempool_resource> resource, int numa_node)
  : _resource(std::move(resource)), _numa_node(numa_node), _pool(nullptr)
{
  if (!_resource) {
    throw std::invalid_argument("pinned_host_mempool_node_view: no pool resource given");
  }
  _pool = _resource->pool_for_numa_node(numa_node);
}

void* pinned_host_mempool_node_view::allocate(::cuda::stream_ref,
                                              std::size_t bytes,
                                              std::size_t alignment)
{
  if (bytes == 0) { return nullptr; }
  if (!is_power_of_two(alignment) || alignment > pinned_host_mempool_resource::max_pool_alignment) {
    throw std::invalid_argument("pinned_host_mempool_node_view: unsupported alignment " +
                                std::to_string(alignment));
  }
  // Not on the caller's stream: the fixed-size resource passes the legacy default stream, and
  // allocating there (then waiting for it) would wait for all earlier work on every blocking
  // stream of the device.  The per-thread default stream waits only for the legacy stream.
  cudaStream_t const own = cudaStreamPerThread;
  void* ptr              = nullptr;
  auto status            = ::cudaMallocFromPoolAsync(&ptr, bytes, _pool, own);
  if (status == cudaSuccess) {
    status = ::cudaStreamSynchronize(own);
    if (status != cudaSuccess) {
      (void)::cudaGetLastError();
      deallocate(::cuda::stream_ref{own}, ptr, bytes, alignment);
    }
  }
  if (status != cudaSuccess) {
    (void)::cudaGetLastError();
    auto message = "pinned_host_mempool_node_view: allocating " + std::to_string(bytes) +
                   " bytes from the pool of NUMA node " + std::to_string(_numa_node) +
                   " failed: " + ::cudaGetErrorString(status);
    if (status == cudaErrorMemoryAllocation) { throw rmm::out_of_memory(message); }
    throw rmm::bad_alloc(message);
  }
  // Pool blocks are at least max_pool_alignment aligned; check rather than trust.
  if ((reinterpret_cast<std::uintptr_t>(ptr) & (alignment - 1)) != 0) {
    deallocate(::cuda::stream_ref{own}, ptr, bytes, alignment);
    throw rmm::bad_alloc("pinned_host_mempool_node_view: pool returned memory aligned below " +
                         std::to_string(alignment));
  }
  return ptr;
}

void pinned_host_mempool_node_view::deallocate(::cuda::stream_ref,
                                               void* ptr,
                                               [[maybe_unused]] std::size_t bytes,
                                               [[maybe_unused]] std::size_t alignment) noexcept
{
  if (ptr == nullptr) { return; }
  // On the per-thread default stream, whatever the caller passes (see allocate): the memory must
  // be unused by then, so the free need not be ordered after the caller's stream, and a free on
  // the legacy default stream would act as a barrier for every blocking stream of the device.
  if (::cudaFreeAsync(ptr, cudaStreamPerThread) != cudaSuccess) {
    // As for the pool resource: the block stays with its pool, freed with the pool.
    (void)::cudaGetLastError();
  }
}

void* pinned_host_mempool_node_view::allocate_sync(std::size_t bytes, std::size_t alignment)
{
  return allocate(::cuda::stream_ref{cudaStreamPerThread}, bytes, alignment);
}

void pinned_host_mempool_node_view::deallocate_sync(void* ptr,
                                                    std::size_t bytes,
                                                    std::size_t alignment) noexcept
{
  deallocate(::cuda::stream_ref{cudaStreamPerThread}, ptr, bytes, alignment);
}

DeviceMemoryResourceFactoryFn make_pinned_host_mempool_node_view_factory(
  std::shared_ptr<pinned_host_mempool_resource> pools)
{
  if (!pools) {
    throw std::invalid_argument(
      "make_pinned_host_mempool_node_view_factory: no pool resource given");
  }
  return [pools = std::move(pools)](int numa_node, std::size_t) {
    return ::cuda::mr::any_resource<::cuda::mr::device_accessible>{
      pinned_host_mempool_node_view{pools, numa_node}};
  };
}

std::vector<pinned_host_mempool_resource::pool_stats> pinned_host_mempool_resource::stats() const
{
  std::vector<pool_stats> out;
  out.reserve(_pools.size());
  for (auto const& entry : _pools) {
    pool_stats s{entry.numa_node, 0, 0, 0, 0};
    CUCASCADE_CUDA_TRY(
      ::cudaMemPoolGetAttribute(entry.pool, cudaMemPoolAttrReservedMemCurrent, &s.reserved_bytes));
    CUCASCADE_CUDA_TRY(
      ::cudaMemPoolGetAttribute(entry.pool, cudaMemPoolAttrUsedMemCurrent, &s.used_bytes));
    CUCASCADE_CUDA_TRY(::cudaMemPoolGetAttribute(
      entry.pool, cudaMemPoolAttrReservedMemHigh, &s.reserved_bytes_high));
    CUCASCADE_CUDA_TRY(
      ::cudaMemPoolGetAttribute(entry.pool, cudaMemPoolAttrUsedMemHigh, &s.used_bytes_high));
    out.push_back(s);
  }
  return out;
}

}  // namespace memory
}  // namespace cucascade
