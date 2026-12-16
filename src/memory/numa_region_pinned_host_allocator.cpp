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

#include "numa_affinity.hpp"

#include <cucascade/error.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/numa_region_pinned_host_allocator.hpp>

#include <cuda_runtime.h>

#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <array>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstring>
#include <fstream>
#include <string>
#include <tuple>
#include <utility>

namespace cucascade {
namespace memory {

namespace {

/// Faults in every page of [ptr, ptr + bytes) for writing. Returns 0 or an errno value.
int prefault(void* ptr, std::size_t bytes)
{
#ifdef MADV_POPULATE_WRITE
  // Unlike touching the pages, this reports a shortage as ENOMEM instead of raising SIGBUS
  // or invoking the OOM killer.
  if (madvise(ptr, bytes, MADV_POPULATE_WRITE) == 0) { return 0; }
  if (errno != EINVAL) { return errno; }  // EINVAL: kernel older than 5.14
#endif
  auto* const p   = static_cast<volatile char*>(ptr);
  auto const page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
  for (std::size_t off = 0; off < bytes; off += page) {
    p[off] = 0;
  }
  return 0;
}

/// Owns an anonymous private mapping whose pages are bound to one NUMA node.
///
/// An inaccessible guard page follows the mapping so that it never shares a VMA with an adjacent
/// region: O_DIRECT reads into separately registered regions that the kernel merged into one VMA
/// corrupted data and hung GPU copies (Xid 72) on 6.17 64K-page kernels.
class node_mapping {
 public:
  /// Maps @p bytes on @p node. Throws rmm::bad_alloc if the mapping fails. The binding is best
  /// effort: the pages follow the default policy if the node is unknown or not allowed.
  node_mapping(std::size_t bytes, int node)
    : _ptr(mmap(
        nullptr, mapped_bytes(bytes), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)),
      _bytes(bytes)
  {
    if (_ptr == MAP_FAILED) {
      _ptr = nullptr;
      throw rmm::bad_alloc(std::strerror(errno));
    }
    if (mprotect(static_cast<char*>(_ptr) + mapped_bytes(bytes) - page_size(),
                 page_size(),
                 PROT_NONE) != 0) {
      int const guard_error = errno;
      unmap(std::exchange(_ptr, nullptr), bytes);
      throw rmm::bad_alloc(std::strerror(guard_error));
    }
    if (node < 0 || node >= max_nodes) { return; }
    std::array<unsigned long, max_nodes / detail::kernel_bitmask::bits_per_word> nodes{};
    auto const id = static_cast<std::size_t>(node);
    nodes[id / detail::kernel_bitmask::bits_per_word] |=
      1UL << (id % detail::kernel_bitmask::bits_per_word);
    // The kernel reads maxnode - 1 bits.
    if (syscall(SYS_mbind,
                _ptr,
                static_cast<unsigned long>(bytes),
                static_cast<unsigned long>(MPOL_BIND),
                nodes.data(),
                static_cast<unsigned long>(max_nodes + 1),
                0UL) != 0) {
      int const bind_error = errno;
      CUCASCADE_LOG_WARN("mbind to NUMA node {} failed: {}", node, std::strerror(bind_error));
    }
  }
  ~node_mapping()
  {
    if (_ptr != nullptr) { unmap(_ptr, _bytes); }
  }
  node_mapping(node_mapping const&)            = delete;
  node_mapping& operator=(node_mapping const&) = delete;

  [[nodiscard]] void* get() const noexcept { return _ptr; }
  [[nodiscard]] void* release() noexcept { return std::exchange(_ptr, nullptr); }

  /// Unmaps a region of @p bytes and its guard page.
  static void unmap(void* ptr, std::size_t bytes) noexcept
  {
    std::ignore = munmap(ptr, mapped_bytes(bytes));
  }

 private:
  // The kernel supports at most 2^10 nodes (CONFIG_NODES_SHIFT).
  static constexpr int max_nodes = 1 << 10;

  static std::size_t page_size() noexcept
  {
    static auto const page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    return page;
  }

  /// The region rounded up to whole pages, plus the guard page.
  static std::size_t mapped_bytes(std::size_t bytes) noexcept
  {
    return (bytes + page_size() - 1) / page_size() * page_size() + page_size();
  }

  void* _ptr;
  std::size_t _bytes;
};

}  // namespace

numa_region_pinned_host_memory_resource::numa_region_pinned_host_memory_resource(int numa_node,
                                                                                 bool make_portable)
  : _numa_node(numa_node), _cuda_host_flags(cuda_host_flags(numa_node, make_portable))
{
}

int numa_region_pinned_host_memory_resource::cuda_host_flags(int numa_node,
                                                             bool make_portable) noexcept
{
  if (!make_portable) {
    return numa_node == -1 ? static_cast<int>(cudaHostAllocDefault)
                           : static_cast<int>(cudaHostRegisterMapped);
  }

  return numa_node == -1 ? static_cast<int>(cudaHostAllocPortable | cudaHostAllocMapped)
                         : static_cast<int>(cudaHostRegisterPortable | cudaHostRegisterMapped);
}

void* numa_region_pinned_host_memory_resource::allocate([[maybe_unused]] ::cuda::stream_ref stream,
                                                        std::size_t bytes,
                                                        [[maybe_unused]] std::size_t alignment)
{
  CUCASCADE_FUNC_RANGE();
  // don't allocate anything if the user requested zero bytes
  if (0 == bytes) { return nullptr; }

  if (_numa_node == -1) {
    void* ptr{nullptr};
    CUCASCADE_CUDA_TRY_ALLOC(
      cudaHostAlloc(&ptr, bytes, static_cast<unsigned int>(_cuda_host_flags)), bytes);
    return ptr;
  } else {
    node_mapping mapping(bytes, _numa_node);
    // cudaHostRegister faults in the pages itself, but under a driver lock that serializes
    // concurrent callers. Faulting them in here (with transparent huge pages where allowed)
    // does the zeroing in the calling thread, so concurrent allocations overlap it and the
    // register only pins resident pages. Once bound, the pages land on _numa_node regardless of
    // where the thread runs; running it there too keeps the zeroing off the inter-socket link.
    std::ignore = madvise(mapping.get(), bytes, MADV_HUGEPAGE);
    int err     = 0;
    {
      detail::scoped_run_on_node const local_cpus(_numa_node);
      err = prefault(mapping.get(), bytes);
    }
    if (err == ENOMEM) { throw rmm::out_of_memory(std::strerror(err)); }
    if (err != 0) { throw rmm::bad_alloc(std::strerror(err)); }
    CUCASCADE_CUDA_TRY_ALLOC(
      cudaHostRegister(mapping.get(), bytes, static_cast<unsigned int>(_cuda_host_flags)), bytes);
    return mapping.release();
  }
}

void numa_region_pinned_host_memory_resource::deallocate(
  [[maybe_unused]] ::cuda::stream_ref stream,
  void* ptr,
  std::size_t bytes,
  [[maybe_unused]] std::size_t alignment) noexcept
{
  CUCASCADE_FUNC_RANGE();
  if (_numa_node == -1) {
    CUCASCADE_ASSERT_CUDA_SUCCESS(cudaFreeHost(ptr));
  } else {
    CUCASCADE_ASSERT_CUDA_SUCCESS(cudaHostUnregister(ptr));
    node_mapping::unmap(ptr, bytes);
  }
}

void* numa_region_pinned_host_memory_resource::allocate_sync(std::size_t bytes,
                                                             [[maybe_unused]] std::size_t alignment)
{
  return allocate(::cuda::stream_ref{cudaStream_t{nullptr}}, bytes, alignment);
}

void numa_region_pinned_host_memory_resource::deallocate_sync(
  void* ptr, std::size_t bytes, [[maybe_unused]] std::size_t alignment) noexcept
{
  deallocate(::cuda::stream_ref{cudaStream_t{nullptr}}, ptr, bytes, alignment);
}

bool numa_region_pinned_host_memory_resource::operator==(
  numa_region_pinned_host_memory_resource const& other) const noexcept
{
  return this == &other && _numa_node == other._numa_node &&
         _cuda_host_flags == other._cuda_host_flags;
}

int gpu_numa_node(int device_id) noexcept
{
  if (device_id < 0) { return -1; }
  // Building the sysfs path and reading the file can allocate, so the whole lookup is guarded: an
  // allocation failure must give the documented -1, not terminate through `noexcept`.
  try {
    char pci_buf[32] = {0};
    if (cudaDeviceGetPCIBusId(pci_buf, sizeof(pci_buf), device_id) != cudaSuccess) { return -1; }
    // CUDA returns IDs like "0000:65:00.0"; sysfs uses lower-case form.
    std::string pci(pci_buf);
    for (auto& c : pci) {
      c = static_cast<char>(std::tolower(c));
    }
    std::ifstream f("/sys/bus/pci/devices/" + pci + "/numa_node");
    if (!f.is_open()) { return -1; }
    std::string content;
    std::getline(f, content);
    if (content.empty()) { return -1; }
    return std::stoi(content);
  } catch (...) {
    return -1;
  }
}

}  // namespace memory
}  // namespace cucascade
