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
#include <cucascade/memory/pinned_host_mempool_resource.hpp>
#include <cucascade/memory/pinned_host_tcache_resource.hpp>
#include <cucascade/memory/thread_numa.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace cucascade {
namespace memory {

/// How @ref numa_pinned_host_tcache_resource finds the calling thread's node.
enum class numa_thread_policy : std::uint8_t {
  /**
   * The node is resolved once per thread and cached; afterwards dispatch is one
   * thread-local access. For threads pinned to one node's CPUs. After changing a
   * thread's affinity call
   * @ref numa_pinned_host_tcache_resource::refresh_thread_node on it. It is
   * resolved again only if the thread's routing entry for this wrapper was
   * evicted (more than two wrappers used by one thread, see the class doc).
   */
  pinned_threads,
  /**
   * The node is resolved on every call from the CPU the thread runs on, read
   * from its rseq area (no system call), mapped through the sysfs cpu->node
   * table read at construction (sized for every possible CPU). Where rseq is
   * unavailable, and for CPUs without a node at construction (offline, or
   * hot-plugged later), @ref cached_thread_numa_node with
   * @ref numa_pinned_host_tcache_config::numa_refresh_interval is used.
   */
  migrating_threads,
};

/// Construction parameters of @ref numa_pinned_host_tcache_resource.
struct numa_pinned_host_tcache_config {
  /// Nodes to serve, one thread-caching instance each. Empty (default): the
  /// upstream's configured nodes. A node the upstream has no pool for is served
  /// from the upstream's fallback pool (in production, list upstream nodes).
  std::vector<int> numa_nodes;

  /// Instance for threads whose node is unknown (-1) or not listed. -1
  /// (default): the upstream's fallback node if listed, else the first node.
  int fallback_numa_node{-1};

  numa_thread_policy policy{numa_thread_policy::pinned_threads};

  /// `migrating_threads`: read the CPU from rseq (default). false forces the
  /// @ref cached_thread_numa_node path (for comparison and testing).
  bool use_rseq{true};

  /// See @ref cached_thread_numa_node (the `migrating_threads` fallback).
  std::uint32_t numa_refresh_interval{default_thread_numa_refresh_interval};

  /// Configuration of every per-node instance.
  pinned_host_tcache_config tcache{};

  /// TEST ONLY: replaces node detection. `pinned_threads` calls it once per
  /// thread (and on refresh), `migrating_threads` on every call. Must return a
  /// node id or -1, and be safe to call from any thread.
  using node_resolver_fn = int (*)() noexcept;
  node_resolver_fn node_resolver{nullptr};

  /// TEST ONLY: replaces the sysfs cpu->node table that `migrating_threads`
  /// builds at construction (called once per possible CPU; -1 = unknown).
  using cpu_node_fn = int (*)(int cpu) noexcept;
  cpu_node_fn cpu_node_override{nullptr};
};

/// Occupancy of a @ref numa_pinned_host_tcache_resource.
struct numa_pinned_host_tcache_stats {
  /// Sum over the nodes; when quiescent, live counts are exact even though
  /// blocks are freed on whichever node the freeing thread runs (see
  /// @ref pinned_host_tcache_stats::operator+=).
  pinned_host_tcache_stats total;

  /// Calls that missed the wrapper's thread-local routing: a routing entry
  /// installed for a thread, or a thread cache not (yet) usable. Constant in
  /// steady state.
  std::uint64_t routing_slow_paths{0};

  struct node {
    int numa_node;
    /// This node's instance alone: its live counts include its blocks sitting
    /// in other nodes' caches, and exclude blocks of other nodes in its own.
    pinned_host_tcache_stats stats;
  };
  std::vector<node> nodes;
};

/**
 * @brief Thread-caching pinned host memory per NUMA node, dispatched by the
 * calling thread's node.
 *
 * Owns one @ref pinned_host_tcache_resource per configured node, all with the
 * same configuration over one @ref pinned_host_mempool_resource. Every call,
 * frees included, goes to the instance of the node the calling thread runs on
 * (@ref numa_thread_policy). Because frees follow the freeing thread, a block
 * allocated on node A and freed by a thread on node B lands in B's thread
 * caches and may be handed out again from there until it is flushed back to
 * A's spans; this is bounded by the bin capacities
 * (@ref pinned_host_tcache_config::bin_bytes, `stream_cache_bytes`).
 *
 * Stream contract and invariants: those of @ref pinned_host_tcache_resource,
 * including the caller obligation of @ref tcache_stream_policy::same_stream_reuse.
 *
 * Dispatch costs one thread-local access: a thread-local block holds this
 * wrapper's id, the thread's node (`pinned_threads`) and the thread's heap of
 * each node's instance, on which the instance's inlined fast paths run after
 * an owner-thread check. Wrapper ids are never reused, so a thread's entry of
 * a destroyed wrapper is simply ignored; nothing thread-local needs cleanup.
 * The block holds two wrappers per thread: two wrappers used alternately are
 * both found in place (one extra compare for the second). A third evicts one
 * of them; wrappers used round-robin by one thread beyond two take the routing
 * slow path on every call (node re-resolved, thread cache looked up).
 *
 * Destruction tears the instances down in two phases
 * (@ref pinned_host_tcache_resource::quiesce on all, then destroy); no thread
 * may use the wrapper concurrently, threads that used it may still run.
 *
 * Satisfies @c cuda::mr::device_accessible and @c cuda::mr::host_accessible.
 */
class numa_pinned_host_tcache_resource {
 public:
  using config_type = numa_pinned_host_tcache_config;

  /// Nodes beyond this many instances are served without the thread-local
  /// cache shortcut: correct, at the cost of one more thread-local lookup per
  /// call (the instance's own) on those nodes.
  static constexpr std::size_t cached_nodes = 16;

  /// Largest node id accepted (the dense node table is indexed by id).
  static constexpr int max_node_id = 4095;

  /**
   * @brief One instance per node over @p upstream (which must outlive this).
   *
   * @throws std::invalid_argument on an invalid configuration (a node id below
   *         -1 or above @ref max_node_id, more than 254 nodes, a fallback node
   *         that is not listed, an invalid tcache configuration).
   */
  explicit numa_pinned_host_tcache_resource(pinned_host_mempool_resource& upstream,
                                            numa_pinned_host_tcache_config config = {});

  numa_pinned_host_tcache_resource(numa_pinned_host_tcache_resource const&)            = delete;
  numa_pinned_host_tcache_resource& operator=(numa_pinned_host_tcache_resource const&) = delete;
  numa_pinned_host_tcache_resource(numa_pinned_host_tcache_resource&&)                 = delete;
  numa_pinned_host_tcache_resource& operator=(numa_pinned_host_tcache_resource&&)      = delete;

  ~numa_pinned_host_tcache_resource();

  /// See @ref pinned_host_tcache_resource::allocate.
  void* allocate(::cuda::stream_ref stream,
                 std::size_t bytes,
                 std::size_t alignment = alignof(std::max_align_t));
  /// Freed through the calling thread's node (any instance frees any block).
  void deallocate(::cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = alignof(std::max_align_t)) noexcept;
  void* allocate_sync(std::size_t bytes, std::size_t alignment = alignof(std::max_align_t));
  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = alignof(std::max_align_t)) noexcept;

  /**
   * @brief Re-resolve the calling thread's node now (after an affinity change).
   *
   * Calls @ref refresh_thread_numa_node (or the test resolver) and replaces
   * this wrapper's cached node for the thread (`pinned_threads`).
   * @return the node whose instance now serves the calling thread.
   */
  int refresh_thread_node() noexcept;

  /// The node the calling thread's next call is dispatched to (the fallback
  /// node's id if its node is not served).
  [[nodiscard]] int current_node() noexcept;

  /// The instance serving @p numa_node (the fallback instance if none).
  [[nodiscard]] pinned_host_tcache_resource& resource_for_node(int numa_node) noexcept;

  /// Nodes served, in instance order.
  [[nodiscard]] std::vector<int> const& numa_nodes() const noexcept { return _nodes; }

  /// Sum over the instances and the per-node breakdown. Not for hot paths.
  [[nodiscard]] numa_pinned_host_tcache_stats stats() const;

  /// @ref pinned_host_tcache_resource::trim on every instance (it leaves the
  /// calling thread attached only to the heaps it already had).
  void trim();

  [[nodiscard]] numa_pinned_host_tcache_config const& config() const noexcept { return _config; }

  [[nodiscard]] bool operator==(numa_pinned_host_tcache_resource const& other) const noexcept
  {
    return this == &other;
  }

  friend void get_property(numa_pinned_host_tcache_resource const&,
                           ::cuda::mr::device_accessible) noexcept
  {
  }
  friend void get_property(numa_pinned_host_tcache_resource const&,
                           ::cuda::mr::host_accessible) noexcept
  {
  }

 private:
  struct route;
  [[nodiscard]] route route_call() noexcept;
  [[nodiscard]] void* install_route() noexcept;
  void store_cache(std::uint32_t slot) noexcept;
  [[nodiscard]] std::uint32_t slot_of_node(int node) const noexcept;
  [[nodiscard]] std::uint32_t resolve_slot_now() noexcept;

  std::uint64_t _id;
  numa_pinned_host_tcache_config _config;
  std::vector<int> _nodes;  ///< Node of each instance slot
  std::vector<std::unique_ptr<pinned_host_tcache_resource>> _instances;
  std::vector<pinned_host_tcache_resource*> _by_slot;  ///< _instances, raw
  std::vector<std::uint32_t> _slot_by_node;            ///< Dense, indexed by node id
  std::uint32_t _fallback_slot{0};
  std::uint32_t _neg_slot{0};  ///< Node -1: its own instance if listed, else the fallback
  std::vector<std::uint8_t> _slot_by_cpu;  ///< migrating_threads: cpu -> slot
  bool _migrating{false};
  mutable std::atomic<std::uint64_t> _routing_slow{0};
  bool _rseq{false};
  std::ptrdiff_t _rseq_offset{0};
  numa_pinned_host_tcache_config::node_resolver_fn _resolver{nullptr};
};

static_assert(::cuda::mr::resource_with<numa_pinned_host_tcache_resource,
                                        ::cuda::mr::device_accessible,
                                        ::cuda::mr::host_accessible>);

}  // namespace memory
}  // namespace cucascade
