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

#pragma once

#include <cucascade/cuda/stream.hpp>
#include <cucascade/memory/detail/reservation_aware_resource_adaptor_impl.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <memory>
#include <optional>

namespace cucascade {
namespace memory {

/**
 * @brief A memory resource adaptor that tracks allocations on a per-stream basis.
 *
 * This adaptor wraps another device memory resource and provides detailed tracking
 * of allocations per CUDA stream. It maintains both current allocated bytes and
 * the maximum allocated bytes observed for each stream.
 *
 * Features:
 * - Per-stream allocation tracking
 * - Maximum allocated bytes tracking per stream
 * - Thread-safe operations using atomic operations and mutexes
 * - Reset capability for maximum allocated bytes
 * - Race condition handling for deallocations after reset
 *
 * Based on RMM's tracking_resource_adaptor but extended for per-stream tracking.
 *
 * This class inherits from ::cuda::mr::shared_resource, making it copyable and
 * movable via reference counting. Copies share the same underlying state.
 */
class reservation_aware_resource_adaptor
  : public ::cuda::mr::shared_resource<detail::reservation_aware_resource_adaptor_impl> {
  using shared_base = ::cuda::mr::shared_resource<detail::reservation_aware_resource_adaptor_impl>;
  using impl_type   = detail::reservation_aware_resource_adaptor_impl;

 public:
  // Re-export nested types from impl for backward compatibility
  using device_reserved_arena        = impl_type::device_reserved_arena;
  using stream_ordered_tracker_state = impl_type::stream_ordered_tracker_state;
  using allocation_tracker_iface     = impl_type::allocation_tracker_iface;
  using AllocationTrackingScope      = impl_type::AllocationTrackingScope;
  using reservation_override         = impl_type::reservation_override;

  friend void get_property(reservation_aware_resource_adaptor const&,
                           ::cuda::mr::device_accessible) noexcept
  {
  }

  /**
   * @brief Constructs a per-stream tracking resource adaptor.
   *
   * @param space_id The unique identifier for this memory space
   * @param upstream The upstream memory resource to wrap
   * @param capacity The total capacity for allocations
   * @param stream_reservation_policy The default reservation policy for streams
   * @param default_oom_policy The default OOM handling policy
   * @param tracking_scope [default: PER_STREAM] The scope of allocation tracking (per-stream,
   * per-thread)
   * @param pool_handle Optional borrowed handle identifying the actual upstream allocation pool
   */
  explicit reservation_aware_resource_adaptor(
    memory_space_id space_id,
    rmm::device_async_resource_ref upstream,
    std::size_t capacity,
    std::unique_ptr<reservation_limit_policy> stream_reservation_policy = nullptr,
    std::unique_ptr<oom_handling_policy> default_oom_policy             = nullptr,
    AllocationTrackingScope tracking_scope = AllocationTrackingScope::PER_STREAM,
    cudaMemPool_t pool_handle              = nullptr);

  /**
   * @brief Constructs a per-stream tracking resource adaptor.
   *
   * @param space_id The unique identifier for this memory space
   * @param upstream The upstream memory resource to wrap
   * @param memory_limit The memory limit for reservations
   * @param capacity The total capacity for allocations
   * @param stream_reservation_policy The default reservation policy for streams
   * @param default_oom_policy The default OOM handling policy
   * @param tracking_scope [default: PER_STREAM] The scope of allocation tracking (per-stream,
   * per-thread)
   * @param pool_handle Optional borrowed handle identifying the actual upstream allocation pool
   */
  explicit reservation_aware_resource_adaptor(
    memory_space_id space_id,
    rmm::device_async_resource_ref upstream,
    std::size_t memory_limit,
    std::size_t capacity,
    std::unique_ptr<reservation_limit_policy> stream_reservation_policy = nullptr,
    std::unique_ptr<oom_handling_policy> default_oom_policy             = nullptr,
    AllocationTrackingScope tracking_scope = AllocationTrackingScope::PER_STREAM,
    cudaMemPool_t pool_handle              = nullptr);

  /**
   * @brief Gets the upstream memory resource.
   * @return Reference to the upstream resource
   */
  rmm::device_async_resource_ref get_upstream_resource() const noexcept;

  /**
   * @brief Returns the CUDA memory pool associated with the upstream resource
   *
   * The returned nullable handle is borrowed. The adaptor neither owns nor reconfigures the pool,
   * and the handle must not be used after its owner is destroyed. If a handle was supplied
   * explicitly at construction, callers using it as access evidence are responsible for ensuring
   * that it names the pool that actually backs upstream allocations.
   *
   * @return The associated CUDA memory pool, or nullptr when it is unknown
   */
  [[nodiscard]] cudaMemPool_t pool_handle() const noexcept;

  /**
   * @brief Returns the available memory left in the resource
   */
  std::size_t get_available_memory() const noexcept;

  /**
   * @brief Returns the available memory left in the resource
   */
  std::size_t get_available_memory(::cuda::stream_ref stream) const noexcept;

  std::size_t get_available_memory_print(::cuda::stream_ref stream) const noexcept;

  /**
   * @brief Gets the currently allocated bytes for a specific stream.
   * @param stream The CUDA stream to query
   * @return The allocated bytes for the stream
   */
  std::size_t get_allocated_bytes(::cuda::stream_ref stream) const;

  /**
   * @brief Gets the peak allocated bytes observed for a specific stream.
   * @param stream The CUDA stream to query
   * @return The peak allocated bytes for the stream
   */
  std::size_t get_peak_allocated_bytes(::cuda::stream_ref stream) const;

  /**
   * @brief Gets the total currently allocated bytes across all streams (materialized or reserved).
   * @return The total allocated bytes
   */
  std::size_t get_total_allocated_bytes() const;

  /**
   * @brief Gets the total bytes currently materialized in the upstream allocator, with or without
   * active reservations.
   * @return The total materialized bytes
   */
  [[nodiscard]] std::size_t get_total_materialized_bytes() const noexcept;

  /**
   * @brief Gets the allocated/materialized bytes not currently covered by any active reservation.
   * @return The total unclaimed bytes
   */
  [[nodiscard]] std::size_t get_total_unclaimed_bytes() const noexcept;

  /**
   * @brief Gets the sum of expected residual bytes across active reservations — memory expected
   * to remain alive after those reservations are released.
   * @return The expected residual reserved bytes
   */
  [[nodiscard]] std::size_t get_expected_residual_reserved_bytes() const noexcept;

  /**
   * @brief Gets the peak total allocated bytes across all streams.
   * @return The peak total allocated bytes
   */
  std::size_t get_peak_total_allocated_bytes() const;

  /**
   * @brief Resets the peak allocated bytes for a specific stream to 0.
   * @param stream The CUDA stream to reset
   */
  void reset_peak_allocated_bytes(::cuda::stream_ref stream);

  /**
   * @brief Gets the total reserved bytes across all streams.
   * @return The total reserved bytes
   */
  std::size_t get_total_reserved_bytes() const;

  /**
   * @brief Checks if a stream is currently being tracked.
   * @param stream The CUDA stream to check
   * @return true if the stream is tracked, false otherwise
   */
  bool is_stream_tracked(::cuda::stream_ref stream) const;

  //===----------------------------------------------------------------------===//
  // Reservation Management
  //===----------------------------------------------------------------------===//

  /**
   * @brief makes reservations
   * @param bytes the size of reservation
   * @param release_notifer used to hook callbacks for when the reservation is released
   * @param expected_residual optional expected bytes remaining live after the reservation is
   *        released (defaults to @p bytes, clamped to the reserved size)
   */
  std::unique_ptr<reserved_arena> reserve(
    std::size_t bytes,
    std::unique_ptr<event_notifier> release_notifer = nullptr,
    std::optional<std::size_t> expected_residual    = std::nullopt);

  /**
   * @brief makes reservations
   * @param bytes the size of reservation
   * @param release_notifer used to hook callbacks for when the reservation is released
   * @param expected_residual optional expected bytes remaining live after the reservation is
   *        released (defaults to the granted reservation size, clamped to it)
   */
  std::unique_ptr<reserved_arena> reserve_upto(
    std::size_t bytes,
    std::unique_ptr<event_notifier> release_notifer = nullptr,
    std::optional<std::size_t> expected_residual    = std::nullopt);

  /**
   * @brief Return number of activate reservation count
   */
  std::size_t get_active_reservation_count() const noexcept;

  /**
   * @brief Sets the memory reservation for a specific stream by requesting from the memory manager.
   * @param stream The CUDA stream to set reservation for
   * @param reserved_bytes The reservation object (0 = remove reservation)
   * @param stream_reservation_policy The reservation policy for the stream
   * @param stream_oom_policy The OOM policy for the stream
   * @return true if reservation was successfully set, false otherwise
   */
  bool attach_reservation_to_tracker(
    ::cuda::stream_ref stream,
    std::unique_ptr<reservation> reserved_bytes,
    std::unique_ptr<reservation_limit_policy> stream_reservation_policy = nullptr,
    std::unique_ptr<oom_handling_policy> stream_oom_policy              = nullptr);

  /**
   * @brief Rests the reservation object for a specific stream.
   * @param stream The CUDA stream to query
   */
  void reset_stream_reservation(::cuda::stream_ref stream);

  /**
   * @brief Charges a tracker key to another reservation, or to none, until the result is
   * destroyed
   *
   * The key is the calling thread under per-thread tracking and @p stream under per-stream
   * tracking. While the returned object lives, allocations and deallocations of the key are
   * charged to @p reserved_bytes in place of the reservation the key had, if any. With a null
   * @p reserved_bytes they are charged to the resource's total alone, as for an untracked key.
   *
   * Use it for memory that outlives the work that allocates it. Allocate under an override that
   * holds a reservation of its own, so the surrounding reservation and its peak do not include
   * the memory. Free under an override with no reservation, so the bytes leave the total at once
   * and are not credited to a reservation that never held them.
   *
   * Unlike `attach_reservation_to_tracker`, this succeeds on a key that already has a
   * reservation: that reservation is set aside, untouched, and put back when the result is
   * destroyed. Destroying the result also releases the unused part of @p reserved_bytes. Memory
   * still allocated under it stays counted in the total, held by no reservation.
   *
   * Attaching and resetting act on the override while it lives. A `reset_stream_reservation` of
   * the key drops the overriding reservation only: the one set aside is still put back. An
   * `attach_reservation_to_tracker` succeeds only under an override with no reservation. The
   * attached reservation and its policies then take the place of the override's OOM policy, and
   * are released when the result is destroyed; the reservation set aside is put back.
   *
   * Under per-stream tracking another thread may be allocating on @p stream when the result is
   * destroyed; that allocation finishes against the overriding reservation and its policies,
   * which live until it returns.
   *
   * @param stream The CUDA stream whose key is overridden
   * @param reserved_bytes The reservation to charge, made by this resource, or null for none
   * @param stream_reservation_policy The policy when @p reserved_bytes is exceeded, or null for
   *        this resource's default policy (see `set_default_policy`), which must then be safe to
   *        call from several threads at once. Unused when @p reserved_bytes is null
   * @param stream_oom_policy The OOM policy while overridden, also when @p reserved_bytes is
   *        null, or null for this resource's default OOM policy
   * @return The override. Destroy it on the creating thread, before this resource, and in
   *         reverse order of creation when overrides of one key nest
   * @throws std::invalid_argument if @p reserved_bytes was not made by this resource
   */
  [[nodiscard]] reservation_override override_reservation(
    ::cuda::stream_ref stream,
    std::unique_ptr<reservation> reserved_bytes,
    std::unique_ptr<reservation_limit_policy> stream_reservation_policy = nullptr,
    std::unique_ptr<oom_handling_policy> stream_oom_policy              = nullptr);

  /**
   * @brief Sets the default reservation policy for new streams.
   * @param policy The default policy to use (takes ownership)
   */
  void set_default_policy(std::unique_ptr<reservation_limit_policy> policy);

  /**
   * @brief Gets the default reservation policy.
   * @return Reference to the default policy
   */
  const reservation_limit_policy& get_default_reservation_policy() const;

  /**
   * @brief Gets the default reservation policy.
   * @return Reference to the default policy
   */
  const oom_handling_policy& get_default_oom_handling_policy() const;

  //===----------------------------------------------------------------------===//
  // Convenience allocate/deallocate with default alignment
  //===----------------------------------------------------------------------===//

  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment)
  {
    return get().allocate(stream, bytes, alignment);
  }

  void deallocate(::cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment) noexcept
  {
    get().deallocate(stream, ptr, bytes, alignment);
  }
};

}  // namespace memory
}  // namespace cucascade
