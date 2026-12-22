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
#include <cucascade/error.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/error.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/notification_channel.hpp>
#include <cucascade/memory/oom_handling_policy.hpp>
#include <cucascade/utils/atomics.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <set>

namespace cucascade {
namespace memory {
namespace detail {

class reservation_aware_resource_adaptor_impl {
 public:
  struct device_reserved_arena : public reserved_arena {
    friend class reservation_aware_resource_adaptor_impl;

   private:
    /// Passkey restricting unarmed @c device_reserved_arena construction to
    /// @c reservation_aware_resource_adaptor_impl.
    struct unarmed_tag {
      explicit unarmed_tag() = default;
    };

   public:
    explicit device_reserved_arena(reservation_aware_resource_adaptor_impl& impl,
                                   std::size_t bytes,
                                   std::unique_ptr<event_notifier> notifier) noexcept
      : reserved_arena(static_cast<int64_t>(bytes), std::move(notifier)), _impl(&impl)
    {
    }

    /**
     * @brief Constructs an unarmed @c device_reserved_arena with zero size and no owning adaptor.
     *
     * Allows @c reservation_aware_resource_adaptor_impl::reserve() and
     * @c reservation_aware_resource_adaptor_impl::reserve_upto() to allocate the arena before
     * charging accounting counters. Destroying an unarmed arena is a no-op until @c arm() binds
     * it to an adaptor and notifier.
     */
    explicit device_reserved_arena(unarmed_tag) noexcept
      : reserved_arena(0, nullptr), _impl(nullptr)
    {
    }

    ~device_reserved_arena() noexcept
    {
      if (_impl != nullptr) { _impl->do_release_reservation(this); }
    }

    bool grow_by(std::size_t additional_bytes) final
    {
      return _impl->grow_reservation_by(*this, additional_bytes);
    }

    void shrink_to_fit() final { _impl->shrink_reservation_to_fit(*this); }

    [[nodiscard]] std::size_t get_available_memory() const noexcept
    {
      auto current = allocated_bytes.value();
      auto sz      = this->size();
      return current < sz ? static_cast<std::size_t>(sz - current) : 0UL;
    }

    utils::atomic_bounded_counter<std::int64_t> allocated_bytes{0LL};
    utils::atomic_peak_tracker<std::int64_t> peak_allocated_bytes{0LL};

   private:
    /**
     * @brief Binds an unarmed @c device_reserved_arena to @p impl after reservation accounting
     * has been committed.
     *
     * Sets the reported reservation size to @p bytes, transfers @p notifier to the base
     * @c reserved_arena, and records @p impl so destruction calls
     * @c reservation_aware_resource_adaptor_impl::do_release_reservation().
     *
     * @param impl The @c reservation_aware_resource_adaptor_impl that admitted the reservation.
     * @param bytes The number of reserved bytes committed in @p impl.
     * @param notifier The @c event_notifier to post when this @c device_reserved_arena is
     *        destroyed, or null.
     */
    void arm(reservation_aware_resource_adaptor_impl& impl,
             std::size_t bytes,
             std::unique_ptr<event_notifier> notifier) noexcept
    {
      set_size(static_cast<int64_t>(bytes));
      set_notifier(std::move(notifier));
      _impl = &impl;
    }

    reservation_aware_resource_adaptor_impl* _impl;
    /// Held while the size changes and while allocated_bytes changes in allocate and deallocate,
    /// so each allocation and deallocation is charged against a size that cannot change under it.
    /// A shrink would otherwise leave bytes counted inside the reservation past its new end,
    /// uncharged.
    std::mutex _boundary_mutex;
  };

  /**
   * @brief Reservation state
   */
  struct stream_ordered_tracker_state {
    /// Stream memory reservation. Null in an override without a reservation, which keeps the key
    /// untracked and only carries an OOM policy.
    std::unique_ptr<device_reserved_arena> memory_reservation;
    /// Reservation policy for this stream. Null in an override: the resource's default applies.
    std::unique_ptr<reservation_limit_policy> reservation_policy;
    /// Out-of-memory handling policy. Null in an override: the resource's default applies.
    std::unique_ptr<oom_handling_policy> oom_policy;

    friend class reservation_aware_resource_adaptor_impl;

    explicit stream_ordered_tracker_state(
      std::unique_ptr<device_reserved_arena> arena,
      std::unique_ptr<reservation_limit_policy> reservation_policy,
      std::unique_ptr<oom_handling_policy> oom_policy);

    std::size_t check_reservation_and_handle_overflow(reservation_aware_resource_adaptor_impl& impl,
                                                      std::size_t allocation_size,
                                                      ::cuda::stream_ref stream);

   private:
    mutable std::mutex _arbitration_mutex;
  };

  /**
   * @brief Container for reservation state management. [Per-stream or per-thread]
   */
  struct allocation_tracker_iface {
    virtual ~allocation_tracker_iface() = default;

    virtual void reset_tracker_state(::cuda::stream_ref stream) = 0;

    virtual void assign_reservation_to_tracker(::cuda::stream_ref stream,
                                               std::unique_ptr<device_reserved_arena> reservation,
                                               std::unique_ptr<reservation_limit_policy> policy,
                                               std::unique_ptr<oom_handling_policy> oom_policy) = 0;

    /// The state of @p stream's key, or null. The result keeps the state alive while it is used:
    /// another thread can replace a per-stream key's state, and an OOM policy can reset any key.
    virtual std::shared_ptr<stream_ordered_tracker_state> get_tracker_state(
      ::cuda::stream_ref stream) const = 0;

    /// Starts an override: swaps the state of @p stream's key with @p state and keeps the key's
    /// entry until the matching end_override. Either state may be null.
    virtual void begin_override(::cuda::stream_ref stream,
                                std::shared_ptr<stream_ordered_tracker_state>& state) = 0;

    /// Ends an override: swaps the state of @p stream's key with @p state. Does not allocate.
    virtual void end_override(::cuda::stream_ref stream,
                              std::shared_ptr<stream_ordered_tracker_state>& state) noexcept = 0;
  };

  /**
   * @brief Replaces the reservation a tracker key is charged to, for the life of this object
   *
   * Returned by `override_reservation`. Destruction puts the replaced reservation back and
   * releases the unused part of the overriding one; memory still allocated under the overriding
   * reservation stays counted in the resource's total and is no longer held by a reservation.
   *
   * Destroy it on the thread that created it, before the adaptor, and in reverse order of
   * creation when overrides of one key nest.
   */
  class reservation_override {
   public:
    reservation_override(reservation_override const&)            = delete;
    reservation_override& operator=(reservation_override const&) = delete;
    reservation_override& operator=(reservation_override&&)      = delete;
    reservation_override(reservation_override&& other) noexcept;
    ~reservation_override();

   private:
    friend class reservation_aware_resource_adaptor_impl;
    reservation_override(reservation_aware_resource_adaptor_impl& impl,
                         ::cuda::stream_ref stream,
                         std::shared_ptr<stream_ordered_tracker_state> replaced) noexcept;

    reservation_aware_resource_adaptor_impl* _impl;
    ::cuda::stream_ref _stream;
    std::shared_ptr<stream_ordered_tracker_state> _replaced;
  };

  enum class AllocationTrackingScope {
    PER_STREAM,  // Track allocations separately for each stream
    PER_THREAD   // Track allocations separately for each host thread
  };

  explicit reservation_aware_resource_adaptor_impl(
    memory_space_id space_id,
    ::cuda::mr::device_resource_ref upstream,
    std::size_t capacity,
    std::unique_ptr<reservation_limit_policy> stream_reservation_policy = nullptr,
    std::unique_ptr<oom_handling_policy> default_oom_policy             = nullptr,
    AllocationTrackingScope tracking_scope = AllocationTrackingScope::PER_STREAM,
    cudaMemPool_t pool_handle              = nullptr);

  explicit reservation_aware_resource_adaptor_impl(
    memory_space_id space_id,
    ::cuda::mr::device_resource_ref upstream,
    std::size_t memory_limit,
    std::size_t capacity,
    std::unique_ptr<reservation_limit_policy> stream_reservation_policy = nullptr,
    std::unique_ptr<oom_handling_policy> default_oom_policy             = nullptr,
    AllocationTrackingScope tracking_scope = AllocationTrackingScope::PER_STREAM,
    cudaMemPool_t pool_handle              = nullptr);

  ~reservation_aware_resource_adaptor_impl() = default;

  // Non-copyable and non-movable — shared_resource handles sharing
  reservation_aware_resource_adaptor_impl(const reservation_aware_resource_adaptor_impl&) = delete;
  reservation_aware_resource_adaptor_impl& operator=(
    const reservation_aware_resource_adaptor_impl&)                                  = delete;
  reservation_aware_resource_adaptor_impl(reservation_aware_resource_adaptor_impl&&) = delete;
  reservation_aware_resource_adaptor_impl& operator=(reservation_aware_resource_adaptor_impl&&) =
    delete;

  ::cuda::mr::device_resource_ref get_upstream_resource() const noexcept;
  [[nodiscard]] cudaMemPool_t pool_handle() const noexcept;
  std::size_t get_available_memory() const noexcept;
  std::size_t get_available_memory(::cuda::stream_ref stream) const noexcept;
  std::size_t get_available_memory_print(::cuda::stream_ref stream) const noexcept;
  std::size_t get_allocated_bytes(::cuda::stream_ref stream) const;
  std::size_t get_peak_allocated_bytes(::cuda::stream_ref stream) const;
  std::size_t get_total_allocated_bytes() const;
  std::size_t get_peak_total_allocated_bytes() const;
  void reset_peak_allocated_bytes(::cuda::stream_ref stream);
  std::size_t get_total_reserved_bytes() const;
  bool is_stream_tracked(::cuda::stream_ref stream) const;

  //===----------------------------------------------------------------------===//
  // Reservation Management
  //===----------------------------------------------------------------------===//

  std::unique_ptr<reserved_arena> reserve(
    std::size_t bytes, std::unique_ptr<event_notifier> release_notifer = nullptr);

  std::unique_ptr<reserved_arena> reserve_upto(
    std::size_t bytes, std::unique_ptr<event_notifier> release_notifer = nullptr);

  std::size_t get_active_reservation_count() const noexcept;

  bool attach_reservation_to_tracker(
    ::cuda::stream_ref stream,
    std::unique_ptr<reservation> reserved_bytes,
    std::unique_ptr<reservation_limit_policy> stream_reservation_policy = nullptr,
    std::unique_ptr<oom_handling_policy> stream_oom_policy              = nullptr);

  void reset_stream_reservation(::cuda::stream_ref stream);

  [[nodiscard]] reservation_override override_reservation(
    ::cuda::stream_ref stream,
    std::unique_ptr<reservation> reserved_bytes,
    std::unique_ptr<reservation_limit_policy> stream_reservation_policy = nullptr,
    std::unique_ptr<oom_handling_policy> stream_oom_policy              = nullptr);

  void set_default_policy(std::unique_ptr<reservation_limit_policy> policy);
  const reservation_limit_policy& get_default_reservation_policy() const;
  const oom_handling_policy& get_default_oom_handling_policy() const;

  //===----------------------------------------------------------------------===//
  // CCCL resource concept methods
  //===----------------------------------------------------------------------===//

  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment);

  void deallocate(::cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment) noexcept;

  void* allocate_sync(std::size_t bytes, std::size_t alignment = alignof(std::max_align_t))
  {
    auto def_stream = ::cuda::stream_ref{cudaStream_t{nullptr}};
    auto* ptr       = allocate(def_stream, bytes, alignment);
    def_stream.sync();
    return ptr;
  }

  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = alignof(std::max_align_t)) noexcept
  {
    auto def_stream = ::cuda::stream_ref{cudaStream_t{nullptr}};
    deallocate(def_stream, ptr, bytes, alignment);
    def_stream.sync();
  }

  bool operator==(reservation_aware_resource_adaptor_impl const& other) const noexcept;

  friend void get_property(reservation_aware_resource_adaptor_impl const&,
                           ::cuda::mr::device_accessible) noexcept
  {
  }

 private:
  bool grow_reservation_by(device_reserved_arena& arena, std::size_t bytes);
  void shrink_reservation_to_fit(device_reserved_arena& arena);
  std::size_t untrack_allocation(device_reserved_arena& arena, std::size_t bytes) noexcept;
  void* do_allocate_managed(std::size_t bytes,
                            oom_handling_policy& oom_policy,
                            ::cuda::stream_ref stream);
  void* do_allocate_managed(std::size_t bytes,
                            stream_ordered_tracker_state* state,
                            ::cuda::stream_ref stream);
  /// The state of @p stream's key if it holds a reservation, else null.
  std::shared_ptr<stream_ordered_tracker_state> get_reserved_state(::cuda::stream_ref stream) const;
  std::shared_ptr<reservation_limit_policy> default_reservation_policy() const;
  void* do_allocate_unmanaged(std::size_t bytes,
                              std::size_t tracking_bytes,
                              ::cuda::stream_ref stream);
  bool do_reserve(std::size_t size_bytes, std::size_t limit_bytes);
  std::size_t do_reserve_upto(std::size_t size_bytes, std::size_t limit_bytes);
  void do_release_reservation(device_reserved_arena* reservation) noexcept;
  void restore_reservation(::cuda::stream_ref stream,
                           std::shared_ptr<stream_ordered_tracker_state> replaced) noexcept;

  memory_space_id _space_id;
  ::cuda::mr::device_resource_ref _upstream;
  cudaMemPool_t _pool_handle{nullptr};
  const std::size_t _memory_limit;
  const std::size_t _capacity;
  std::unique_ptr<allocation_tracker_iface> _allocation_tracker;
  std::atomic<size_t> _total_reserved_bytes{0UL};
  std::atomic<size_t> _number_of_allocations{0UL};
  utils::atomic_bounded_counter<std::size_t> _total_allocated_bytes{0UL};
  utils::atomic_peak_tracker<std::size_t> _peak_total_allocated_bytes{0UL};
  /// Guards _default_reservation_policy, which set_default_policy can replace while it is in use.
  mutable std::mutex _default_policy_mutex;
  std::shared_ptr<reservation_limit_policy> _default_reservation_policy;
  std::unique_ptr<oom_handling_policy> _default_oom_policy;
};

}  // namespace detail
}  // namespace memory
}  // namespace cucascade
