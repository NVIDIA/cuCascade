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

#include <cucascade/cuda/stream.hpp>
#include <cucascade/error.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/notification_channel.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <rmm/aligned.hpp>
#include <rmm/mr/cuda_async_managed_memory_resource.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/cuda_async_view_memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace cucascade {
namespace memory {

using impl_type                    = detail::reservation_aware_resource_adaptor_impl;
using stream_ordered_tracker_state = impl_type::stream_ordered_tracker_state;
using device_reserved_arena        = impl_type::device_reserved_arena;

namespace {

/// One tracker key. `overrides` counts the live overrides of the key: its entry stays in the map
/// while they last, so ending an override finds it without allocating.
struct tracker_slot {
  std::shared_ptr<stream_ordered_tracker_state> state;
  std::size_t overrides{0};
};

[[nodiscard]] bool holds_reservation(tracker_slot const& slot) noexcept
{
  return slot.state && slot.state->memory_reservation;
}

struct stream_ordered_allocation_tracker : public impl_type::allocation_tracker_iface {
  mutable std::mutex mutex;
  std::unordered_map<cudaStream_t, tracker_slot> stream_stats_map;

  stream_ordered_allocation_tracker() = default;

  void reset_tracker_state(::cuda::stream_ref stream) override
  {
    // Destroyed after the lock is released: it may be the last owner of a reservation.
    std::shared_ptr<stream_ordered_tracker_state> dropped;
    std::lock_guard lock(mutex);
    auto it = stream_stats_map.find(stream.get());
    if (it == stream_stats_map.end()) { return; }
    dropped = std::move(it->second.state);
    if (it->second.overrides == 0) { stream_stats_map.erase(it); }
  }

  void assign_reservation_to_tracker(::cuda::stream_ref stream,
                                     std::unique_ptr<device_reserved_arena> arena,
                                     std::unique_ptr<reservation_limit_policy> policy,
                                     std::unique_ptr<oom_handling_policy> oom_policy) override
  {
    auto state = std::make_shared<stream_ordered_tracker_state>(
      std::move(arena), std::move(policy), std::move(oom_policy));
    std::lock_guard lock(mutex);
    auto& slot = stream_stats_map[stream.get()];
    if (holds_reservation(slot)) {
      throw rmm::logic_error("Stream already has reservation state set");
    }
    // Swapped, not assigned: a displaced state (an override's OOM policy) is destroyed by `state`
    // after the lock is released, so its destructor may call back into this tracker.
    std::swap(slot.state, state);
  }

  std::shared_ptr<stream_ordered_tracker_state> get_tracker_state(
    ::cuda::stream_ref stream) const override
  {
    std::lock_guard lock(mutex);
    auto it = stream_stats_map.find(stream.get());
    if (it == stream_stats_map.end()) { return nullptr; }
    return it->second.state;
  }

  void begin_override(::cuda::stream_ref stream,
                      std::shared_ptr<stream_ordered_tracker_state>& state) override
  {
    std::lock_guard lock(mutex);
    auto& slot = stream_stats_map[stream.get()];
    ++slot.overrides;
    std::swap(slot.state, state);
  }

  void end_override(::cuda::stream_ref stream,
                    std::shared_ptr<stream_ordered_tracker_state>& state) noexcept override
  {
    std::lock_guard lock(mutex);
    auto it = stream_stats_map.find(stream.get());
    if (it == stream_stats_map.end()) { return; }
    std::swap(it->second.state, state);
    if (--it->second.overrides == 0 && !it->second.state) { stream_stats_map.erase(it); }
  }
};

struct ptds_allocation_tracker : public impl_type::allocation_tracker_iface {
  // Per-thread, per-instance reservation state. Previously this was a single
  // `static inline thread_local` pointer at class scope — one storage across
  // every adaptor instance on a given thread. That broke multi-adaptor
  // setups (multi-GPU): adaptor A's assign_reservation would set the shared
  // state, and a deallocation routed through adaptor B on the same thread
  // would read A's arena, subtract from arena_A.allocated_bytes, and corrupt
  // A's accounting. On release, do_release_reservation computed released =
  // arena_size − arena.allocated (with arena.allocated gone negative),
  // producing released > arena_size, which underflowed _total_allocated_bytes
  // below zero.
  //
  // Keyed by `this` so each adaptor sees only the reservation state assigned
  // to it. Thread-local storage keeps lookup lock-free within the thread.
  using state_map = std::unordered_map<ptds_allocation_tracker const*, tracker_slot>;
  static state_map& tls_states() noexcept
  {
    thread_local state_map map;
    return map;
  }

  ptds_allocation_tracker() = default;

  void reset_tracker_state([[maybe_unused]] ::cuda::stream_ref stream) override
  {
    auto& map = tls_states();
    auto it   = map.find(this);
    if (it == map.end()) { return; }
    // Destroyed last, once the map is consistent: a policy's destructor may call back in.
    auto const dropped = std::move(it->second.state);
    if (it->second.overrides == 0) { map.erase(it); }
  }

  void assign_reservation_to_tracker([[maybe_unused]] ::cuda::stream_ref stream,
                                     std::unique_ptr<device_reserved_arena> arena,
                                     std::unique_ptr<reservation_limit_policy> policy,
                                     std::unique_ptr<oom_handling_policy> oom_policy) override
  {
    auto state = std::make_shared<stream_ordered_tracker_state>(
      std::move(arena), std::move(policy), std::move(oom_policy));
    auto& map  = tls_states();
    auto& slot = map[this];
    if (holds_reservation(slot)) {
      throw rmm::logic_error("Thread already has reservation state set");
    }
    slot.state = std::move(state);
  }

  std::shared_ptr<stream_ordered_tracker_state> get_tracker_state(
    [[maybe_unused]] ::cuda::stream_ref stream) const override
  {
    auto& map = tls_states();
    auto it   = map.find(this);
    if (it == map.end()) { return nullptr; }
    // Owned, though only this thread can replace the state: an OOM policy may reset the key from
    // inside the allocation that is using it.
    return it->second.state;
  }

  void begin_override([[maybe_unused]] ::cuda::stream_ref stream,
                      std::shared_ptr<stream_ordered_tracker_state>& state) override
  {
    auto& slot = tls_states()[this];
    ++slot.overrides;
    std::swap(slot.state, state);
  }

  void end_override([[maybe_unused]] ::cuda::stream_ref stream,
                    std::shared_ptr<stream_ordered_tracker_state>& state) noexcept override
  {
    auto& map = tls_states();
    auto it   = map.find(this);
    if (it == map.end()) { return; }
    std::swap(it->second.state, state);
    if (--it->second.overrides == 0 && !it->second.state) { map.erase(it); }
  }
};

// Recovers the CUDA memory pool backing an upstream resource, for accurate OOM
// diagnostics. cuda::mr::resource_cast does an exact-type downcast of the wrapped
// concrete resource (returning nullptr on mismatch), so we probe the RMM resources
// that own a pool and expose pool_handle(); any other upstream (e.g. a plain
// cudaMalloc-backed resource) yields a null handle.
[[nodiscard]] cudaMemPool_t extract_pool_handle(rmm::device_async_resource_ref upstream) noexcept
{
  if (auto* mr = ::cuda::mr::resource_cast<rmm::mr::cuda_async_memory_resource>(&upstream)) {
    return mr->pool_handle();
  }
  if (auto* mr = ::cuda::mr::resource_cast<rmm::mr::cuda_async_view_memory_resource>(&upstream)) {
    return mr->pool_handle();
  }
  if (auto* mr =
        ::cuda::mr::resource_cast<rmm::mr::cuda_async_managed_memory_resource>(&upstream)) {
    return mr->pool_handle();
  }
  return nullptr;
}

}  // namespace

stream_ordered_tracker_state::stream_ordered_tracker_state(
  std::unique_ptr<device_reserved_arena> arena,
  std::unique_ptr<reservation_limit_policy> res_policy,
  std::unique_ptr<oom_handling_policy> oom_policy)
  : memory_reservation(std::move(arena)),
    reservation_policy(std::move(res_policy)),
    oom_policy(std::move(oom_policy))
{
}

std::size_t impl_type::stream_ordered_tracker_state::check_reservation_and_handle_overflow(
  impl_type& adaptor, std::size_t allocation_size, ::cuda::stream_ref stream)
{
  int64_t stream_tracking_size       = static_cast<int64_t>(allocation_size);
  std::size_t upstream_tracking_size = allocation_size;

  // Count the allocation while the size cannot change, see _boundary_mutex.
  std::unique_lock boundary_lock(memory_reservation->_boundary_mutex);
  auto reservation_size = static_cast<int64_t>(memory_reservation->size());
  auto [success, post_allocation_inc] =
    memory_reservation->allocated_bytes.try_add(stream_tracking_size, reservation_size);
  if (!success) {
    boundary_lock.unlock();  // the policy may grow the reservation, which takes the lock
    // An override that names no policy uses the resource's default, kept alive while it runs.
    auto const default_policy = reservation_policy ? nullptr : adaptor.default_reservation_policy();
    auto* policy = reservation_policy ? reservation_policy.get() : default_policy.get();
    if (policy != nullptr) {
      std::lock_guard lock(_arbitration_mutex);
      policy->handle_over_reservation(stream,
                                      allocation_size,
                                      static_cast<std::size_t>(post_allocation_inc),
                                      memory_reservation.get());
    }
    // The allocation crosses the end of the reservation. Count it against the current size (the
    // policy may just have grown it).
    boundary_lock.lock();
    reservation_size    = memory_reservation->size();
    post_allocation_inc = memory_reservation->allocated_bytes.add(stream_tracking_size);
  }
  boundary_lock.unlock();
  memory_reservation->peak_allocated_bytes.update_peak(post_allocation_inc);

  int64_t pre_allocation_inc = post_allocation_inc - stream_tracking_size;
  if (post_allocation_inc < reservation_size) {
    upstream_tracking_size = 0UL;
  } else if (pre_allocation_inc < reservation_size) {
    upstream_tracking_size = static_cast<std::size_t>(post_allocation_inc - reservation_size);
  }
  return upstream_tracking_size;
}

impl_type::reservation_aware_resource_adaptor_impl(
  memory_space_id space_id,
  rmm::device_async_resource_ref upstream,
  std::size_t capacity,
  std::unique_ptr<reservation_limit_policy> default_reservation_policy,
  std::unique_ptr<oom_handling_policy> default_oom_policy,
  AllocationTrackingScope tracking_scope,
  cudaMemPool_t pool_handle)
  : _space_id(space_id),
    _upstream(std::move(upstream)),
    _pool_handle(pool_handle != nullptr ? pool_handle : extract_pool_handle(_upstream)),
    _memory_limit(capacity),
    _capacity(capacity),
    _allocation_tracker([&]() -> std::unique_ptr<allocation_tracker_iface> {
      if (tracking_scope == AllocationTrackingScope::PER_STREAM) {
        return std::make_unique<stream_ordered_allocation_tracker>();
      } else {
        return std::make_unique<ptds_allocation_tracker>();
      }
    }()),
    _default_reservation_policy(default_reservation_policy
                                  ? std::move(default_reservation_policy)
                                  : make_default_reservation_limit_policy()),
    _default_oom_policy(default_oom_policy ? std::move(default_oom_policy)
                                           : make_default_oom_policy())
{
}

impl_type::reservation_aware_resource_adaptor_impl(
  memory_space_id space_id,
  rmm::device_async_resource_ref upstream,
  std::size_t memory_limit,
  std::size_t capacity,
  std::unique_ptr<reservation_limit_policy> default_reservation_policy,
  std::unique_ptr<oom_handling_policy> default_oom_policy,
  AllocationTrackingScope tracking_scope,
  cudaMemPool_t pool_handle)
  : _space_id(space_id),
    _upstream(std::move(upstream)),
    _pool_handle(pool_handle != nullptr ? pool_handle : extract_pool_handle(_upstream)),
    _memory_limit(memory_limit),
    _capacity(capacity),
    _allocation_tracker([&]() -> std::unique_ptr<allocation_tracker_iface> {
      if (tracking_scope == AllocationTrackingScope::PER_STREAM) {
        return std::make_unique<stream_ordered_allocation_tracker>();
      } else {
        return std::make_unique<ptds_allocation_tracker>();
      }
    }()),
    _default_reservation_policy(default_reservation_policy
                                  ? std::move(default_reservation_policy)
                                  : make_default_reservation_limit_policy()),
    _default_oom_policy(default_oom_policy ? std::move(default_oom_policy)
                                           : make_default_oom_policy())
{
}

rmm::device_async_resource_ref impl_type::get_upstream_resource() const noexcept
{
  return _upstream;
}

cudaMemPool_t impl_type::pool_handle() const noexcept { return _pool_handle; }

std::size_t impl_type::get_available_memory() const noexcept
{
  auto current_bytes = _total_allocated_bytes.load();
  return _capacity > current_bytes ? _capacity - current_bytes : 0;
}

std::size_t impl_type::get_available_memory(::cuda::stream_ref stream) const noexcept
{
  auto upstream_available_memory = get_available_memory();
  if (auto const state = get_reserved_state(stream); state) {
    upstream_available_memory += state->memory_reservation->get_available_memory();
  }
  return upstream_available_memory;
}

std::size_t impl_type::get_available_memory_print(::cuda::stream_ref stream) const noexcept
{
  auto upstream_available_memory = get_available_memory();
  if (auto const state = get_reserved_state(stream); state) {
    upstream_available_memory += state->memory_reservation->get_available_memory();
  }
  return upstream_available_memory;
}

std::size_t impl_type::get_allocated_bytes(::cuda::stream_ref stream) const
{
  auto const stats = get_reserved_state(stream);
  return stats ? static_cast<std::size_t>(
                   std::max(int64_t{0}, stats->memory_reservation->allocated_bytes.load()))
               : 0;
}

std::size_t impl_type::get_peak_allocated_bytes(::cuda::stream_ref stream) const
{
  auto const stats = get_reserved_state(stream);
  return stats ? static_cast<std::size_t>(
                   std::max(int64_t{0}, stats->memory_reservation->peak_allocated_bytes.peak()))
               : 0;
}

std::size_t impl_type::get_total_allocated_bytes() const { return _total_allocated_bytes.load(); }

std::size_t impl_type::get_total_materialized_bytes() const noexcept
{
  return _total_materialized_bytes.load(std::memory_order_relaxed);
}

std::size_t impl_type::get_total_unclaimed_bytes() const noexcept
{
  auto const reserved  = _total_reserved_bytes.load(std::memory_order_acquire);
  auto const allocated = _total_allocated_bytes.load();
  return allocated > reserved ? allocated - reserved : 0UL;
}

std::size_t impl_type::get_expected_residual_reserved_bytes() const noexcept
{
  return _total_expected_residual_bytes.load(std::memory_order_relaxed);
}

std::size_t impl_type::get_peak_total_allocated_bytes() const
{
  return _peak_total_allocated_bytes.peak();
}

void impl_type::reset_peak_allocated_bytes(::cuda::stream_ref stream)
{
  auto const stats = get_reserved_state(stream);
  if (stats) { stats->memory_reservation->peak_allocated_bytes.reset(0); }
}

std::size_t impl_type::get_total_reserved_bytes() const { return _total_reserved_bytes.load(); }

bool impl_type::is_stream_tracked(::cuda::stream_ref stream) const
{
  return get_reserved_state(stream) != nullptr;
}

std::shared_ptr<stream_ordered_tracker_state> impl_type::get_reserved_state(
  ::cuda::stream_ref stream) const
{
  auto state = _allocation_tracker->get_tracker_state(stream);
  if (state && !state->memory_reservation) { state.reset(); }
  return state;
}

std::shared_ptr<reservation_limit_policy> impl_type::default_reservation_policy() const
{
  std::lock_guard lock(_default_policy_mutex);
  return _default_reservation_policy;
}

bool impl_type::attach_reservation_to_tracker(
  ::cuda::stream_ref stream,
  std::unique_ptr<reservation> reserved_bytes,
  std::unique_ptr<reservation_limit_policy> stream_reservation_policy,
  std::unique_ptr<oom_handling_policy> stream_oom_policy)
{
  if (get_reserved_state(stream)) { return false; }

  if (!stream_reservation_policy) {
    stream_reservation_policy = make_default_reservation_limit_policy();
  }

  if (!stream_oom_policy) { stream_oom_policy = make_default_oom_policy(); }

  _allocation_tracker->assign_reservation_to_tracker(
    stream,
    std::unique_ptr<device_reserved_arena>(
      dynamic_cast<device_reserved_arena*>(reserved_bytes->_arena.release())),
    std::move(stream_reservation_policy),
    std::move(stream_oom_policy));

  return true;
}
void impl_type::reset_stream_reservation(::cuda::stream_ref stream)
{
  _allocation_tracker->reset_tracker_state(stream);
}

impl_type::reservation_override::reservation_override(
  impl_type& impl,
  ::cuda::stream_ref stream,
  std::shared_ptr<stream_ordered_tracker_state> replaced) noexcept
  : _impl(&impl), _stream(stream), _replaced(std::move(replaced))
{
}

impl_type::reservation_override::reservation_override(reservation_override&& other) noexcept
  : _impl(std::exchange(other._impl, nullptr)),
    _stream(other._stream),
    _replaced(std::move(other._replaced))
{
}

impl_type::reservation_override::~reservation_override()
{
  if (_impl != nullptr) { _impl->restore_reservation(_stream, std::move(_replaced)); }
}

impl_type::reservation_override impl_type::override_reservation(
  ::cuda::stream_ref stream,
  std::unique_ptr<reservation> reserved_bytes,
  std::unique_ptr<reservation_limit_policy> stream_reservation_policy,
  std::unique_ptr<oom_handling_policy> stream_oom_policy)
{
  // Policies left null fall back to the resource's defaults when they are needed.
  std::shared_ptr<stream_ordered_tracker_state> state;
  if (reserved_bytes) {
    auto* arena = dynamic_cast<device_reserved_arena*>(reserved_bytes->_arena.get());
    if (arena == nullptr || arena->_impl != this) {
      throw std::invalid_argument(
        "override_reservation: the reservation was not made by this memory resource");
    }
    // Built before the arena changes hands, so a failed allocation leaves the reservation whole.
    state = std::make_shared<stream_ordered_tracker_state>(
      nullptr, std::move(stream_reservation_policy), std::move(stream_oom_policy));
    reserved_bytes->_arena.release();
    state->memory_reservation.reset(arena);
  } else if (stream_oom_policy) {
    // No reservation to charge: the state only carries the OOM policy.
    state = std::make_shared<stream_ordered_tracker_state>(
      nullptr, nullptr, std::move(stream_oom_policy));
  }
  _allocation_tracker->begin_override(stream, state);
  return reservation_override{*this, stream, std::move(state)};
}

void impl_type::restore_reservation(::cuda::stream_ref stream,
                                    std::shared_ptr<stream_ordered_tracker_state> replaced) noexcept
{
  // `replaced` leaves holding the overriding state. Its reservation is released with it, here or
  // when an allocation still using it on another thread finishes.
  _allocation_tracker->end_override(stream, replaced);
}

std::unique_ptr<reserved_arena> impl_type::reserve(std::size_t bytes,
                                                   std::unique_ptr<event_notifier> release_notifer,
                                                   std::optional<std::size_t> expected_residual)
{
  if (do_reserve(bytes, _memory_limit)) {
    auto const clamped_residual = std::min(expected_residual.value_or(bytes), bytes);
    _total_expected_residual_bytes.fetch_add(clamped_residual, std::memory_order_relaxed);
    _number_of_allocations.fetch_add(1);
    try {
      return std::make_unique<device_reserved_arena>(
        *this, bytes, std::move(release_notifer), clamped_residual);
    } catch (...) {
      _total_allocated_bytes.sub(bytes);
      _total_expected_residual_bytes.fetch_sub(clamped_residual, std::memory_order_relaxed);
      _total_reserved_bytes.fetch_sub(bytes, std::memory_order_release);
      _number_of_allocations.fetch_sub(1);
      throw;
    }
  }
  return nullptr;
}

std::unique_ptr<reserved_arena> impl_type::reserve_upto(
  std::size_t bytes,
  std::unique_ptr<event_notifier> release_notifer,
  std::optional<std::size_t> expected_residual)
{
  auto reserved_size          = do_reserve_upto(bytes, _memory_limit);
  auto const clamped_residual = std::min(expected_residual.value_or(reserved_size), reserved_size);
  _total_expected_residual_bytes.fetch_add(clamped_residual, std::memory_order_relaxed);
  _number_of_allocations.fetch_add(1);
  try {
    return std::make_unique<device_reserved_arena>(
      *this, reserved_size, std::move(release_notifer), clamped_residual);
  } catch (...) {
    _total_allocated_bytes.sub(reserved_size);
    _total_expected_residual_bytes.fetch_sub(clamped_residual, std::memory_order_relaxed);
    _total_reserved_bytes.fetch_sub(reserved_size, std::memory_order_release);
    _number_of_allocations.fetch_sub(1);
    throw;
  }
}

bool impl_type::grow_reservation_by(device_reserved_arena& arena, std::size_t bytes)
{
  std::lock_guard lock(arena._boundary_mutex);
  // Bytes allocated past the end of the reservation are already charged to
  // _total_allocated_bytes; growing the reservation over them must not charge them again.
  std::size_t already_charged = 0;
  auto const over             = arena.allocated_bytes.load() - arena.size();
  if (over > 0) { already_charged = std::min(bytes, static_cast<std::size_t>(over)); }
  auto const new_bytes = bytes - already_charged;
  if (new_bytes == 0 || do_reserve(new_bytes, _memory_limit)) {
    _total_reserved_bytes.fetch_add(already_charged);
    arena._size += static_cast<int64_t>(bytes);
    return true;
  }
  return false;
}

void impl_type::shrink_reservation_to_fit(device_reserved_arena& arena)
{
  std::lock_guard lock(arena._boundary_mutex);
  auto current_bytes = std::max(int64_t{0}, arena.allocated_bytes.load());
  if (current_bytes < arena.size()) {
    auto const reclaimed_bytes =
      static_cast<std::size_t>(std::exchange(arena._size, current_bytes) - current_bytes);
    auto const new_size = static_cast<std::size_t>(current_bytes);
    _total_allocated_bytes.sub(reclaimed_bytes);
    if (arena._expected_residual > new_size) {
      auto const residual_diff = arena._expected_residual - new_size;
      arena._expected_residual = new_size;
      _total_expected_residual_bytes.fetch_sub(residual_diff, std::memory_order_relaxed);
    }
    _total_reserved_bytes.fetch_sub(reclaimed_bytes, std::memory_order_release);
  }
}

std::size_t impl_type::get_active_reservation_count() const noexcept
{
  return _number_of_allocations.load();
}

void* impl_type::allocate(::cuda::stream_ref stream,
                          std::size_t bytes,
                          [[maybe_unused]] std::size_t alignment)
{
  // Owned for the whole allocation: another thread may end an override of a per-stream key, and
  // an OOM policy may reset the key.
  auto const state = _allocation_tracker->get_tracker_state(stream);
  if (state && state->memory_reservation) {
    return do_allocate_managed(bytes, state.get(), stream);
  }
  auto& oom_policy = (state && state->oom_policy) ? *state->oom_policy : *_default_oom_policy;
  return do_allocate_managed(bytes, oom_policy, stream);
}

void* impl_type::do_allocate_managed(std::size_t bytes,
                                     oom_handling_policy& oom_policy,
                                     ::cuda::stream_ref stream)
{
  auto tracking_size = rmm::align_up(bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
  try {
    return do_allocate_unmanaged(bytes, tracking_size, stream);
  } catch (...) {
    return oom_policy.handle_oom(bytes,
                                 stream,
                                 std::current_exception(),
                                 std::bind(&impl_type::do_allocate_unmanaged,
                                           this,
                                           std::placeholders::_1,
                                           tracking_size,
                                           std::placeholders::_2));
  }
}

void* impl_type::do_allocate_managed(std::size_t bytes,
                                     stream_ordered_tracker_state* state,
                                     ::cuda::stream_ref stream)
{
  auto padded_bytes  = rmm::align_up(bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
  auto tracking_size = state->check_reservation_and_handle_overflow(*this, padded_bytes, stream);
  auto& oom_policy   = state->oom_policy ? *state->oom_policy : *_default_oom_policy;
  try {
    return do_allocate_unmanaged(bytes, tracking_size, stream);
  } catch (...) {
    try {
      return oom_policy.handle_oom(bytes,
                                   stream,
                                   std::current_exception(),
                                   std::bind(&impl_type::do_allocate_unmanaged,
                                             this,
                                             std::placeholders::_1,
                                             tracking_size,
                                             std::placeholders::_2));
    } catch (...) {
      // Undo the allocation as a deallocation would. Its upstream charge is not held (it was never
      // made, or was given back when the upstream allocation failed), so settle the difference: a
      // concurrent grow may have counted these bytes as already charged.
      auto const reclaimed = untrack_allocation(*state->memory_reservation, padded_bytes);
      if (tracking_size > reclaimed) {
        _total_allocated_bytes.add(tracking_size - reclaimed);
      } else {
        _total_allocated_bytes.sub(reclaimed - tracking_size);
      }
      throw;
    }
  }
}

void* impl_type::do_allocate_unmanaged(std::size_t allocation_bytes,
                                       std::size_t tracking_bytes,
                                       ::cuda::stream_ref stream)
{
  auto [success, post_allocation_size] = _total_allocated_bytes.try_add(tracking_bytes, _capacity);
  if (success) {
    _peak_total_allocated_bytes.update_peak(post_allocation_size);
    try {
      void* ptr = _upstream.allocate(stream, allocation_bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
      _total_materialized_bytes.fetch_add(
        rmm::align_up(allocation_bytes, rmm::CUDA_ALLOCATION_ALIGNMENT), std::memory_order_relaxed);
      return ptr;
    } catch (std::exception& e) {
      _total_allocated_bytes.sub(tracking_bytes);
      throw cucascade_out_of_memory(e.what(),
                                    MemoryError::ALLOCATION_FAILED,
                                    allocation_bytes,
                                    post_allocation_size,
                                    _pool_handle);
    }
  } else {
    throw cucascade_out_of_memory("not enough capacity to allocate memory",
                                  MemoryError::LIMIT_EXCEEDED,
                                  allocation_bytes,
                                  post_allocation_size,
                                  _pool_handle);
  }
}

std::size_t impl_type::untrack_allocation(device_reserved_arena& arena, std::size_t bytes) noexcept
{
  auto const tracking_bytes      = static_cast<int64_t>(bytes);
  int64_t reservation_size       = 0;
  int64_t post_deallocation_size = 0;
  {
    // Count the deallocation while the size cannot change, see _boundary_mutex.
    std::lock_guard lock(arena._boundary_mutex);
    reservation_size       = arena.size();
    post_deallocation_size = arena.allocated_bytes.sub(tracking_bytes);
  }
  int64_t pre_deallocation_size = post_deallocation_size + tracking_bytes;
  if (pre_deallocation_size <= reservation_size) {
    // if it was made using the reserved space
    return 0;
  }
  if (post_deallocation_size < reservation_size) {
    // if it was partially made using the reserved space
    return static_cast<std::size_t>(pre_deallocation_size - reservation_size);
  }
  return bytes;
}

void impl_type::deallocate(::cuda::stream_ref stream,
                           void* ptr,
                           std::size_t bytes,
                           [[maybe_unused]] std::size_t alignment) noexcept
{
  auto tracking_bytes           = rmm::align_up(bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
  auto upstream_reclaimed_bytes = tracking_bytes;
  auto const reservation_state  = get_reserved_state(stream);
  if (reservation_state != nullptr) {
    upstream_reclaimed_bytes =
      untrack_allocation(*reservation_state->memory_reservation, tracking_bytes);
  }
// Suppress false-positive null-dereference warnings from CCCL library code
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
  _upstream.deallocate(stream, ptr, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
#pragma GCC diagnostic pop
  _total_materialized_bytes.fetch_sub(tracking_bytes, std::memory_order_relaxed);
  _total_allocated_bytes.sub(upstream_reclaimed_bytes);
}

bool impl_type::operator==(impl_type const& other) const noexcept
{
// Suppress false-positive null-dereference warnings from CCCL library code
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
  return _upstream == other.get_upstream_resource();
#pragma GCC diagnostic pop
}

bool impl_type::do_reserve(std::size_t size_bytes, std::size_t limit_bytes)
{
  auto [success, post_increase_bytes] = _total_allocated_bytes.try_add(size_bytes, limit_bytes);
  if (success) {
    _peak_total_allocated_bytes.update_peak(post_increase_bytes);
    _total_reserved_bytes.fetch_add(size_bytes);
  }
  return success;
}

std::size_t impl_type::do_reserve_upto(std::size_t size_bytes, std::size_t limit_bytes)
{
  auto post_increase_bytes = _total_allocated_bytes.add_bounded(size_bytes, limit_bytes);
  if (post_increase_bytes > 0) {
    _peak_total_allocated_bytes.update_peak(post_increase_bytes);
    _total_reserved_bytes.fetch_add(size_bytes);
  }
  return size_bytes;
}

void impl_type::do_release_reservation(device_reserved_arena* arena) noexcept
{
  if (!arena) return;

  int64_t allocation_size    = arena->allocated_bytes.load();
  int64_t arena_size         = arena->size();
  std::size_t released_bytes = 0;
  if (arena_size > allocation_size) {
    released_bytes = static_cast<std::size_t>(arena_size - allocation_size);
  }

  _total_allocated_bytes.sub(released_bytes);
  _total_expected_residual_bytes.fetch_sub(arena->expected_residual(), std::memory_order_relaxed);
  _total_reserved_bytes.fetch_sub(static_cast<std::size_t>(std::max(int64_t{0}, arena_size)),
                                  std::memory_order_release);
  _number_of_allocations.fetch_sub(1);
}

void impl_type::set_default_policy(std::unique_ptr<reservation_limit_policy> policy)
{
  std::shared_ptr<reservation_limit_policy> replaced = std::move(policy);
  std::lock_guard lock(_default_policy_mutex);
  _default_reservation_policy.swap(replaced);
}

const reservation_limit_policy& impl_type::get_default_reservation_policy() const
{
  return *_default_reservation_policy;
}

const oom_handling_policy& impl_type::get_default_oom_handling_policy() const
{
  return *_default_oom_policy;
}

reservation_aware_resource_adaptor::reservation_aware_resource_adaptor(
  memory_space_id space_id,
  rmm::device_async_resource_ref upstream,
  std::size_t capacity,
  std::unique_ptr<reservation_limit_policy> stream_reservation_policy,
  std::unique_ptr<oom_handling_policy> default_oom_policy,
  AllocationTrackingScope tracking_scope,
  cudaMemPool_t pool_handle)
  : shared_base(cuda::mr::make_shared_resource<impl_type>(space_id,
                                                          std::move(upstream),
                                                          capacity,
                                                          std::move(stream_reservation_policy),
                                                          std::move(default_oom_policy),
                                                          tracking_scope,
                                                          pool_handle))
{
}

reservation_aware_resource_adaptor::reservation_aware_resource_adaptor(
  memory_space_id space_id,
  rmm::device_async_resource_ref upstream,
  std::size_t memory_limit,
  std::size_t capacity,
  std::unique_ptr<reservation_limit_policy> stream_reservation_policy,
  std::unique_ptr<oom_handling_policy> default_oom_policy,
  AllocationTrackingScope tracking_scope,
  cudaMemPool_t pool_handle)
  : shared_base(cuda::mr::make_shared_resource<impl_type>(space_id,
                                                          std::move(upstream),
                                                          memory_limit,
                                                          capacity,
                                                          std::move(stream_reservation_policy),
                                                          std::move(default_oom_policy),
                                                          tracking_scope,
                                                          pool_handle))
{
}

rmm::device_async_resource_ref reservation_aware_resource_adaptor::get_upstream_resource()
  const noexcept
{
  return get().get_upstream_resource();
}

cudaMemPool_t reservation_aware_resource_adaptor::pool_handle() const noexcept
{
  return get().pool_handle();
}

std::size_t reservation_aware_resource_adaptor::get_available_memory() const noexcept
{
  return get().get_available_memory();
}

std::size_t reservation_aware_resource_adaptor::get_available_memory(
  ::cuda::stream_ref stream) const noexcept
{
  return get().get_available_memory(stream);
}

std::size_t reservation_aware_resource_adaptor::get_available_memory_print(
  ::cuda::stream_ref stream) const noexcept
{
  return get().get_available_memory_print(stream);
}

std::size_t reservation_aware_resource_adaptor::get_allocated_bytes(::cuda::stream_ref stream) const
{
  return get().get_allocated_bytes(stream);
}

std::size_t reservation_aware_resource_adaptor::get_peak_allocated_bytes(
  ::cuda::stream_ref stream) const
{
  return get().get_peak_allocated_bytes(stream);
}

std::size_t reservation_aware_resource_adaptor::get_total_allocated_bytes() const
{
  return get().get_total_allocated_bytes();
}

std::size_t reservation_aware_resource_adaptor::get_total_materialized_bytes() const noexcept
{
  return get().get_total_materialized_bytes();
}

std::size_t reservation_aware_resource_adaptor::get_total_unclaimed_bytes() const noexcept
{
  return get().get_total_unclaimed_bytes();
}

std::size_t reservation_aware_resource_adaptor::get_expected_residual_reserved_bytes()
  const noexcept
{
  return get().get_expected_residual_reserved_bytes();
}

std::size_t reservation_aware_resource_adaptor::get_peak_total_allocated_bytes() const
{
  return get().get_peak_total_allocated_bytes();
}

void reservation_aware_resource_adaptor::reset_peak_allocated_bytes(::cuda::stream_ref stream)
{
  get().reset_peak_allocated_bytes(stream);
}

std::size_t reservation_aware_resource_adaptor::get_total_reserved_bytes() const
{
  return get().get_total_reserved_bytes();
}

bool reservation_aware_resource_adaptor::is_stream_tracked(::cuda::stream_ref stream) const
{
  return get().is_stream_tracked(stream);
}

std::unique_ptr<reserved_arena> reservation_aware_resource_adaptor::reserve(
  std::size_t bytes,
  std::unique_ptr<event_notifier> release_notifer,
  std::optional<std::size_t> expected_residual)
{
  return get().reserve(bytes, std::move(release_notifer), expected_residual);
}

std::unique_ptr<reserved_arena> reservation_aware_resource_adaptor::reserve_upto(
  std::size_t bytes,
  std::unique_ptr<event_notifier> release_notifer,
  std::optional<std::size_t> expected_residual)
{
  return get().reserve_upto(bytes, std::move(release_notifer), expected_residual);
}

std::size_t reservation_aware_resource_adaptor::get_active_reservation_count() const noexcept
{
  return get().get_active_reservation_count();
}

bool reservation_aware_resource_adaptor::attach_reservation_to_tracker(
  ::cuda::stream_ref stream,
  std::unique_ptr<reservation> reserved_bytes,
  std::unique_ptr<reservation_limit_policy> stream_reservation_policy,
  std::unique_ptr<oom_handling_policy> stream_oom_policy)
{
  return get().attach_reservation_to_tracker(stream,
                                             std::move(reserved_bytes),
                                             std::move(stream_reservation_policy),
                                             std::move(stream_oom_policy));
}

void reservation_aware_resource_adaptor::reset_stream_reservation(::cuda::stream_ref stream)
{
  get().reset_stream_reservation(stream);
}

reservation_aware_resource_adaptor::reservation_override
reservation_aware_resource_adaptor::override_reservation(
  ::cuda::stream_ref stream,
  std::unique_ptr<reservation> reserved_bytes,
  std::unique_ptr<reservation_limit_policy> stream_reservation_policy,
  std::unique_ptr<oom_handling_policy> stream_oom_policy)
{
  return get().override_reservation(stream,
                                    std::move(reserved_bytes),
                                    std::move(stream_reservation_policy),
                                    std::move(stream_oom_policy));
}

void reservation_aware_resource_adaptor::set_default_policy(
  std::unique_ptr<reservation_limit_policy> policy)
{
  get().set_default_policy(std::move(policy));
}

const reservation_limit_policy& reservation_aware_resource_adaptor::get_default_reservation_policy()
  const
{
  return get().get_default_reservation_policy();
}

const oom_handling_policy& reservation_aware_resource_adaptor::get_default_oom_handling_policy()
  const
{
  return get().get_default_oom_handling_policy();
}

}  // namespace memory
}  // namespace cucascade
