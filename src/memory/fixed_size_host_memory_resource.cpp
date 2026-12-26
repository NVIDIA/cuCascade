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

#include <cucascade/error.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/notification_channel.hpp>

#include <rmm/aligned.hpp>
#include <rmm/error.hpp>

#include <cuda/memory_resource>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace cucascade {
namespace memory {

// cccl_async_resource_ref copy-construction goes through __basic_any virtual dispatch,
// which GCC incorrectly flags as a potential null dereference (false positive).
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
fixed_size_host_memory_resource::fixed_size_host_memory_resource(
  int device_id,
  ::cuda::mr::device_resource_ref upstream_mr,
  std::size_t memory_limit,
  std::size_t memory_capacity,
  std::size_t block_size,
  std::size_t pool_size,
  std::size_t initial_pools,
  std::size_t initial_pool_threads)
  : _space_id(Tier::HOST, device_id),
    _memory_limit(memory_limit),
    _memory_capacity(memory_capacity),
    _block_size(rmm::align_up(block_size, alignof(std::max_align_t))),
    _pool_size(pool_size),
    _upstream_mr(upstream_mr)
{
  expand_pools_parallel(initial_pools, initial_pool_threads);
}
#pragma GCC diagnostic pop

fixed_size_host_memory_resource::~fixed_size_host_memory_resource()
{
  std::lock_guard<std::mutex> lock(_mutex);
// See constructor for explanation of this suppression.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
  for (auto& block : _allocated_blocks) {
    const std::size_t dealloc_size = _block_size * _pool_size;
    _upstream_mr.deallocate(::cuda::stream_ref{cudaStream_t{cudaStreamDefault}},
                            block,
                            dealloc_size,
                            alignof(std::max_align_t));
  }
#pragma GCC diagnostic pop
  _allocated_blocks.clear();
  _free_blocks.clear();
}

std::size_t fixed_size_host_memory_resource::get_available_memory() const noexcept
{
  auto current_bytes = _allocated_bytes.load();
  return _memory_capacity > current_bytes ? _memory_capacity - current_bytes : 0;
}

std::size_t fixed_size_host_memory_resource::get_total_reserved_bytes() const noexcept
{
  std::lock_guard<std::mutex> lock(_mutex);
  std::size_t total = 0;
  for (const auto& [uuid, tracker] : _active_reservations) {
    total += static_cast<std::size_t>(std::max(int64_t{0}, tracker.arena->size()));
  }
  return total;
}

std::size_t fixed_size_host_memory_resource::get_block_size() const noexcept { return _block_size; }

std::size_t fixed_size_host_memory_resource::get_free_blocks() const noexcept
{
  std::lock_guard<std::mutex> lock(_mutex);
  return _free_blocks.size();
}

std::size_t fixed_size_host_memory_resource::get_total_blocks() const noexcept
{
  std::lock_guard<std::mutex> lock(_mutex);
  return _allocated_blocks.size() * _pool_size;
}

::cuda::mr::device_resource_ref fixed_size_host_memory_resource::get_upstream_resource() noexcept
{
  return _upstream_mr;
}

fixed_size_host_memory_resource::fixed_multiple_blocks_allocation
fixed_size_host_memory_resource::allocate_multiple_blocks(std::size_t total_bytes, reservation* res)
{
  CUCASCADE_FUNC_RANGE();

  chunked_reserved_area* h_reservation_slot = nullptr;
  if (res) {
    h_reservation_slot = dynamic_cast<chunked_reserved_area*>(res->_arena.get());
    if (h_reservation_slot == nullptr) {
      throw std::runtime_error("cannot make allocation with other reservation type");
    }
  }
  auto const reservation_uuid =
    h_reservation_slot ? h_reservation_slot->uuid() : no_reservation_uuid;

  auto buffers = allocate_multiple_blocks_internal(total_bytes, reservation_uuid);
  try {
    return multiple_blocks_allocation::create(std::move(buffers), *this, res);
  } catch (...) {
    // create() takes the blocks only once it cannot fail, so they are still ours here (the
    // wrapper's allocation threw): give them back with their byte and reservation accounting.
    return_allocated_chunks(buffers, reservation_uuid);
    throw;
  }
}

std::vector<std::byte*> fixed_size_host_memory_resource::allocate_multiple_blocks_internal(
  std::size_t total_bytes, std::size_t reservation_uuid)
{
  CUCASCADE_FUNC_RANGE();

  if (total_bytes == 0) { return {}; }

  total_bytes                        = rmm::align_up(total_bytes, _block_size);
  size_t num_blocks                  = total_bytes / _block_size;
  std::size_t upstream_tracked_bytes = total_bytes;
  allocation_tracker* tracker        = nullptr;
  std::lock_guard<std::mutex> lock(_mutex);
  if (reservation_uuid != no_reservation_uuid) {
    auto iter = _active_reservations.find(reservation_uuid);
    if (iter == _active_reservations.end()) {
      throw std::runtime_error("reservation has been freed already");
    }
    tracker               = std::addressof(iter->second);
    auto reservation_size = static_cast<int64_t>(tracker->arena->size());
    int64_t pre_allocation_size =
      tracker->allocated_bytes.fetch_add(static_cast<int64_t>(total_bytes));
    int64_t post_allocation_size = pre_allocation_size + static_cast<int64_t>(total_bytes);
    if (post_allocation_size <= reservation_size) {
      upstream_tracked_bytes = 0;
    } else if (pre_allocation_size < reservation_size) {
      upstream_tracked_bytes = static_cast<std::size_t>(post_allocation_size - reservation_size);
    }
  }

  auto [success, post_allocation_size] =
    _allocated_bytes.try_add(upstream_tracked_bytes, _memory_capacity);
  if (success) {
    std::vector<std::byte*> allocated_blocks;
    // Give back what this call took.  The free list has room for every block the resource
    // owns, so putting the taken blocks back cannot allocate.
    auto const undo = [&]() noexcept {
      for (std::byte* ptr : allocated_blocks) {
        _free_blocks.push_back(ptr);
      }
      _allocated_bytes.sub(upstream_tracked_bytes);
      if (tracker) tracker->allocated_bytes.fetch_sub(static_cast<int64_t>(total_bytes));
    };

    try {
      allocated_blocks.reserve(num_blocks);
      for (std::size_t i = 0; i < num_blocks; ++i) {
        if (_free_blocks.empty()) { expand_pool(); }
        if (_free_blocks.empty()) { break; }
        allocated_blocks.push_back(static_cast<std::byte*>(_free_blocks.back()));
        _free_blocks.pop_back();
      }
    } catch (...) {
      undo();  // a failed pool expansion must not strand the blocks taken so far
      throw;
    }

    if (allocated_blocks.size() < num_blocks) {
      undo();
      throw rmm::out_of_memory(
        "Not enough free blocks available in fixed_size_host_memory_resource and pool expansion "
        "failed. total_bytes: " +
        std::to_string(total_bytes) + ", upstream_tracked_bytes: " +
        std::to_string(upstream_tracked_bytes) + ", only " + std::to_string(_free_blocks.size()) +
        " free blocks available from " + std::to_string(num_blocks) + " requested blocks" + ".");
    }
    _peak_allocated_bytes.update_peak(post_allocation_size);
    return allocated_blocks;
  } else {
    if (tracker) tracker->allocated_bytes.fetch_sub(static_cast<int64_t>(total_bytes));
    throw rmm::out_of_memory(
      "Not enough free blocks available in fixed_size_host_memory_resource. "
      "total_bytes: " +
      std::to_string(total_bytes) + ", upstream_tracked_bytes: " +
      std::to_string(upstream_tracked_bytes) + ", only " + std::to_string(_free_blocks.size()) +
      " free blocks available from " + std::to_string(num_blocks) + " requested blocks" + ".");
  }
  return {};
}

void* fixed_size_host_memory_resource::allocate([[maybe_unused]] ::cuda::stream_ref stream,
                                                [[maybe_unused]] std::size_t bytes,
                                                [[maybe_unused]] std::size_t alignment)
{
  throw rmm::logic_error(
    "fixed_size_host_memory_resource doesn't support allocate, use allocate_multiple_blocks");
}

void fixed_size_host_memory_resource::deallocate([[maybe_unused]] ::cuda::stream_ref stream,
                                                 [[maybe_unused]] void* ptr,
                                                 [[maybe_unused]] std::size_t bytes,
                                                 [[maybe_unused]] std::size_t alignment) noexcept
{
}

bool fixed_size_host_memory_resource::operator==(
  fixed_size_host_memory_resource const& other) const noexcept
{
  return this == &other;
}

std::unique_ptr<reserved_arena> fixed_size_host_memory_resource::reserve(
  std::size_t bytes, std::unique_ptr<event_notifier> on_release)
{
  bytes = rmm::align_up(bytes, _block_size);
  if (bytes > _memory_limit) {
    throw std::runtime_error(
      "cuCascade::memory::fixed_size_host_memory_resource: reservation size " +
      std::to_string(bytes) + " exceeds memory limit " + std::to_string(_memory_limit));
  }
  auto const current = _allocated_bytes.load();
  if (_memory_limit < current || (_memory_limit - current) < bytes) { return nullptr; }

  // Allocate and register before charging so std::bad_alloc leaves accounting untouched and
  // ~chunked_reserved_area() never runs release_reservation() for an unregistered arena.
  auto host_slot = std::make_unique<chunked_reserved_area>(chunked_reserved_area::unarmed_tag{});
  {
    std::scoped_lock lock(_mutex);
    auto const result = _active_reservations.try_emplace(host_slot->uuid(), host_slot.get());
    assert(result.second && "insertion failed");
    if (!do_reserve(bytes, _memory_limit)) {
      _active_reservations.erase(result.first);
      return nullptr;
    }
    host_slot->arm(*this, bytes, std::move(on_release));
  }
  return host_slot;
}

std::unique_ptr<reserved_arena> fixed_size_host_memory_resource::reserve_upto(
  std::size_t bytes, std::unique_ptr<event_notifier> on_release)
{
  bytes          = rmm::align_up(bytes, _block_size);
  auto host_slot = std::make_unique<chunked_reserved_area>(chunked_reserved_area::unarmed_tag{});
  {
    std::scoped_lock lock(_mutex);
    [[maybe_unused]] auto const result =
      _active_reservations.try_emplace(host_slot->uuid(), host_slot.get());
    assert(result.second && "insertion failed");
    auto const reserved_bytes = do_reserve_upto(bytes, _memory_limit);
    host_slot->arm(*this, reserved_bytes, std::move(on_release));
  }
  return host_slot;
}

bool fixed_size_host_memory_resource::grow_reservation_by(reserved_arena& arena, std::size_t bytes)
{
  auto* h_reservation_slot = dynamic_cast<chunked_reserved_area*>(&arena);
  assert(h_reservation_slot);
  std::lock_guard lock(_mutex);
  bytes = rmm::align_up(bytes, _block_size);
  // Bytes allocated past the end of the reservation are already charged to _allocated_bytes;
  // growing the reservation over them must not charge them again.
  std::size_t already_charged = 0;
  auto iter                   = _active_reservations.find(h_reservation_slot->uuid());
  assert(iter != _active_reservations.end());
  auto const over = iter->second.allocated_bytes.load() - arena.size();
  if (over > 0) { already_charged = std::min(bytes, static_cast<std::size_t>(over)); }
  auto const new_bytes = bytes - already_charged;
  if (new_bytes == 0 || do_reserve(new_bytes, _memory_limit)) {
    arena._size += static_cast<int64_t>(bytes);
    return true;
  }
  return false;
}

void fixed_size_host_memory_resource::shrink_reservation_to_fit(reserved_arena& arena)
{
  auto* h_reservation_slot = dynamic_cast<chunked_reserved_area*>(&arena);
  assert(h_reservation_slot);
  std::lock_guard lock(_mutex);
  auto iter = _active_reservations.find(h_reservation_slot->uuid());
  assert(iter != _active_reservations.end());
  auto& tracker = iter->second;
  auto current  = std::max(int64_t{0}, tracker.allocated_bytes.load());
  if (current < h_reservation_slot->size()) {
    auto old_res = h_reservation_slot->_size.exchange(current, std::memory_order_relaxed);
    _allocated_bytes.sub(static_cast<std::size_t>(old_res - current));
  }
}

std::size_t fixed_size_host_memory_resource::get_active_reservation_count() const noexcept
{
  std::lock_guard lock(_mutex);
  return _active_reservations.size();
}

std::size_t fixed_size_host_memory_resource::get_peak_total_allocated_bytes() const
{
  return _peak_allocated_bytes.peak();
}

void fixed_size_host_memory_resource::expand_pool()
{
  const std::size_t total_size = _block_size * _pool_size;
  reserve_for_pools(1);  // first: once the upstream memory is taken, nothing may fail

  // See constructor for explanation of this suppression.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
  void* large_allocation = _upstream_mr.allocate(
    ::cuda::stream_ref{cudaStream_t{cudaStreamDefault}}, total_size, alignof(std::max_align_t));
#pragma GCC diagnostic pop

  add_pool(large_allocation);
}

void fixed_size_host_memory_resource::expand_pools_parallel(std::size_t n_pools,
                                                            std::size_t n_threads)
{
  if (n_pools == 0) { return; }
  const std::size_t total_size = _block_size * _pool_size;
  n_threads                    = std::clamp<std::size_t>(n_threads, 1, n_pools);
  reserve_for_pools(n_pools);

  std::vector<void*> allocations(n_pools, nullptr);
  std::atomic<std::size_t> next{0};
  std::exception_ptr error;
  std::mutex error_mutex;
  // device < 0: allocate on the calling thread, whose device is already current.
  auto allocate_pools = [&](int device) {
    try {
      if (device >= 0) { CUCASCADE_CUDA_TRY(cudaSetDevice(device)); }
      for (std::size_t i; (i = next.fetch_add(1)) < n_pools;) {
        allocations[i] = _upstream_mr.allocate(::cuda::stream_ref{cudaStream_t{cudaStreamDefault}},
                                               total_size,
                                               alignof(std::max_align_t));
      }
    } catch (...) {
      next.store(n_pools);  // stop the other threads
      std::lock_guard lock(error_mutex);
      if (!error) { error = std::current_exception(); }
    }
  };

  if (n_threads == 1) {
    allocate_pools(-1);
  } else {
    int device = 0;
    CUCASCADE_CUDA_TRY(cudaGetDevice(&device));
    std::vector<std::thread> threads;
    threads.reserve(n_threads);
    try {
      for (std::size_t t = 0; t < n_threads; ++t) {
        threads.emplace_back(allocate_pools, device);
      }
    } catch (...) {  // could not start a thread: join the ones running, then clean up below
      next.store(n_pools);
      std::lock_guard lock(error_mutex);
      if (!error) { error = std::current_exception(); }
    }
    for (auto& t : threads) {
      t.join();
    }
  }
  if (error) {
    for (void* p : allocations) {
      if (p != nullptr) {
        _upstream_mr.deallocate(::cuda::stream_ref{cudaStream_t{cudaStreamDefault}},
                                p,
                                total_size,
                                alignof(std::max_align_t));
      }
    }
    std::rethrow_exception(error);
  }
  for (void* p : allocations) {
    add_pool(p);
  }
}

void fixed_size_host_memory_resource::reserve_for_pools(std::size_t n_new_pools)
{
  // Grow geometrically, as push_back would, so expanding one pool at a time stays amortised
  // O(1) per block instead of copying the whole free list on every expansion.
  auto const make_room = [](std::vector<void*>& v, std::size_t n) {
    if (v.capacity() < n) { v.reserve(std::max(n, 2 * v.capacity())); }
  };
  auto const pools = _allocated_blocks.size() + n_new_pools;
  make_room(_allocated_blocks, pools);
  make_room(_free_blocks, pools * _pool_size);
}

void fixed_size_host_memory_resource::add_pool(void* large_allocation) noexcept
{
  assert(_allocated_blocks.size() < _allocated_blocks.capacity());
  assert(_free_blocks.capacity() >= (_allocated_blocks.size() + 1) * _pool_size);
  _allocated_blocks.push_back(large_allocation);

  for (std::size_t i = 0; i < _pool_size; ++i) {
    void* block = static_cast<char*>(large_allocation) + (i * _block_size);
    _free_blocks.push_back(block);
  }
}

void fixed_size_host_memory_resource::release_reservation(chunked_reserved_area* arena)
{
  if (!arena) return;

  std::lock_guard guard(_mutex);
  auto iter = _active_reservations.find(arena->uuid());
  if (iter == _active_reservations.end()) {
    throw std::runtime_error("reservation was not registered or already freed");
  }

  auto current    = std::max(int64_t{0}, iter->second.allocated_bytes.load());
  auto arena_size = arena->size();
  auto reclaimed_bytes =
    arena_size > current ? static_cast<std::size_t>(arena_size - current) : 0UL;
  _allocated_bytes.sub(reclaimed_bytes);
  _active_reservations.erase(iter);
}

void fixed_size_host_memory_resource::return_blocks(std::span<std::byte* const> blocks,
                                                    reservation* res) noexcept
{
  if (blocks.empty()) { return; }
  // A pointer dynamic_cast neither throws nor allocates.
  auto* arena = res != nullptr ? dynamic_cast<chunked_reserved_area*>(res->_arena.get()) : nullptr;
  return_allocated_chunks(blocks, arena != nullptr ? arena->uuid() : no_reservation_uuid);
}

void fixed_size_host_memory_resource::return_allocated_chunks(std::span<std::byte* const> chunks,
                                                              std::size_t reservation_uuid) noexcept
{
  size_t reclaimed_bytes = chunks.size() * _block_size;
  std::lock_guard lock(_mutex);
  // Credit the reservation the chunks were allocated under if it is still registered; once it is
  // released, the chunks go back to the pool as unreserved.
  auto const iter = reservation_uuid != no_reservation_uuid
                      ? _active_reservations.find(reservation_uuid)
                      : _active_reservations.end();
  if (iter != _active_reservations.end()) {
    auto& tracker         = iter->second;
    auto reservation_size = static_cast<int64_t>(tracker.arena->size());
    int64_t pre_reclaimation_size =
      tracker.allocated_bytes.fetch_sub(static_cast<int64_t>(reclaimed_bytes));
    int64_t post_reclaimation_size = pre_reclaimation_size - static_cast<int64_t>(reclaimed_bytes);
    if (pre_reclaimation_size <= reservation_size) {
      // allocation fit in reservation
      reclaimed_bytes = 0;
    } else if (post_reclaimation_size < reservation_size) {
      // part of allocation fit in the reservation
      reclaimed_bytes = static_cast<std::size_t>(pre_reclaimation_size - reservation_size);
    }
  }
  // Return blocks to the free list so they can be reused.  It has room for every block the
  // resource owns, so this does not allocate.
  assert(_free_blocks.size() + chunks.size() <= _free_blocks.capacity());
  for (auto* block : chunks) {
    _free_blocks.push_back(block);
  }
  _allocated_bytes.sub(reclaimed_bytes);
}

bool fixed_size_host_memory_resource::do_reserve(std::size_t bytes, std::size_t mem_limit)
{
  auto [success, post_allocation_size] = _allocated_bytes.try_add(bytes, mem_limit);
  if (success) { _peak_allocated_bytes.update_peak(post_allocation_size); }
  return success;
}

std::size_t fixed_size_host_memory_resource::do_reserve_upto(std::size_t bytes,
                                                             std::size_t mem_limit)
{
  auto post_allocation_size = _allocated_bytes.add_bounded(bytes, mem_limit);
  if (bytes > 0) { _peak_allocated_bytes.update_peak(post_allocation_size); }
  return bytes;
}

}  // namespace memory
}  // namespace cucascade
