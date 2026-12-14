/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <cucascade/io/execution/storage.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

/**
 * @file host_block_pool.hpp
 * @brief A @c storage_pool over a @c fixed_size_host_memory_resource.
 *
 * Kept out of @c io_execution.hpp because it pulls in the memory layer (RMM, CUDA headers).
 */

namespace cucascade::io {

/**
 * @brief Checks real blocks out of a HOST arena, optionally under a reservation.
 *
 * The HOST charge of a reservation is <tt>max(held, reserved)</tt>: blocks taken under it are
 * covered by what was reserved and only the excess is charged on top.  Every block remembers the
 * reservation it was taken under and goes back to that reservation and no other.
 *
 * The resource and the reservation must outlive the pool and every block checked out of it.
 */
class host_block_pool final : public storage_pool {
 public:
  /**
   * @param resource    the arena the blocks come from
   * @param reservation the reservation they are taken under, or null
   * @param numa_node   the node of @p resource, recorded as each block's placement
   * @param pinned      whether the arena's memory is page-locked
   */
  explicit host_block_pool(memory::fixed_size_host_memory_resource& resource,
                           memory::reservation* reservation = nullptr,
                           int numa_node                    = -1,
                           bool pinned                      = true)
    : _state(std::make_shared<state>(resource, reservation, numa_node, pinned))
  {
  }

  [[nodiscard]] std::size_t block_bytes() const noexcept override
  {
    return _state->resource.get_block_size();
  }

  [[nodiscard]] std::vector<owned_span> checkout(std::size_t blocks) override
  {
    std::vector<owned_span> out;
    if (blocks == 0) { return out; }
    out.reserve(blocks);
    // One owner per block, made before anything is taken: a block that cannot be wrapped would
    // have nowhere to go back from.
    std::vector<std::shared_ptr<block_owner>> owners;
    owners.reserve(blocks);
    for (std::size_t i = 0; i < blocks; ++i) {
      owners.push_back(std::make_shared<block_owner>(_state));
    }
    auto const block_size = block_bytes();
    std::size_t wanted    = blocks;
    std::vector<std::byte*> taken;
    while (wanted != 0) {
      try {
        auto allocation =
          _state->resource.allocate_multiple_blocks(wanted * block_size, _state->reservation);
        taken = allocation->release_blocks();
        break;
      } catch (std::bad_alloc const&) {
        // The arena cannot back that many right now (rmm::out_of_memory derives from
        // bad_alloc): a smaller window may still be backed.
        wanted /= 2;
      }
    }
    storage_placement const placement{
      _state->pinned ? storage_kind::host_pinned : storage_kind::host_pageable,
      _state->numa_node,
      -1};
    for (std::size_t i = 0; i < taken.size(); ++i) {
      owners[i]->block = taken[i];
      _state->outstanding.fetch_add(1, std::memory_order_acq_rel);
      out.emplace_back(
        reinterpret_cast<std::uint8_t*>(taken[i]), block_size, std::move(owners[i]), placement);
    }
    return out;
  }

  [[nodiscard]] std::size_t outstanding_blocks() const noexcept override
  {
    return _state->outstanding.load(std::memory_order_acquire);
  }

  [[nodiscard]] capacity_notifier& storage_returned() noexcept override { return _state->returned; }

 private:
  struct state {
    state(memory::fixed_size_host_memory_resource& r, memory::reservation* res, int node, bool pin)
      : resource(r), reservation(res), numa_node(node), pinned(pin)
    {
    }
    memory::fixed_size_host_memory_resource& resource;
    memory::reservation* reservation;
    int numa_node;
    bool pinned;
    std::atomic<std::size_t> outstanding{0};
    capacity_notifier returned;
  };

  /// Returns its block on destruction.  Allocates nothing.
  struct block_owner {
    explicit block_owner(std::shared_ptr<state> s) noexcept : pool(std::move(s)) {}
    block_owner(block_owner const&)            = delete;
    block_owner& operator=(block_owner const&) = delete;
    ~block_owner()
    {
      if (block == nullptr) { return; }
      pool->resource.return_blocks(std::span<std::byte* const>(&block, 1), pool->reservation);
      pool->outstanding.fetch_sub(1, std::memory_order_acq_rel);
      pool->returned.notify();
    }
    std::shared_ptr<state> pool;
    std::byte* block{nullptr};
  };

  std::shared_ptr<state> _state;
};

}  // namespace cucascade::io
