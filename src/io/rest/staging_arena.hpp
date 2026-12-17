/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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

#include <cucascade/memory/fixed_size_host_memory_resource.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

/**
 * @file staging_arena.hpp
 * @brief The pinned bounce staging of one REST reactor worker.
 *
 * A staged device read receives into pinned host blocks and copies them to the GPU.  Taking those
 * blocks from the shared `fixed_size_host_memory_resource` per GET has two costs: under memory
 * pressure the allocation fails (which stalls the reactor or cancels a whole vectored request),
 * and a failed allocation is the resource's slowest path (it locks every shard and throws).
 *
 * The arena is a per-worker cache of whole blocks in front of that resource.  It is specialized
 * on what a reactor knows at start:
 *
 *  - One thread.  A worker allocates and frees its own staging and nothing else does, so the arena
 *    is thread-confined: acquiring and releasing a lease is a few pushes and pops on arrays sized
 *    at construction.  No lock, no atomic, no heap allocation, nothing shared.
 *  - A fixed number of connections.  A lease is taken when a GET is given a connection, so the
 *    arena keeps `floor` blocks per connection for good and no acquisition can come back empty.
 *
 * Bounds, per connection (blocks are counted for the arena as a whole, not tied to a slot):
 *
 *  - floor: reserved at construction, never returned.  Every lease gets at least this much, or all
 *    it asked for when that is less.
 *  - soft:  the arena grows to it on demand, in batches, and keeps it.
 *  - max:   the most it will hold.  Blocks above soft go back to the resource when a peer is
 *    short (its growth was refused; free blocks only), when the worker has not used them lately
 *    (`decay`), when it has been idle (`settle`), or when asked (`trim`).  Not when the arena's
 *    own growth is refused: that is this arena wanting more, not anyone wanting what it has.
 *
 * A lease may be smaller than requested.  The reactor then fetches what the lease covers and
 * queues the rest of the range as a further GET; it never waits for staging and never fails a
 * request for want of it.
 *
 * While the resource is short the arena stops asking it (exponential backoff), and shares what it
 * holds evenly between its connections instead of first come, first served: many medium GETs move
 * more bytes than a few large ones beside a crowd of floor-sized ones.
 *
 * Arenas do not hand blocks to each other; they share through the resource.  Two things keep one
 * worker from sitting on memory another needs:
 *
 *  - The arenas over one resource share a counter (`staging_arena_options::pressure`).  An arena
 *    whose growth is refused bumps it; every other arena notices once it has served its next
 *    lease (or at `heed()`) and returns the blocks above soft that it then has free.  Only
 *    those: blocks out in leases are in use, and an arena that sheds them too, or stops growing,
 *    leaves memory idle in the resource when every worker is short at once.
 *  - An arena remembers the most blocks it needed at once over the last two windows
 *    (`decay_window`) and `decay()` returns what it holds beyond that (never below soft), so a
 *    worker that stays busy with small GETs does not keep the size of an earlier burst.
 */

namespace cucascade::io::rest::detail {

class staging_arena;

/// Sizes of a @ref staging_arena, in bytes; each is rounded up to whole blocks.
struct staging_arena_options {
  std::size_t slots{0};                       ///< connections of the worker
  std::size_t floor_bytes{1UL << 20};         ///< guaranteed per connection
  std::size_t soft_bytes{4UL << 20};          ///< kept per connection once grown to
  std::size_t max_bytes{16UL << 20};          ///< most held per connection; also the largest lease
  std::chrono::milliseconds backoff_min{2};   ///< first pause after a refused growth
  std::chrono::milliseconds backoff_max{64};  ///< longest pause between growth attempts
  /// How far back `decay()` looks: it keeps the most the arena needed at once over the last
  /// two periods of this length.
  std::chrono::milliseconds decay_window{500};
  /// Shared by the arenas over one resource (it must outlive them), or null: a refused growth
  /// of one makes the others return what they hold above soft.
  std::atomic<std::uint64_t>* pressure{nullptr};
};

/// Counters of a @ref staging_arena (blocks unless named otherwise).
struct staging_arena_stats {
  std::uint64_t leases{0};           ///< leases handed out
  std::uint64_t short_leases{0};     ///< leases smaller than requested
  std::uint64_t refills{0};          ///< growth requests the resource served
  std::uint64_t refill_failures{0};  ///< growth requests the resource refused
  std::uint64_t returned{0};         ///< blocks given back to the resource
  std::size_t held{0};               ///< blocks owned now (free and leased)
  std::size_t peak_held{0};          ///< most blocks ever owned
  std::size_t leased{0};             ///< blocks out in leases now
};

/**
 * @brief The staging blocks of one GET.  Move-only; gives its blocks back to the arena when it
 *        goes, which cannot fail and does not allocate.
 *
 * Must be released on the arena's thread, before the arena.
 */
class staging_lease {
 public:
  staging_lease() noexcept = default;
  staging_lease(staging_lease&& other) noexcept
    : _arena(other._arena), _row(other._row), _count(other._count), _detached(other._detached)
  {
    other._arena = nullptr;
  }
  staging_lease& operator=(staging_lease&& other) noexcept
  {
    if (this != &other) {
      reset();
      _arena       = other._arena;
      _row         = other._row;
      _count       = other._count;
      _detached    = other._detached;
      other._arena = nullptr;
    }
    return *this;
  }
  staging_lease(staging_lease const&)            = delete;
  staging_lease& operator=(staging_lease const&) = delete;
  ~staging_lease() { reset(); }

  /// True while the lease holds blocks.
  [[nodiscard]] explicit operator bool() const noexcept { return _arena != nullptr; }

  /// The blocks, in the order the staged bytes fill them.  Not adjacent in general.
  [[nodiscard]] std::span<std::byte* const> blocks() const noexcept;

  /// Bytes the blocks hold together.
  [[nodiscard]] std::size_t size_bytes() const noexcept;

  /// Give the blocks back now.
  void reset() noexcept;

  /**
   * @brief Keep the first @p bytes of the lease (whole blocks) and give the rest back now: the
   *        part a chunk turned out not to need.  A lease that holds a connection keeps at least
   *        the floor (it brings that back when it goes).  Does not allocate.
   */
  void shrink(std::size_t bytes) noexcept;

 private:
  friend class staging_arena;
  staging_arena* _arena{nullptr};
  std::uint32_t _row{0};
  std::uint32_t _count{0};
  bool _detached{false};
};

/**
 * @brief Thread-confined cache of pinned staging blocks for one reactor worker.
 *
 * Every member must be called on one thread (the worker's); the resource must outlive the arena.
 */
class staging_arena {
 public:
  using resource_type = cucascade::memory::fixed_size_host_memory_resource;

  /**
   * @brief Reserve the floor of as many connections as the resource can cover.
   *
   * @param mr Resource the blocks come from and go back to
   * @param options Connection count and bounds
   * @throws rmm::out_of_memory if the resource cannot cover the floor of even one connection
   * @throws std::invalid_argument if @p options names no connection or a zero floor
   * @throws std::bad_alloc if the bookkeeping cannot be allocated
   */
  staging_arena(resource_type& mr, staging_arena_options const& options);
  ~staging_arena();

  staging_arena(staging_arena const&)            = delete;
  staging_arena& operator=(staging_arena const&) = delete;

  /// Connections whose floor is reserved: at most the requested count, fewer when the resource
  /// was short at construction.  The worker must not run more GETs than this at once.
  [[nodiscard]] std::size_t slots() const noexcept { return _slots; }

  [[nodiscard]] std::size_t block_size() const noexcept { return _block_size; }

  /// Largest lease, in bytes.
  [[nodiscard]] std::size_t max_lease_bytes() const noexcept { return _max * _block_size; }

  /**
   * @brief Take staging for a GET of @p bytes that was just given a connection.
   *
   * The lease covers @p bytes when the arena has or can get the blocks, and otherwise at least
   * the floor (or @p bytes when that is less); it is never larger than `max_lease_bytes()`.
   * Empty only when more leases are attached than the arena has connections (a caller bug).
   */
  [[nodiscard]] staging_lease acquire(std::size_t bytes) noexcept;

  /**
   * @brief Let @p lease outlive its connection (a device copy that no longer needs it).
   *
   * Succeeds only when the floor of the freed connection can be covered again, so the next GET
   * on it is still guaranteed staging.  On false the caller keeps the connection for the lease.
   */
  [[nodiscard]] bool detach(staging_lease& lease) noexcept;

  /**
   * @brief Give memory back to the resource and stop growing for a while.
   *
   * Returns the free blocks above the target now and the rest as leases come back.
   *
   * @param to_floor Shrink to the floor; false shrinks to soft.
   */
  void trim(bool to_floor) noexcept;

  /// Return the free blocks above what the arena keeps (soft, or the target of a pending trim).
  /// For the worker to call when it has been idle.
  void settle() noexcept;

  /// True when `settle()` would have something to return once every lease is back.
  [[nodiscard]] bool above_retained() const noexcept { return _held > _retain; }

  /// Act on a peer's refused growth, if there was one since the last look (see `pressure`):
  /// return the free blocks above soft.  Every lease does this once it has its blocks; a worker
  /// calls it when it has started what it can, which covers one that takes no lease for a while.
  void heed() noexcept
  {
    if (_pressure != nullptr && _pressure->load(std::memory_order_relaxed) != _pressure_seen) {
      heed_peer();
    }
  }

  /**
   * @brief Return the free blocks beyond what the arena needed lately (never below soft).
   *
   * Does nothing until a `decay_window` has passed since it last acted, so it is cheap to call
   * on every pass of the worker's loop.
   *
   * @param now The current time (the caller usually has it)
   */
  void decay(std::chrono::steady_clock::time_point now) noexcept;

  [[nodiscard]] staging_arena_stats stats() const noexcept;

 private:
  friend class staging_lease;

  [[nodiscard]] std::byte** row(std::uint32_t index) noexcept
  {
    return _rows.data() + index * _max;
  }
  [[nodiscard]] std::size_t grow(std::size_t blocks) noexcept;
  void shrink_to(std::size_t target) noexcept;
  void release(std::uint32_t row_index, std::uint32_t count, bool detached) noexcept;
  /// The blocks of @p row_index from @p keep on go back; returns how many the lease keeps.
  [[nodiscard]] std::uint32_t give_back(std::uint32_t row_index,
                                        std::uint32_t count,
                                        std::uint32_t keep,
                                        bool detached) noexcept;
  void refused() noexcept;
  void heed_peer() noexcept;
  /// Blocks the arena needs right now: those leased, and the floor of each lease-less connection.
  void note_need() noexcept
  {
    _window_peak = std::max(_window_peak, _stats.leased + (_slots - _attached) * _floor);
  }

  resource_type& _mr;
  std::size_t _block_size{0};
  std::size_t _slots{0};
  std::size_t _floor{0};  ///< blocks per connection
  std::size_t _soft{0};
  std::size_t _max{0};
  std::size_t _soft_total{0};
  std::size_t _cap{0};     ///< most blocks held
  std::size_t _retain{0};  ///< blocks kept when shrinking
  std::size_t _held{0};
  std::size_t _attached{0};  ///< leases that occupy a connection
  std::size_t _detached{0};
  std::vector<std::byte*> _free;          ///< capacity _cap: never grows
  std::vector<std::byte*> _rows;          ///< one row of _max blocks per possible lease
  std::vector<std::uint32_t> _free_rows;  ///< capacity fixed at construction
  bool _pressured{false};                 ///< the resource refused growth: paused, sharing evenly
  bool _trimming{false};                  ///< a trim still has leased blocks to return
  std::chrono::steady_clock::duration _backoff_min;
  std::chrono::steady_clock::duration _backoff_max;
  std::chrono::steady_clock::duration _backoff;
  std::chrono::steady_clock::time_point _retry_at{};
  std::atomic<std::uint64_t>* _pressure{nullptr};
  std::uint64_t _pressure_seen{0};
  std::chrono::steady_clock::duration _decay_window;
  std::chrono::steady_clock::time_point _window_start;
  std::size_t _window_peak{0};  ///< most blocks needed at once in the current window
  std::size_t _prev_peak{0};    ///< and in the one before
  staging_arena_stats _stats{};
};

inline std::span<std::byte* const> staging_lease::blocks() const noexcept
{
  if (_arena == nullptr) { return {}; }
  return {_arena->row(_row), _count};
}

inline std::size_t staging_lease::size_bytes() const noexcept
{
  return _arena == nullptr ? 0 : _count * _arena->block_size();
}

inline void staging_lease::shrink(std::size_t bytes) noexcept
{
  if (_arena == nullptr) { return; }
  auto const block = _arena->block_size();
  auto const keep =
    static_cast<std::uint32_t>(std::min<std::size_t>(_count, (bytes + block - 1) / block));
  _count = _arena->give_back(_row, _count, keep, _detached);
}

inline void staging_lease::reset() noexcept
{
  if (_arena == nullptr) { return; }
  _arena->release(_row, _count, _detached);
  _arena = nullptr;
}

}  // namespace cucascade::io::rest::detail
