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

// =================================================================================================
// Design: shards that own slabs
// =================================================================================================
//
// Terms.  A block is _block_size bytes.  A slab ("pool" in the public API) is one upstream
// allocation of bps = _pool_size blocks.  A slot is a slab's place in the index, 0..max_slabs-1;
// a slot is reused after its slab is released.  S shards, fixed at construction.  A thread works
// on shard this_thread_index() % S; the index is a process-wide thread_local integer assigned
// round-robin on first use, the only per-thread state (nothing happens at thread exit, and a
// thread whose first call is a return needs nothing else).
//
// 1. Data structures (src/memory/fixed_size_slab_index.hpp; all sized in the constructor, so no
//    path below allocates)
//    - Per slot, on cache lines of its own: the free-block bitmap (bit b set: block b is free;
//      lowest bit = lowest address), the free count, and the links of its owner's list of
//      completely free slabs.  Plain data guarded by the lock of the slot's owner.  Beside it:
//      owner[s] (atomic: a shard, "pool", or "unmapped") and bases[s] (atomic).
//    - Per shard, on cache lines of its own: its lock (a line to itself); a slot_set of its slabs
//    that have a free
//      block (a multi-level bitmap: leftmost and rightmost member in O(levels)); the list of its
//      completely free slabs; free_blocks, free_slabs and the byte credit, written under the lock
//      and readable without it; a victim hint (the shard it last took blocks from).
//    - The pool: a lock, a slot_set of mapped, completely free slabs that no shard owns, and
//      their count.  The initial slabs start there.  Handed out leftmost first, released
//      rightmost first.
//    - slab_directory: the pointer -> slot lookup (7), with max(16, S) reader counters per
//      table (a power of two), so that threads on different shards use different counters.
//    - growth_mutex: taken only by growth and release (explicit: lock; automatic: try_lock).  A
//      holder leaves through leave_growth_section(), which runs a deferred automatic release (8).
//    - Reservations: per reservation a tracker {mutex, arena, allocated bytes}, created with the
//      arena and shared with the allocations made under it; the registry of live reservations
//      (uuid -> tracker) has _reservations_mutex.  Allocation and return lock only the tracker.
//    - Bytes (6): _allocated_bytes (bytes charged plus the shards' credits), the peak, and
//      _drain_state.
//
// 2. Locks and who writes what
//    Lock order: _reservations_mutex, a tracker's mutex, growth_mutex, shard locks in ascending
//    index order, the pool lock.  A path may skip levels but never goes backwards.  No upstream
//    call is made under a shard or pool lock.  A return never waits for growth_mutex (it only
//    try_locks it).  Nothing holds a shard or pool lock while it waits for the directory.
//    - A slot's bitmap, count and links: under its owner's lock.
//    - owner[s] changes only (a) shard -> shard with both shard locks held, (b) shard <-> pool
//      with the shard lock and the pool lock held, (c) unmapped -> shard or pool under
//      growth_mutex (or in the constructor) with the new owner's lock held, (d) pool -> unmapped
//      under growth_mutex and the pool lock.  Only completely free slabs change owner, so the
//      owner of a slab with a live block is stable while that block is being returned.
//    - A shard's slot_set, list, free_blocks, free_slabs, credit, and the pool's set and count:
//      under that shard's (the pool's) lock.  The victim hint: relaxed, any thread.
//    - bases[s], mapped_count, grown, released, the high water mark, the directory: under
//      growth_mutex (or in the constructor); readers outside it use them for statistics, or (the
//      directory, bases) follow the protocol of 7.
//    Lock type (shard_lock): a 32-bit lock word (0 free, 1 held, 2 held with possible sleepers):
//    an inline compare-and-swap when free, else an out-of-line spin of 64 reads of the word, then
//    a sleep on the word (a direct futex call on Linux, std::atomic::wait elsewhere; see
//    shard_lock for why); unlock wakes one sleeper only from state 2.  It barges, like glibc's
//    normal mutex.  Chosen by
//    measurement (scratch driver, ns per call, median of 3 processes, fix round 1):
//      1-block pair at 1 / 8 / 20 threads: 35 / 37 / 53 (std::mutex with the same spin: 42 / 43 /
//      60, the difference being the library calls of pthread_mutex_trylock/unlock);
//      8-block cross-thread hand-off at 2 / 8 / 20 threads: 336 / 862 / 421 (the same lock word
//      without the spin: 362 / 965 / 998; std::mutex with the spin: 370 / 898 / 448).
//    A pure spinlock is out: it collapsed under real contention in the prototype.
//
// 3. Allocation of n blocks
//    1. Charge the bytes (6).  Unreserved: under the own shard's lock, which stays held for 2
//       and 3, so the common case is one critical section.  Reserved: under the tracker's mutex
//       (the part beyond the reservation through the own shard, 6), then the shard lock.
//    2. Own shard: its leftmost slab with a free block, the lowest free blocks of it; repeat.
//    3. Short: the pool's leftmost slab becomes the shard's (pool lock nested); repeat 2.
//    4. Short: other shards, from the victim hint on, skipping a shard whose free_blocks reads
//       0.  If the victim has a completely free slab: lock both shards (ascending), move such
//       slabs to the own shard while short and take from them, then take blocks of the victim's
//       slabs.  Otherwise take blocks of the victim's slabs under its lock alone; they stay with
//       their slab, and their return goes to its owner.
//    5. Short: growth (4).
//    Blocks are not necessarily adjacent (contiguity is not a requirement).  Bytes are charged
//    before blocks are taken and credited after they are given back (5), so the blocks held or
//    in flight never exceed the charged bytes.  A request of more than max(capacity, limit)
//    bytes can never be charged and is rejected before anything is allocated for it.  If growth
//    throws, the call gives back its blocks, then its bytes, and the exception propagates
//    unchanged.
//
// 4. Growth.  Under growth_mutex: while the shards' and the pool's free-block counters (read
//    without locks) show free blocks, search again (own shard, pool, other shards) instead of
//    stalling every shard with the snapshot; after 3 such searches that found nothing, take the
//    snapshot anyway, so a thread cannot loop on counters that keep showing blocks others take
//    first.  The snapshot: lock every shard (ascending) and the pool.  That is an exact
//    snapshot: every mapped slab has one owner, an owner change needs the old and the new
//    owner's locks (or growth_mutex, held here), and a block changes between free and taken only
//    under its owner's lock, so no slab is between owners and no block is half-way.  If a block
//    is free anywhere, take what is needed (own shard, pool, then the other shards' completely
//    free slabs and blocks), unlock, and if still short look again.  Otherwise unlock them, take
//    the lowest unmapped slot, call the upstream holding only growth_mutex, install the slab
//    (bitmap, base, directory rewrite), lock the own shard, give it the slab and take from it,
//    and loop.  Other threads keep allocating and returning meanwhile; an allocation waits for
//    another thread's upstream call only if it needs to grow itself.
//    Bound.  A slab is added only when no block was free at the snapshot.  Then every block of
//    every mapped slab is held by a caller or in flight, hence charged (3), and the grower has
//    charged the blocks it still lacks; credits only add to the counter.  So
//    mapped * slab_bytes < charged bytes <= _allocated_bytes <= max(capacity, limit) (every add
//    to the counter is bounded by one of the two), at most
//    max(initial_pools, ceil(max(capacity, limit) / slab_bytes)) slabs are ever mapped, and
//    max_slabs = initial_pools + ceil(...) + 1 (clamped) slots suffice.  Running out of slots
//    (only with blocks returned under the wrong reservation, or past the clamp) is
//    rmm::out_of_memory.  Slabs released but not yet given back upstream (8) hold no slot.
//    No deadlock with the directory: its writer (the grower) holds only growth_mutex while it
//    waits for readers; a reader (a return) waits at most for a shard or pool lock, whose holders
//    never wait for growth_mutex or the directory.
//    A failed upstream call.  The capacity is a promise the upstream may not keep.  Changing
//    the capacity while calls compare against it would race them, so the bytes it cannot
//    supply are charged instead: still under growth_mutex, U = capacity - mapped * slab_bytes
//    goes into the counter (an unbounded add: in-flight charges, the failing one included, may
//    already exceed the mapped bytes) and the mapped slabs are kept (release stops at their
//    count).  Then every charge bounded by the capacity or a limit <= capacity is also bounded
//    by the mapped bytes, so unreserved allocations never need growth again and every getter
//    that reads the counter reports what is there.  U is the counter's own: only this path
//    adds or subtracts it, so nothing underflows.  The exception still propagates (and is
//    logged once the lock is released).  A later growth (an allocation under a reservation
//    granted before the failure) that succeeds recomputes U from the new mapped count; at
//    U = 0 the slabs are no longer kept.
//
// 5. Return.  Inside one directory read section, per run of blocks of one slab: look the slot
//    up, read its owner (relaxed: the slab's last owner change happened before the block was
//    handed out, and that before this return, so the read sees it), lock it, re-check the owner
//    (retry if it changed; by 2 it cannot while the run is live: a debug assertion says so, and
//    the re-check guards a future change that moves partly used slabs), set the bits and count
//    them.  The owner's lock stays held while consecutive runs have the same owner, so a
//    multi-block return locks once per owner, not once per slab; at most one shard lock is held
//    at a time.  The lookup is a branch-free binary search (returned slabs come in no
//    predictable order).  A slab that became completely free stays with its shard, unless the
//    automatic release policy is on: then it goes to the pool at once (pool lock nested), and after
//    the read section the release trigger runs (8).  Unreserved, the bytes are credited to the
//    shard of the last run inside that run's critical section, after its bits; reserved, the
//    tracker settles them after all runs, and the part that was beyond the reservation is credited
//    through the own shard.  Blocks before bytes.  No heap allocation, noexcept.
//
// 6. Bytes.  _allocated_bytes = bytes charged (live allocations beyond their reservations, plus
//    the reservations) + the credits of all shards.  chunk = max(block, min(32 * block, 16 MiB));
//    a shard keeps at most 2 chunks.  bound = min(capacity, limit).  _drain_state: bit 0 is the
//    sticky flag, and every reclaim in progress adds 2; draining() is _drain_state != 0, read
//    under the shard's lock at every charge, credit and refill (relaxed: the lock orders it, see
//    Reclaim).
//    - Charge b (own shard locked): take it from the credit if (counter - credit left) <= capacity
//      (with limit > capacity, reservations can lift the counter past the capacity while a shard
//      still holds credit, so spending credit is checked like any charge; failing it, only a
//      reclaim can tell); if short by d: unless draining, try_add(d + chunk, capacity) and keep
//      a chunk; otherwise, or if that fails, try_add(d, capacity) and keep nothing.
//    - Credit b (the shard locked): draining: fetch_sub(b).  Otherwise into the credit; what is
//      above 2 chunks goes back with a fetch_sub.  (Keeping 2 chunks, not 1, lets a call of up to
//      2 chunks alternate with its return without touching the counter.)
//    - Reserve b (own shard locked): from the credit first, the rest with try_add(rest, limit);
//      with the credit covering it, the check is counter - (credit left) <= limit.  Either way the
//      reserving thread's check is (counter - own credit) + b <= limit, which is exact when no
//      other shard holds credit.  reserve_upto likewise, bounded by that room.  Releasing and
//      shrinking a reservation subtract directly.
//    - Reclaim.  A bounded add that fails (a charge against the capacity, a reserve against the
//      limit, a short reserve_upto) unlocks its shard and enters a drain_scope: +2 and the
//      sticky bit (seq_cst); then, shard by shard, lock, move the credit to the counter (the
//      fetch_sub inside the critical section), unlock; then retry once under its own shard lock;
//      then leave (-2).  Exhaustion is reported only if the retry fails.  With credits off for
//      good (below) no shard holds credit, so the failed check was exact: no pass, no retry.
//      Why no credit exists at the retry: take a shard i.  The reclaim's critical section on i
//      zeroes its credit.  A critical section on i that comes later happens after the +2, which
//      stays until after the retry, so it sees draining(): it neither refills nor keeps credit.
//      Critical sections that came earlier are undone by the pass.  The pass subtracts each
//      credit in the critical section that zeroes it, so a concurrent reclaim that finds a credit
//      gone finds it gone from the counter too.  So at the retry the counter is exactly the
//      charged bytes, and the retry fails only when the charged bytes leave no room: what a
//      single counter without credits would report.  Single-threaded every check is the round A
//      check (no other shard holds credit).  This covers charge, reserve, reserve_upto and
//      grow_by (which reserves), and every rollback path, which only credits.
//      Two differences from the plan's single flag, both needed for this argument: the count
//      of reclaims in progress (a flag cleared by a fetch_sub during the pass would let shards
//      refill before the retry), and the subtraction inside the critical section (with it after
//      the unlock, a second reclaim could pass and retry while the first still held those bytes
//      in the counter; the test "A reclaim of credits is not undone by returns during it" failed
//      that way).
//    - The sticky bit keeps credits off near the bound: it is cleared by a fetch_sub that leaves
//      the counter at or below bound - S * 2 * chunk.  When bound <= S * 2 * chunk it is set at
//      construction and never cleared: every charge is exact, as in round A.
//    - get_total_allocated_bytes() and get_available_memory() subtract the sum of the credits:
//      exact when no call is in flight.  The sum reads every shard's credit line, which its
//      owner writes on most calls (up to S cache misses per getter call); with credits off for
//      good it is skipped.  The peak candidate at every charge is
//      counter - own credit (a load when the credit covered the charge): exact with one thread,
//      above the true peak by at most the other shards' credits with several.  A shard remembers
//      the last candidate it raised the peak to and skips the shared peak for candidates at or
//      below it (the peak never falls, so this changes nothing).
//
// 7. ptr -> slab (returns).  Slab bases are arbitrary (16-byte alignment at best): binary search
//    for the greatest base <= p, then check p - base < slab_bytes.  Reader protocol
//    (slab_directory::reader): b = active; stripe[b][k] += 1 (seq_cst); if active is still b,
//    read table b and decrement the stripe (release) when done, else decrement and retry.
//    Writer (growth only, serialized by growth_mutex): w = 1 - active; wait until every
//    stripe[w] is 0; rewrite table w (entries of mapped slots plus the new one); active = w
//    (seq_cst).  Correctness is the store-load (Dekker) pattern on seq_cst operations: in their
//    single total order either a reader's increment comes before the writer's load of that
//    stripe, so the writer waits for the reader to leave (whose release decrement makes its
//    reads happen before the rewrite), or it comes after, so the reader's following load of
//    active comes after the writer's previous flip to 1 - w and sees 1 - w (it retries) or the
//    w stored after the rewrite (whose release makes the new table visible).  Readers never
//    wait for the writer; a reader retries only if a flip happened in between.
//    A release does not touch the directory (it must not wait for readers): the released slab's
//    entry stays until the next rewrite drops it.  A stale entry is harmless: no block being
//    returned lies in a released range, and a new slab reusing that range (or slot) is handed
//    out only after the rewrite that drops the stale entry, so its blocks can only be returned
//    by threads that synchronized with that growth, after the flip.
//
// 8. Release of slabs (explicit release_free_slabs(), or the automatic policy), under
//    growth_mutex: every shard hands its completely free slabs to the pool (shard lock, pool
//    lock nested); then, under the pool lock, pool slabs are unmapped from the right while the
//    free blocks (shards and pool) would stay at or above the bytes to keep and more than
//    min_slabs slabs are mapped.  Nothing takes blocks of a pool slab without the pool lock, so
//    a slab unmapped under it has no live and no owed block.  Its base goes into a fixed-size
//    release_batch; the memory goes upstream only after growth_mutex is unlocked (when the
//    batch is full the releaser unlocks, deallocates and locks again), so a grower never waits
//    for an upstream deallocation.  Meanwhile the slot may be regrown: its old base was saved
//    first.  With the policy off a completely free slab stays with its shard (no slab moves
//    through the pool on every slab-sized allocation), so only release_free_slabs() gives it
//    back.
//    Automatic release.  With the policy on, a return that sent a slab to the pool, with the
//    thresholds met (also the rollback of a failed allocation), and turning the policy on (so that
//    slabs freed while it was off are swept from the shards and released), sets _release_pending
//    (seq_cst), issues a seq_cst fence and try_locks growth_mutex; it never waits.  Every holder of
//    growth_mutex (that thread if its try_lock succeeded, a grower, an explicit releaser) leaves
//    through leave_growth_section() (growth_section's destructor, so also when a growth throws):
//      loop: if pending.exchange(false): run the policy;  unlock;  deallocate the batch;
//            seq_cst fence;  if !pending.load(): done;  if !try_lock(): done.
//    Why a trigger cannot be lost (no slab stays in the pool past the policy's thresholds
//    because its return lost the try_lock): take the returner's fence Fr and the holder's fence
//    Fh after its last unlock.  They are ordered in the single total order S of seq_cst
//    operations.  If Fr comes first, the holder's load after Fh sees the returner's store (or a
//    later value): it loops, and either runs the policy or fails try_lock because another thread
//    holds the lock, which then runs the same exit protocol with pending still set (only an
//    exchange that runs the policy clears it).  If Fh comes first, the returner's try_lock after
//    Fr sees the holder's unlock (or a later state of the mutex): it succeeds, or another thread
//    holds the lock, as before.  This assumes that the mutex is one atomic object that try_lock
//    reads and that try_lock does not fail spuriously on a free mutex (glibc: a strong CAS); the
//    standard allows spurious failures, in which case the policy runs at the next growth or
//    release.  The returner's move to the pool is sequenced before its store, so whoever
//    exchanges the flag finds the slab in the pool.  If the policy fills the batch, pending is
//    set again and the loop continues after deallocating.
//
// 9. Progress and costs.  Allocation and return block only on shard and pool locks, held for
//    short, bounded critical sections (a few bitmap words per slab touched), and on the
//    reservation's own mutex.  Growth and release are blocking (growth_mutex; the snapshot takes
//    every shard lock briefly; the directory writer waits for readers inside their short read
//    sections).  Costs of the sharding: a shard packs only within its own slabs (about 6 % more
//    partly used slabs than one global leftmost order after churn, in the prototype with 8
//    threads); with fewer slabs than busy shards, calls take blocks from other shards' slabs and
//    contend on their locks, and step 4 reads up to S - 1 shards' counters; a single thread
//    allocating mixed sizes is slower than the old single free list (driver, fix round 1: about
//    125 vs 87 ns per call); the per-shard slot_set costs S * max_slabs / 8 bytes.  The spin of
//    the shard lock costs nothing measurable at one thread (it runs only when the word is held).
// =================================================================================================

#include "fixed_size_slab_index.hpp"

#include <cucascade/error.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/notification_channel.hpp>
#include <cucascade/nvtx.hpp>

#include <rmm/aligned.hpp>
#include <rmm/error.hpp>
#include <rmm/resource_ref.hpp>

#include <nvtx3/nvtx3.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cucascade {
namespace memory {

namespace {

/// Most slab slots an index is built for, whatever the capacity (2^20 slots of the default
/// 128 MiB slabs is 128 TiB).
constexpr std::size_t max_slab_slots = std::size_t{1} << 20;

/// Shards chosen automatically at most.
constexpr std::size_t max_automatic_shards = 64;

/// Largest byte credit chunk.
constexpr std::size_t max_credit_chunk = std::size_t{16} << 20;

/// Bit of _drain_state that keeps credits off until the counter falls well below the bounds.
constexpr std::size_t drain_sticky = 1;
/// What a reclaim in progress adds to _drain_state.
constexpr std::size_t drain_active = 2;

constexpr std::size_t npos = detail::shard_index::npos;

/// Searches a grower makes without the snapshot while the counters show free blocks but it finds
/// none, before it takes the snapshot anyway.
constexpr std::size_t max_empty_searches = 3;

[[nodiscard]] std::size_t ceil_div(std::size_t a, std::size_t b) noexcept
{
  return a / b + (a % b != 0 ? 1 : 0);
}

[[nodiscard]] std::size_t saturating_add(std::size_t a, std::size_t b) noexcept
{
  return a > std::numeric_limits<std::size_t>::max() - b ? std::numeric_limits<std::size_t>::max()
                                                         : a + b;
}

[[nodiscard]] std::size_t saturating_mul(std::size_t a, std::size_t b) noexcept
{
  return b != 0 && a > std::numeric_limits<std::size_t>::max() / b
           ? std::numeric_limits<std::size_t>::max()
           : a * b;
}

/// Slots for every slab the resource can need at once (see the design comment, 4).
[[nodiscard]] std::size_t max_slabs_for(std::size_t capacity,
                                        std::size_t limit,
                                        std::size_t slab_bytes,
                                        std::size_t initial_pools) noexcept
{
  std::size_t const for_bytes = ceil_div(std::max(capacity, limit), slab_bytes);
  std::size_t const wanted    = saturating_add(saturating_add(for_bytes, initial_pools), 1);
  return std::max(std::min(wanted, max_slab_slots), std::max<std::size_t>(initial_pools, 1));
}

/// Explicit: as given (clamped to max_shards).  Automatic: the hardware threads rounded up to a
/// power of two, at most max_automatic_shards, and at most the slabs the resource can ever map
/// rounded down to a power of two (a shard without a slab only takes blocks from others).
[[nodiscard]] std::size_t shard_count_for(std::size_t requested, std::size_t max_slabs) noexcept
{
  if (requested != 0) { return std::min(requested, detail::shard_index::max_shards); }
  std::size_t const threads  = std::max<std::size_t>(std::thread::hardware_concurrency(), 1);
  std::size_t const by_slabs = std::bit_floor(std::max<std::size_t>(max_slabs, 1));
  return std::min({std::bit_ceil(threads), max_automatic_shards, by_slabs});
}

::cuda::stream_ref upstream_stream() noexcept
{
  return ::cuda::stream_ref{cudaStream_t{cudaStreamDefault}};
}

}  // namespace

/// Accounting of one reservation.  Allocation and return lock only @c mutex; grow, shrink and
/// release lock _reservations_mutex first.
struct fixed_size_host_memory_resource::reservation_tracker {
  reservation_tracker(fixed_size_host_memory_resource* o, chunked_reserved_area* a) noexcept
    : owner(o), arena(a)
  {
  }

  fixed_size_host_memory_resource* const owner;
  std::mutex mutex;
  /// The reservation while it is registered, null once released.  Its size is written under
  /// both mutex and _reservations_mutex, so holding either is enough to read it.
  chunked_reserved_area* arena;
  int64_t allocated_bytes{0};  ///< Bytes allocated under it and not given back (under mutex)
};

/// The slabs: shards, pool and per-slot state, pointer lookup, bases, the growth lock, and the
/// constants of the byte credit.
struct fixed_size_host_memory_resource::slab_index {
  slab_index(std::size_t max_slabs,
             std::size_t blocks_per_slab,
             std::size_t slab_size,
             std::size_t shards,
             std::size_t chunk,
             std::size_t bound)
    : index(max_slabs, blocks_per_slab, shards),
      directory(max_slabs, slab_size, index.shard_count()),
      bases(std::make_unique<std::atomic<std::uintptr_t>[]>(max_slabs)),
      slab_bytes(slab_size),
      chunk_bytes(chunk),
      max_credit(saturating_mul(chunk, 2)),
      credits_enabled(bound > saturating_mul(index.shard_count(), max_credit)),
      drain_clear_at(credits_enabled ? bound - index.shard_count() * max_credit : 0)
  {
  }

  [[nodiscard]] bool mapped(std::size_t slot) const noexcept
  {
    return index.owner(slot).load(std::memory_order_relaxed) != detail::shard_index::no_owner;
  }

  /// Slots at or above this are unmapped (written under growth_mutex).
  [[nodiscard]] std::size_t high_water() const noexcept
  {
    return high.load(std::memory_order_relaxed);
  }

  /// The lowest unmapped slot, or npos (growth_mutex held).
  [[nodiscard]] std::size_t lowest_unmapped() const noexcept
  {
    std::size_t const end = high_water();
    for (std::size_t s = 0; s < end; ++s) {
      if (!mapped(s)) { return s; }
    }
    return end < index.max_slabs() ? end : npos;
  }

  /// Map fresh @p memory at unmapped @p slot: every block free, not yet owned (growth_mutex
  /// held, or the constructor).  The caller then gives it to a shard or the pool.
  void install(std::size_t slot, void* memory) noexcept
  {
    auto const base = reinterpret_cast<std::uintptr_t>(memory);
    index.prepare(slot);
    bases[slot].store(base, std::memory_order_relaxed);
    directory.insert(base, slot, [this](std::size_t s) { return mapped(s); });
    mapped_count.fetch_add(1, std::memory_order_relaxed);
    grown.fetch_add(1, std::memory_order_relaxed);
    if (slot >= high_water()) { high.store(slot + 1, std::memory_order_relaxed); }
  }

  /// Unmap pool slab @p slot (growth_mutex and the pool lock held).  @return Its base
  std::uintptr_t unmap(std::size_t slot) noexcept
  {
    std::uintptr_t const base = bases[slot].load(std::memory_order_relaxed);
    index.unmap_from_pool(slot);
    mapped_count.fetch_sub(1, std::memory_order_relaxed);
    released.fetch_add(1, std::memory_order_relaxed);
    std::size_t end = high_water();
    while (end > 0 && !mapped(end - 1)) {
      --end;
    }
    high.store(end, std::memory_order_relaxed);
    return base;
  }

  detail::shard_index index;
  detail::slab_directory directory;
  std::unique_ptr<std::atomic<std::uintptr_t>[]> bases;
  std::size_t const slab_bytes;
  std::size_t const chunk_bytes;     ///< A shard's credit refill
  std::size_t const max_credit;      ///< Most credit a shard keeps (two chunks)
  bool const credits_enabled;        ///< min(capacity, limit) leaves room for every shard's credit
  std::size_t const drain_clear_at;  ///< Sticky drain clears at or below this counter value
  std::atomic<std::size_t> mapped_count{0};
  std::atomic<std::size_t> grown{0};
  std::atomic<std::size_t> released{0};
  std::atomic<std::size_t> high{0};  ///< One past the highest mapped slot
  /// Serializes growth and release; nothing else takes it.  On a line of its own: a release
  /// trigger try_locks it from a return, and every return reads the fields above.
  alignas(64) std::mutex growth_mutex;
};

/// Bases of slabs unmapped under growth_mutex, to be deallocated after unlocking.  Fixed size,
/// so that releasing (also from a return) allocates nothing.
struct fixed_size_host_memory_resource::release_batch {
  static constexpr std::size_t capacity = 32;

  [[nodiscard]] bool full() const noexcept { return size == capacity; }
  void push(std::uintptr_t base) noexcept { bases[size++] = base; }

  std::array<std::uintptr_t, capacity> bases{};
  std::size_t size{0};
};

/// Holds growth_mutex (or tried to) and the batch of slabs released under it; leaving runs a
/// deferred automatic release and gives the batch's memory upstream after unlocking (design
/// comment, 8).  Also on the exception path of a failed growth.
class fixed_size_host_memory_resource::growth_section {
 public:
  explicit growth_section(fixed_size_host_memory_resource& mr)
    : _mr(mr), _lock(mr._slabs->growth_mutex)
  {
  }
  growth_section(fixed_size_host_memory_resource& mr, std::try_to_lock_t)
    : _mr(mr), _lock(mr._slabs->growth_mutex, std::try_to_lock)
  {
  }
  ~growth_section()
  {
    if (_lock.owns_lock()) { _mr.leave_growth_section(_lock, _batch); }
  }

  growth_section(growth_section const&)            = delete;
  growth_section& operator=(growth_section const&) = delete;

  [[nodiscard]] bool owns_lock() const noexcept { return _lock.owns_lock(); }
  [[nodiscard]] release_batch& batch() noexcept { return _batch; }

  /// Give the batch's memory upstream without holding the lock, then lock again.
  void flush()
  {
    _lock.unlock();
    _mr.deallocate_released(_batch);
    _lock.lock();
  }

 private:
  fixed_size_host_memory_resource& _mr;
  std::unique_lock<std::mutex> _lock;
  release_batch _batch;
};

/// A reclaim of the shards' credits in progress: from construction to destruction no shard takes
/// or keeps credit (design comment, 6).  Construction also sets the sticky bit.
class fixed_size_host_memory_resource::drain_scope {
 public:
  explicit drain_scope(fixed_size_host_memory_resource& mr) noexcept : _mr(mr)
  {
    _mr._drain_state.fetch_add(drain_active, std::memory_order_seq_cst);
    _mr._drain_state.fetch_or(drain_sticky, std::memory_order_seq_cst);
    _mr.drain_credits();
  }
  ~drain_scope() { _mr._drain_state.fetch_sub(drain_active, std::memory_order_seq_cst); }

  drain_scope(drain_scope const&)            = delete;
  drain_scope& operator=(drain_scope const&) = delete;

 private:
  fixed_size_host_memory_resource& _mr;
};

namespace {

/// Every shard lock (ascending) and then the pool lock: the exact snapshot of the growth path.
class all_slabs_lock {
 public:
  explicit all_slabs_lock(detail::shard_index& index) noexcept : _index(index)
  {
    for (std::size_t i = 0; i < _index.shard_count(); ++i) {
      _index.shard_at(i).lock.lock();
    }
    _index.pool().lock.lock();
  }
  ~all_slabs_lock()
  {
    _index.pool().lock.unlock();
    for (std::size_t i = _index.shard_count(); i-- > 0;) {
      _index.shard_at(i).lock.unlock();
    }
  }

  all_slabs_lock(all_slabs_lock const&)            = delete;
  all_slabs_lock& operator=(all_slabs_lock const&) = delete;

 private:
  detail::shard_index& _index;
};

/// The locks of two different shards, ascending.
/// Appends taken blocks to an allocation's list (which has room), loading a slab's base once
/// per run of blocks from it.
class block_emitter {
 public:
  block_emitter(std::atomic<std::uintptr_t> const* bases,
                std::size_t block_size,
                std::vector<std::byte*>& out) noexcept
    : _bases(bases), _block_size(block_size), _out(out)
  {
  }

  void operator()(std::size_t slot, std::size_t block) noexcept
  {
    if (slot != _slot) {
      _slot = slot;
      _base = _bases[slot].load(std::memory_order_relaxed);
    }
    _out.push_back(reinterpret_cast<std::byte*>(_base + block * _block_size));
  }

 private:
  std::atomic<std::uintptr_t> const* _bases;
  std::size_t _block_size;
  std::vector<std::byte*>& _out;
  std::size_t _slot{npos};
  std::uintptr_t _base{0};
};

class shard_pair_lock {
 public:
  shard_pair_lock(detail::shard_index& index, std::size_t a, std::size_t b) noexcept
    : _first(index.shard_at(std::min(a, b)).lock), _second(index.shard_at(std::max(a, b)).lock)
  {
    _first.lock();
    _second.lock();
  }
  ~shard_pair_lock()
  {
    _second.unlock();
    _first.unlock();
  }

  shard_pair_lock(shard_pair_lock const&)            = delete;
  shard_pair_lock& operator=(shard_pair_lock const&) = delete;

 private:
  detail::shard_lock& _first;
  detail::shard_lock& _second;
};

}  // namespace

// cccl_async_resource_ref copy-construction goes through __basic_any virtual dispatch,
// which GCC incorrectly flags as a potential null dereference (false positive).
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
fixed_size_host_memory_resource::fixed_size_host_memory_resource(
  int device_id,
  rmm::device_async_resource_ref upstream_mr,
  std::size_t memory_limit,
  std::size_t memory_capacity,
  std::size_t block_size,
  std::size_t pool_size,
  std::size_t initial_pools,
  std::size_t initial_pool_threads,
  std::size_t shards)
  : _space_id(Tier::HOST, device_id),
    _memory_limit(memory_limit),
    _memory_capacity(memory_capacity),
    _block_size(rmm::align_up(block_size, alignof(std::max_align_t))),
    _pool_size(pool_size),
    _initial_pools(initial_pools),
    _upstream_mr(upstream_mr)
{
  if (_block_size == 0 || _pool_size == 0) {
    throw std::invalid_argument(
      "fixed_size_host_memory_resource: block size and pool size must be positive");
  }
  if (_pool_size > std::numeric_limits<std::size_t>::max() / _block_size) {
    throw std::invalid_argument("fixed_size_host_memory_resource: pool bytes overflow");
  }
  std::size_t const slab_bytes = _block_size * _pool_size;
  std::size_t const chunk =
    std::max(_block_size, std::min(saturating_mul(_block_size, 32), max_credit_chunk));
  std::size_t const max_slabs =
    max_slabs_for(_memory_capacity, _memory_limit, slab_bytes, initial_pools);
  _slabs = std::make_unique<slab_index>(max_slabs,
                                        _pool_size,
                                        slab_bytes,
                                        shard_count_for(shards, max_slabs),
                                        chunk,
                                        std::min(_memory_capacity, _memory_limit));
  // Without room for every shard's credit, credits stay off for good: exact accounting.
  if (!_slabs->credits_enabled) { _drain_state.store(drain_sticky, std::memory_order_relaxed); }
  _release_retain_bytes.store(slab_bytes, std::memory_order_relaxed);
  _release_min_slabs.store(initial_pools, std::memory_order_relaxed);
  expand_pools_parallel(initial_pools, initial_pool_threads);
}

fixed_size_host_memory_resource::~fixed_size_host_memory_resource()
{
  if (!_slabs) { return; }
  auto& idx = *_slabs;
  for (std::size_t s = 0; s < idx.index.max_slabs(); ++s) {
    if (idx.mapped(s)) {
      _upstream_mr.deallocate(upstream_stream(),
                              reinterpret_cast<void*>(idx.bases[s].load(std::memory_order_relaxed)),
                              idx.slab_bytes,
                              alignof(std::max_align_t));
    }
  }
}
#pragma GCC diagnostic pop

std::shared_ptr<fixed_size_host_memory_resource::reservation_tracker>
fixed_size_host_memory_resource::make_reservation_tracker(chunked_reserved_area& arena)
{
  return std::make_shared<reservation_tracker>(this, &arena);
}

// ---------------------------------------------------------------------------------------------
// Getters
// ---------------------------------------------------------------------------------------------

std::size_t fixed_size_host_memory_resource::credit_held() const noexcept
{
  // Reads every shard's credit line, which its owner writes on most calls: a getter call costs
  // up to S cache misses.  Nothing to read when credits are off for good.
  if (!_slabs->credits_enabled) { return 0; }
  auto const& idx = _slabs->index;
  std::size_t c   = 0;
  for (std::size_t i = 0; i < idx.shard_count(); ++i) {
    c += idx.shard_at(i).credit.load(std::memory_order_relaxed);
  }
  return c;
}

std::size_t fixed_size_host_memory_resource::get_total_allocated_bytes() const noexcept
{
  std::size_t const credits = credit_held();
  std::size_t const counter = _allocated_bytes.load();
  return counter > credits ? counter - credits : 0;
}

std::size_t fixed_size_host_memory_resource::get_total_materialized_bytes() const noexcept
{
  auto const total = get_total_blocks();
  auto const free  = get_free_blocks();
  return total > free ? (total - free) * _block_size : 0;
}

std::size_t fixed_size_host_memory_resource::get_total_unclaimed_bytes() const noexcept
{
  auto const reserved  = _total_reserved_bytes.load(std::memory_order_acquire);
  auto const allocated = get_total_allocated_bytes();
  return allocated > reserved ? allocated - reserved : 0;
}

std::size_t fixed_size_host_memory_resource::get_expected_residual_reserved_bytes() const noexcept
{
  return _total_expected_residual_bytes.load(std::memory_order_relaxed);
}

std::size_t fixed_size_host_memory_resource::get_available_memory() const noexcept
{
  auto const current_bytes = get_total_allocated_bytes();
  return _memory_capacity > current_bytes ? _memory_capacity - current_bytes : 0;
}

std::size_t fixed_size_host_memory_resource::get_unbacked_bytes() const noexcept
{
  return _unbacked_bytes.load(std::memory_order_relaxed);
}

std::size_t fixed_size_host_memory_resource::get_total_reserved_bytes() const noexcept
{
  return _total_reserved_bytes.load(std::memory_order_acquire);
}

std::size_t fixed_size_host_memory_resource::get_block_size() const noexcept { return _block_size; }

std::size_t fixed_size_host_memory_resource::get_free_blocks() const noexcept
{
  return _slabs->index.free_blocks();
}

std::size_t fixed_size_host_memory_resource::get_total_blocks() const noexcept
{
  return _slabs->mapped_count.load(std::memory_order_relaxed) * _pool_size;
}

std::size_t fixed_size_host_memory_resource::get_max_slabs() const noexcept
{
  return _slabs->index.max_slabs();
}

std::size_t fixed_size_host_memory_resource::get_shard_count() const noexcept
{
  return _slabs->index.shard_count();
}

rmm::device_async_resource_ref fixed_size_host_memory_resource::get_upstream_resource() noexcept
{
  return _upstream_mr;
}

std::size_t fixed_size_host_memory_resource::get_peak_total_allocated_bytes() const
{
  return _peak_allocated_bytes.peak();
}

std::size_t fixed_size_host_memory_resource::get_active_reservation_count() const noexcept
{
  std::lock_guard lock(_reservations_mutex);
  return _active_reservations.size();
}

// ---------------------------------------------------------------------------------------------
// Byte accounting (design comment, 6)
// ---------------------------------------------------------------------------------------------

// The helpers below are inline (used only in this file), so that the hot paths do not call them
// through the GOT and the compiler can inline them.

inline std::size_t fixed_size_host_memory_resource::own_shard() const noexcept
{
  std::size_t const shards = _slabs->index.shard_count();
  std::size_t const index  = detail::this_thread_index();
  return std::has_single_bit(shards) ? index & (shards - 1) : index % shards;
}

inline bool fixed_size_host_memory_resource::draining() const noexcept
{
  return _drain_state.load(std::memory_order_relaxed) != 0;
}

inline void fixed_size_host_memory_resource::note_peak(std::size_t sid,
                                                       std::size_t counter,
                                                       std::size_t own_credit) noexcept
{
  // The peak only rises, so a candidate at or below a value this shard saw it reach cannot
  // raise it: skip the shared peak in the common case.
  auto& sh                    = _slabs->index.shard_at(sid);
  std::size_t const candidate = counter > own_credit ? counter - own_credit : 0;
  if (candidate <= sh.peak_seen) { return; }
  _peak_allocated_bytes.update_peak(candidate);
  sh.peak_seen = candidate;
}

inline std::size_t fixed_size_host_memory_resource::subtract_bytes(std::size_t bytes) noexcept
{
  std::size_t const after = _allocated_bytes.sub(bytes);
  if (_slabs->credits_enabled && after <= _slabs->drain_clear_at &&
      (_drain_state.load(std::memory_order_relaxed) & drain_sticky) != 0) {
    _drain_state.fetch_and(~drain_sticky, std::memory_order_seq_cst);
  }
  return after;
}

void fixed_size_host_memory_resource::drain_credits() noexcept
{
  auto& idx = _slabs->index;
  for (std::size_t i = 0; i < idx.shard_count(); ++i) {
    auto& sh = idx.shard_at(i);
    // The subtraction stays inside the critical section: a concurrent reclaim that finds this
    // credit gone must also find it out of the counter (design comment, 6).
    std::lock_guard<detail::shard_lock> lock(sh.lock);
    std::size_t const c = sh.credit.load(std::memory_order_relaxed);
    if (c == 0) { continue; }
    sh.credit.store(0, std::memory_order_relaxed);
    subtract_bytes(c);
  }
}

inline bool fixed_size_host_memory_resource::charge_locked(std::size_t sid,
                                                           std::size_t bytes) noexcept
{
  auto& sh            = _slabs->index.shard_at(sid);
  std::size_t const c = sh.credit.load(std::memory_order_relaxed);
  if (c >= bytes) {
    // Charged bytes afterwards are at most counter - (credit left).  With limit > capacity,
    // reservations can lift the counter past the capacity while a shard still holds credit,
    // so the capacity is checked here too; failing it, only a reclaim can tell (6).
    std::size_t const left    = c - bytes;
    std::size_t const counter = _allocated_bytes.load(std::memory_order_relaxed);
    if (counter - left > _memory_capacity) { return false; }
    sh.credit.store(left, std::memory_order_relaxed);
    note_peak(sid, counter, left);
    return true;
  }
  std::size_t const missing = bytes - c;
  if (!draining()) {
    std::size_t const chunk = _slabs->chunk_bytes;
    auto [refilled, after] =
      _allocated_bytes.try_add(saturating_add(missing, chunk), _memory_capacity);
    if (refilled) {
      sh.credit.store(chunk, std::memory_order_relaxed);
      note_peak(sid, after, chunk);
      return true;
    }
  }
  auto [charged, after] = _allocated_bytes.try_add(missing, _memory_capacity);
  if (!charged) { return false; }
  sh.credit.store(0, std::memory_order_relaxed);
  note_peak(sid, after, 0);
  return true;
}

void fixed_size_host_memory_resource::charge_after_drain(std::size_t sid, std::size_t bytes)
{
  auto& lock   = _slabs->index.shard_at(sid).lock;
  bool charged = false;
  // With credits off for good no shard holds credit: the failed charge was exact.
  if (_slabs->credits_enabled) {
    drain_scope const drain(*this);
    lock.lock();
    charged = charge_locked(sid, bytes);
    if (!charged) { lock.unlock(); }
  }
  if (!charged) {
    throw rmm::out_of_memory("fixed_size_host_memory_resource: allocating " +
                             std::to_string(bytes) + " bytes would exceed the capacity of " +
                             std::to_string(_memory_capacity) + " (" +
                             std::to_string(get_total_allocated_bytes()) + " allocated)");
  }
}

void fixed_size_host_memory_resource::charge_bytes(std::size_t bytes)
{
  std::size_t const sid = own_shard();
  auto& lock            = _slabs->index.shard_at(sid).lock;
  lock.lock();
  if (!charge_locked(sid, bytes)) {
    lock.unlock();
    charge_after_drain(sid, bytes);
  }
  lock.unlock();
}

void fixed_size_host_memory_resource::charge(reservation_tracker& tracker, std::size_t bytes)
{
  std::lock_guard lock(tracker.mutex);
  if (tracker.owner != this || tracker.arena == nullptr) {
    throw std::runtime_error("reservation has been freed already");
  }
  // Only the part beyond the reservation is charged; the reservation itself already is.
  auto const reservation_size        = tracker.arena->size();
  auto const pre                     = tracker.allocated_bytes;
  auto const post                    = pre + static_cast<int64_t>(bytes);
  std::size_t upstream_tracked_bytes = bytes;
  if (post <= reservation_size) {
    upstream_tracked_bytes = 0;
  } else if (pre < reservation_size) {
    upstream_tracked_bytes = static_cast<std::size_t>(post - reservation_size);
  }
  // Covered by the reservation: no shared counter is touched (its charge updated the peak).
  if (upstream_tracked_bytes != 0) { charge_bytes(upstream_tracked_bytes); }
  tracker.allocated_bytes = post;
}

bool fixed_size_host_memory_resource::reserve_locked(std::size_t sid,
                                                     std::size_t bytes,
                                                     std::size_t limit) noexcept
{
  auto& sh            = _slabs->index.shard_at(sid);
  std::size_t const c = sh.credit.load(std::memory_order_relaxed);
  if (c >= bytes) {
    // Exact for the bytes charged: (counter - c) + bytes <= limit, counter unchanged.
    std::size_t const left    = c - bytes;
    std::size_t const counter = _allocated_bytes.load();
    if (counter - left > limit) { return false; }
    sh.credit.store(left, std::memory_order_relaxed);
    note_peak(sid, counter, left);
    return true;
  }
  auto [charged, after] = _allocated_bytes.try_add(bytes - c, limit);
  if (!charged) { return false; }
  sh.credit.store(0, std::memory_order_relaxed);
  note_peak(sid, after, 0);
  return true;
}

std::size_t fixed_size_host_memory_resource::reserve_upto_locked(std::size_t sid,
                                                                 std::size_t bytes,
                                                                 std::size_t limit) noexcept
{
  auto& sh                  = _slabs->index.shard_at(sid);
  std::size_t const c       = sh.credit.load(std::memory_order_relaxed);
  std::size_t const counter = _allocated_bytes.load();
  // Charged bytes before: at most counter - c.  Room up to the limit from there.
  std::size_t const charged = counter - c;
  std::size_t const room    = limit > charged ? limit - charged : 0;
  std::size_t const want    = std::min(bytes, room);
  if (want == 0) { return 0; }
  if (want <= c) {
    sh.credit.store(c - want, std::memory_order_relaxed);
    note_peak(sid, counter, c - want);
    return want;
  }
  std::size_t more      = want - c;
  auto const after      = _allocated_bytes.add_bounded(more, limit);
  std::size_t const got = c + more;
  sh.credit.store(0, std::memory_order_relaxed);
  if (got > 0) { note_peak(sid, after, 0); }
  return got;
}

inline void fixed_size_host_memory_resource::credit_locked(std::size_t sid,
                                                           std::size_t bytes) noexcept
{
  if (bytes == 0) { return; }
  if (draining()) {
    subtract_bytes(bytes);
    return;
  }
  auto& sh      = _slabs->index.shard_at(sid);
  std::size_t c = sh.credit.load(std::memory_order_relaxed) + bytes;
  if (c > _slabs->max_credit) {
    subtract_bytes(c - _slabs->max_credit);
    c = _slabs->max_credit;
  }
  sh.credit.store(c, std::memory_order_relaxed);
}

void fixed_size_host_memory_resource::credit_bytes(std::size_t bytes) noexcept
{
  if (bytes == 0) { return; }
  std::size_t const sid = own_shard();
  std::lock_guard<detail::shard_lock> lock(_slabs->index.shard_at(sid).lock);
  credit_locked(sid, bytes);
}

void fixed_size_host_memory_resource::credit(reservation_tracker* tracker,
                                             std::size_t bytes) noexcept
{
  if (tracker != nullptr) {
    std::lock_guard lock(tracker->mutex);
    // A reservation released since (or one of another resource): everything goes back
    // unreserved.
    if (tracker->owner == this && tracker->arena != nullptr) {
      auto const reservation_size = tracker->arena->size();
      auto const pre              = tracker->allocated_bytes;
      auto const post             = pre - static_cast<int64_t>(bytes);
      tracker->allocated_bytes    = post;
      if (pre <= reservation_size) {
        bytes = 0;  // the allocation fit in the reservation
      } else if (post < reservation_size) {
        bytes = static_cast<std::size_t>(pre - reservation_size);  // part of it did
      }
    }
  }
  credit_bytes(bytes);
}

bool fixed_size_host_memory_resource::do_reserve(std::size_t bytes, std::size_t mem_limit)
{
  std::size_t const sid = own_shard();
  auto& lock            = _slabs->index.shard_at(sid).lock;
  lock.lock();
  bool reserved = reserve_locked(sid, bytes, mem_limit);
  lock.unlock();
  if (!reserved && _slabs->credits_enabled) {  // without credits the check was exact
    drain_scope const drain(*this);
    lock.lock();
    reserved = reserve_locked(sid, bytes, mem_limit);
    lock.unlock();
  }
  return reserved;
}

std::size_t fixed_size_host_memory_resource::do_reserve_upto(std::size_t bytes,
                                                             std::size_t mem_limit)
{
  std::size_t const sid = own_shard();
  auto& lock            = _slabs->index.shard_at(sid).lock;
  lock.lock();
  std::size_t got = reserve_upto_locked(sid, bytes, mem_limit);
  lock.unlock();
  if (got < bytes && _slabs->credits_enabled) {  // without credits the check was exact
    drain_scope const drain(*this);
    lock.lock();
    got += reserve_upto_locked(sid, bytes - got, mem_limit);
    lock.unlock();
  }
  return got;
}

// ---------------------------------------------------------------------------------------------
// Allocation (design comment, 3 and 4)
// ---------------------------------------------------------------------------------------------

fixed_size_host_memory_resource::fixed_multiple_blocks_allocation
fixed_size_host_memory_resource::allocate_multiple_blocks(std::size_t total_bytes, reservation* res)
{
  CUCASCADE_FUNC_RANGE();

  reservation_tracker* tracker = nullptr;
  if (res) {
    auto* h_reservation_slot = dynamic_cast<chunked_reserved_area*>(res->_arena.get());
    if (h_reservation_slot == nullptr) {
      throw std::runtime_error("cannot make allocation with other reservation type");
    }
    tracker = h_reservation_slot->_tracker.get();
  }

  auto buffers = allocate_blocks(total_bytes, tracker);
  try {
    return multiple_blocks_allocation::create(std::move(buffers), *this, res);
  } catch (...) {
    // create() takes the blocks only once it cannot fail, so they are still ours here (the
    // wrapper's allocation threw): give them back with their byte and reservation accounting.
    return_allocated_chunks(buffers, tracker);
    throw;
  }
}

std::vector<std::byte*> fixed_size_host_memory_resource::allocate_multiple_blocks_internal(
  std::size_t total_bytes, reservation_tracker* tracker)
{
  CUCASCADE_FUNC_RANGE();
  return allocate_blocks(total_bytes, tracker);
}

// Inline (used only in this file): allocate_multiple_blocks() reaches it without an
// interposable call.
inline std::vector<std::byte*> fixed_size_host_memory_resource::allocate_blocks(
  std::size_t total_bytes, reservation_tracker* tracker)
{
  if (total_bytes == 0) { return {}; }

  // Whole blocks, computed without overflowing.  No request above max(capacity, limit) can be
  // charged (reservations are bounded by the limit, the rest by the capacity): reject it before
  // reserving room for its blocks, which could itself fail with std::bad_alloc.
  std::size_t const num_blocks = ceil_div(total_bytes, _block_size);
  std::size_t const max_bytes  = std::max(_memory_capacity, _memory_limit);
  if (num_blocks > max_bytes / _block_size) {
    throw rmm::out_of_memory("fixed_size_host_memory_resource: allocating " +
                             std::to_string(total_bytes) + " bytes exceeds the capacity of " +
                             std::to_string(_memory_capacity) + " and the limit of " +
                             std::to_string(_memory_limit));
  }
  total_bytes = num_blocks * _block_size;
  // First, so that a failure leaves nothing to undo, and so that taking blocks cannot allocate.
  std::vector<std::byte*> blocks;
  blocks.reserve(num_blocks);

  // Bytes before blocks.  Unreserved, one acquisition of the shard's lock covers both.
  std::size_t const sid = own_shard();
  auto& lock            = _slabs->index.shard_at(sid).lock;
  if (tracker != nullptr) {
    charge(*tracker, total_bytes);
    lock.lock();
  } else {
    lock.lock();
    if (!charge_locked(sid, total_bytes)) {
      lock.unlock();
      charge_after_drain(sid, total_bytes);  // returns with the lock held
    }
  }
  try {
    take_blocks(sid, num_blocks, blocks);  // releases the lock
  } catch (...) {
    // A failed growth must not strand the blocks taken so far, nor their bytes.
    bool const moved = give_back_blocks(blocks, 0);
    credit(tracker, total_bytes);
    if (moved) { maybe_release_slabs(); }
    log_growth_failure();
    throw;
  }
  return blocks;
}

inline void fixed_size_host_memory_resource::take_blocks(std::size_t sid,
                                                         std::size_t n,
                                                         std::vector<std::byte*>& out)
{
  auto& slabs = *_slabs;
  auto& idx   = slabs.index;
  block_emitter emit(slabs.bases.get(), _block_size, out);
  // 1. The shard's own slabs, leftmost first; 2. the pool's leftmost slabs.
  std::size_t got = idx.take(sid, n, emit);
  while (got < n && idx.pool().count.load(std::memory_order_relaxed) != 0 && idx.adopt(sid)) {
    got += idx.take(sid, n - got, emit);
  }
  idx.shard_at(sid).lock.unlock();
  // 3. Other shards' slabs; 4. growth.
  if (got < n) { got += steal_blocks(sid, n - got, out); }
  if (got < n) { grow_blocks(sid, n - got, out); }
}

std::size_t fixed_size_host_memory_resource::search_blocks(std::size_t sid,
                                                           std::size_t n,
                                                           std::vector<std::byte*>& out) noexcept
{
  auto& slabs = *_slabs;
  auto& idx   = slabs.index;
  block_emitter emit(slabs.bases.get(), _block_size, out);
  std::size_t got = 0;
  {
    std::lock_guard<detail::shard_lock> lock(idx.shard_at(sid).lock);
    got = idx.take(sid, n, emit);
    while (got < n && idx.pool().count.load(std::memory_order_relaxed) != 0 && idx.adopt(sid)) {
      got += idx.take(sid, n - got, emit);
    }
  }
  if (got < n) { got += steal_blocks(sid, n - got, out); }
  return got;
}

std::size_t fixed_size_host_memory_resource::steal_blocks(std::size_t sid,
                                                          std::size_t n,
                                                          std::vector<std::byte*>& out) noexcept
{
  auto& slabs = *_slabs;
  auto& idx   = slabs.index;
  block_emitter emit(slabs.bases.get(), _block_size, out);
  std::size_t const shards = idx.shard_count();
  auto& own                = idx.shard_at(sid);
  std::size_t const start  = own.victim.load(std::memory_order_relaxed);
  std::size_t got          = 0;
  for (std::size_t k = 0; k < shards && got < n; ++k) {
    std::size_t const v = (start + k) % shards;
    if (v == sid) { continue; }
    auto& victim = idx.shard_at(v);
    if (victim.free_blocks.load(std::memory_order_relaxed) == 0) { continue; }
    std::size_t const before = got;
    if (victim.free_slabs.load(std::memory_order_relaxed) != 0) {
      // A completely free slab moves to this shard: both locks, so that it is never invisible.
      shard_pair_lock const both(idx, sid, v);
      while (got < n && idx.move_free_slab(v, sid)) {
        got += idx.take(sid, n - got, emit);
      }
      if (got < n) { got += idx.take(v, n - got, emit); }
    } else {
      // Blocks of the victim's slabs; they stay with their slab, returns go to its owner.
      std::lock_guard<detail::shard_lock> lock(victim.lock);
      got += idx.take(v, n - got, emit);
    }
    if (got != before) { own.victim.store(v, std::memory_order_relaxed); }
  }
  return got;
}

void fixed_size_host_memory_resource::grow_blocks(std::size_t sid,
                                                  std::size_t n,
                                                  std::vector<std::byte*>& out)
{
  auto& slabs = *_slabs;
  auto& idx   = slabs.index;
  block_emitter emit(slabs.bases.get(), _block_size, out);
  // Only growers and releasers take this lock.  Leaving the section (also by a throw) runs an
  // automatic release deferred to this thread.
  nvtx3::scoped_range_in<libcucascade_domain> range{"fixed_size_host_memory_resource::grow"};
  growth_section section(*this);
  std::size_t got = 0;
  // Searches that found nothing although the lock-free counters showed free blocks.
  std::size_t empty_searches = 0;
  while (got < n) {
    // The counters (read without locks) show free blocks: search again instead of stalling
    // every shard with the snapshot.  Bounded, so that counters that keep showing blocks this
    // thread cannot get (taken by others first) do not keep it here.
    if (empty_searches < max_empty_searches && idx.free_blocks() != 0) {
      std::size_t const found = search_blocks(sid, n - got, out);
      got += found;
      if (found == 0) { ++empty_searches; }
      continue;
    }
    // The exact snapshot: every shard and the pool locked, so no slab is between owners and no
    // block between free and taken.  Grow only if no block is free anywhere.
    bool any_free = false;
    {
      all_slabs_lock const all(idx);
      any_free = idx.pool().count.load(std::memory_order_relaxed) != 0;
      for (std::size_t i = 0; i < idx.shard_count() && !any_free; ++i) {
        any_free = idx.shard_at(i).free_blocks.load(std::memory_order_relaxed) != 0;
      }
      if (any_free) {
        got += idx.take(sid, n - got, emit);
        while (got < n && idx.adopt_locked(sid)) {
          got += idx.take(sid, n - got, emit);
        }
        for (std::size_t v = 0; v < idx.shard_count() && got < n; ++v) {
          if (v == sid) { continue; }
          while (got < n && idx.move_free_slab(v, sid)) {
            got += idx.take(sid, n - got, emit);
          }
          if (got < n) { got += idx.take(v, n - got, emit); }
        }
      }
    }
    if (got == n || any_free) { continue; }

    std::size_t const slot = slabs.lowest_unmapped();
    if (slot == npos) {
      throw rmm::out_of_memory("fixed_size_host_memory_resource: all " +
                               std::to_string(idx.max_slabs()) + " slab slots are in use; " +
                               std::to_string(n - got) + " more blocks needed");
    }
    // The upstream call holds only growth_mutex: no lock an allocation or a return needs.
    void* memory = nullptr;
    try {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
      memory =
        _upstream_mr.allocate(upstream_stream(), slabs.slab_bytes, alignof(std::max_align_t));
#pragma GCC diagnostic pop
      if (memory == nullptr) {
        throw rmm::out_of_memory("fixed_size_host_memory_resource: upstream returned null");
      }
    } catch (...) {
      // The capacity cannot be reached: charge what is missing (design comment, 4).
      if (settle_unbacked_locked()) {
        _growth_failure_unlogged.store(true, std::memory_order_relaxed);
      }
      throw;
    }
    slabs.install(slot, memory);
    if (_unbacked_bytes.load(std::memory_order_relaxed) != 0) { settle_unbacked_locked(); }
    std::lock_guard<detail::shard_lock> lock(idx.shard_at(sid).lock);
    idx.add_to_shard(sid, slot);
    got += idx.take(sid, n - got, emit);
  }
}

bool fixed_size_host_memory_resource::settle_unbacked_locked() noexcept
{
  auto const& slabs         = *_slabs;
  std::size_t const mapped  = slabs.mapped_count.load(std::memory_order_relaxed);
  std::size_t const backed  = saturating_mul(mapped, slabs.slab_bytes);
  std::size_t const target  = _memory_capacity > backed ? _memory_capacity - backed : 0;
  std::size_t const current = _unbacked_bytes.load(std::memory_order_relaxed);
  // Kept before the charge rises and released after it falls: a release never runs between
  // them (it holds growth_mutex), but this keeps the two consistent for readers too.
  if (target != 0) { _kept_slabs.store(mapped, std::memory_order_relaxed); }
  if (target > current) {
    _allocated_bytes.add(target - current);
  } else if (target < current) {
    subtract_bytes(current - target);
  }
  _unbacked_bytes.store(target, std::memory_order_relaxed);
  if (target == 0) { _kept_slabs.store(0, std::memory_order_relaxed); }
  return target > current;
}

void fixed_size_host_memory_resource::log_growth_failure() noexcept
{
  if (!_growth_failure_unlogged.exchange(false, std::memory_order_relaxed)) { return; }
  std::size_t const unbacked = _unbacked_bytes.load(std::memory_order_relaxed);
  std::size_t const mapped   = _slabs->mapped_count.load(std::memory_order_relaxed);
  CUCASCADE_LOG_ERROR(
    "fixed_size_host_memory_resource (host {}): the upstream resource failed to grow the pool "
    "to its capacity of {} bytes; {} slabs ({} bytes) are mapped and kept, and the {} bytes "
    "it could not supply are now counted as allocated",
    _space_id.device_id,
    _memory_capacity,
    mapped,
    mapped * _slabs->slab_bytes,
    unbacked);
}

// ---------------------------------------------------------------------------------------------
// Return (design comment, 5)
// ---------------------------------------------------------------------------------------------

inline bool fixed_size_host_memory_resource::give_back_blocks(std::span<std::byte* const> blocks,
                                                              std::size_t bytes_to_credit) noexcept
{
  auto& slabs        = *_slabs;
  auto& idx          = slabs.index;
  auto const shards  = idx.shard_count();
  bool const to_pool = _release_enabled.load(std::memory_order_relaxed);
  bool moved         = false;
  bool credited      = bytes_to_credit == 0;
  // The shard whose lock this thread holds: kept while consecutive runs have the same owner,
  // so that a multi-block return locks once per owner, not once per slab.  At most one shard
  // lock is held at a time.
  std::size_t held = npos;
  auto release     = [&] {
    if (held != npos) {
      idx.shard_at(held).lock.unlock();
      held = npos;
    }
  };
  {
    detail::slab_directory::reader const reader(slabs.directory);
    std::size_t const count = blocks.size();
    std::size_t i           = 0;
    while (i < count) {
      std::uintptr_t base    = 0;
      std::size_t const slot = reader.find(reinterpret_cast<std::uintptr_t>(blocks[i]), base);
      if (slot == npos) {
        assert(false && "block does not belong to this resource");
        ++i;
        continue;
      }
      // The run of blocks of this slab.
      std::size_t end = i + 1;
      while (end < count &&
             reinterpret_cast<std::uintptr_t>(blocks[end]) - base < slabs.slab_bytes) {
        ++end;
      }
      // A slab with a live block never changes owner (only completely free slabs move), so
      // the re-check below cannot fail; it guards that invariant at the cost of one load.
      std::size_t o = npos;
      for (;;) {
        o = idx.owner(slot).load(std::memory_order_relaxed);
        if (o >= shards) {
          assert(false && "returned block of a slab no shard owns");
          break;
        }
        if (o != held) {
          release();
          idx.shard_at(o).lock.lock();
          held = o;
        }
        if (idx.owner(slot).load(std::memory_order_relaxed) == o) { break; }
        assert(false && "the owner of a slab with a live block changed");
        release();
      }
      if (o < shards) {
        for (std::size_t k = i; k < end; ++k) {
          std::size_t const offset = reinterpret_cast<std::uintptr_t>(blocks[k]) - base;
          assert(offset % _block_size == 0 && "not the start of a block");
          idx.mark_free(slot, offset / _block_size);
        }
        if (idx.publish_free(o, slot, end - i) && to_pool) {
          idx.to_pool(o, slot);
          moved = true;
        }
        // Blocks before bytes: the credit goes to the shard of the last run, in its section.
        if (end == count && !credited) {
          credit_locked(o, bytes_to_credit);
          credited = true;
        }
      }
      i = end;
    }
    release();
  }
  if (!credited) { credit_bytes(bytes_to_credit); }
  return moved;
}

void fixed_size_host_memory_resource::return_allocated_chunks(std::span<std::byte* const> chunks,
                                                              reservation_tracker* tracker) noexcept
{
  if (chunks.empty()) { return; }
  std::size_t const bytes = chunks.size() * _block_size;
  bool moved              = false;
  if (tracker == nullptr) {
    moved = give_back_blocks(chunks, bytes);
  } else {
    // Blocks first, bytes after: blocks held or in flight never exceed the charged bytes.
    moved = give_back_blocks(chunks, 0);
    credit(tracker, bytes);
  }
  if (moved) { maybe_release_slabs(); }
}

void fixed_size_host_memory_resource::return_blocks(std::span<std::byte* const> blocks,
                                                    reservation* res) noexcept
{
  if (blocks.empty()) { return; }
  // A pointer dynamic_cast neither throws nor allocates.
  auto* arena = res != nullptr ? dynamic_cast<chunked_reserved_area*>(res->_arena.get()) : nullptr;
  return_allocated_chunks(blocks, arena != nullptr ? arena->_tracker.get() : nullptr);
}

// ---------------------------------------------------------------------------------------------
// Release (design comment, 8)
// ---------------------------------------------------------------------------------------------

namespace {

/// Whether releasing one more slab leaves at least @p keep_bytes of free blocks.
[[nodiscard]] bool can_release(std::size_t free_blocks,
                               std::size_t block_size,
                               std::size_t slab_bytes,
                               std::size_t keep_bytes) noexcept
{
  std::size_t const free_bytes = free_blocks * block_size;
  return free_bytes >= slab_bytes && free_bytes - slab_bytes >= keep_bytes;
}

}  // namespace

std::size_t fixed_size_host_memory_resource::release_free_slabs(std::size_t keep_free_bytes)
{
  CUCASCADE_FUNC_RANGE();
  growth_section section(*this);
  std::size_t released = 0;
  for (;;) {
    bool const more = release_slabs_locked(keep_free_bytes, 0, section.batch());
    released += section.batch().size * _slabs->slab_bytes;
    if (!more) { break; }
    section.flush();  // a full batch goes upstream without the lock, then the scan goes on
  }
  return released;  // leaving the section gives the last batch upstream
}

bool fixed_size_host_memory_resource::release_slabs_locked(std::size_t keep_free_bytes,
                                                           std::size_t min_slabs,
                                                           release_batch& batch) noexcept
{
  auto& slabs = *_slabs;
  auto& idx   = slabs.index;
  // The shards' completely free slabs go to the pool first.
  for (std::size_t i = 0; i < idx.shard_count(); ++i) {
    auto& sh = idx.shard_at(i);
    if (sh.free_slabs.load(std::memory_order_relaxed) == 0) { continue; }
    std::lock_guard<detail::shard_lock> lock(sh.lock);
    idx.all_free_to_pool(i);
  }
  // After a failed growth the mapped slabs are kept (design comment, 4).
  min_slabs = std::max(min_slabs, _kept_slabs.load(std::memory_order_relaxed));
  std::lock_guard<detail::shard_lock> lock(idx.pool().lock);
  for (;;) {
    std::size_t const slot = idx.pool().slabs.rightmost();
    if (slot == detail::slot_set::npos) { return false; }
    if (slabs.mapped_count.load(std::memory_order_relaxed) <= min_slabs) { return false; }
    if (!can_release(idx.free_blocks(), _block_size, slabs.slab_bytes, keep_free_bytes)) {
      return false;
    }
    if (batch.full()) { return true; }
    // The base first: once unmapped, the slot can be regrown before the memory goes upstream.
    batch.push(slabs.unmap(slot));
  }
}

bool fixed_size_host_memory_resource::release_by_policy_locked(release_batch& batch) noexcept
{
  if (!_release_enabled.load(std::memory_order_acquire)) { return false; }
  return release_slabs_locked(_release_retain_bytes.load(std::memory_order_relaxed),
                              _release_min_slabs.load(std::memory_order_relaxed),
                              batch);
}

void fixed_size_host_memory_resource::deallocate_released(release_batch& batch) noexcept
{
  for (std::size_t i = 0; i < batch.size; ++i) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
    _upstream_mr.deallocate(upstream_stream(),
                            reinterpret_cast<void*>(batch.bases[i]),
                            _slabs->slab_bytes,
                            alignof(std::max_align_t));
#pragma GCC diagnostic pop
  }
  batch.size = 0;
}

void fixed_size_host_memory_resource::leave_growth_section(std::unique_lock<std::mutex>& lock,
                                                           release_batch& batch) noexcept
{
  // The exit protocol of the design comment, 8.
  for (;;) {
    if (_release_pending.exchange(false, std::memory_order_seq_cst) &&
        release_by_policy_locked(batch)) {
      // The batch filled up before the policy was done: go round again after deallocating.
      _release_pending.store(true, std::memory_order_seq_cst);
    }
    lock.unlock();
    deallocate_released(batch);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!_release_pending.load(std::memory_order_seq_cst) || !lock.try_lock()) { return; }
  }
}

void fixed_size_host_memory_resource::maybe_release_slabs() noexcept
{
  if (!_release_enabled.load(std::memory_order_acquire)) { return; }
  auto& slabs          = *_slabs;
  auto const retain    = _release_retain_bytes.load(std::memory_order_relaxed);
  auto const min_slabs = std::max(_release_min_slabs.load(std::memory_order_relaxed),
                                  _kept_slabs.load(std::memory_order_relaxed));
  if (slabs.mapped_count.load(std::memory_order_relaxed) <= min_slabs ||
      !can_release(slabs.index.free_blocks(), _block_size, slabs.slab_bytes, retain)) {
    return;
  }
  // Never wait.  The flag goes up before the try_lock: if a grower or releaser holds the lock,
  // it runs the policy before it is done (design comment, 8); if nobody does, this thread does
  // when it leaves the section.
  _release_pending.store(true, std::memory_order_seq_cst);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  growth_section const section(*this, std::try_to_lock);
}

void fixed_size_host_memory_resource::set_slab_release_policy(
  slab_release_policy const& policy) noexcept
{
  _release_retain_bytes.store(policy.retain_free_bytes.value_or(_slabs->slab_bytes),
                              std::memory_order_relaxed);
  _release_min_slabs.store(policy.min_slabs.value_or(_initial_pools), std::memory_order_relaxed);
  bool const was_enabled = _release_enabled.exchange(policy.enabled, std::memory_order_acq_rel);
  if (policy.enabled && !was_enabled) {
    // Slabs that became completely free while the policy was off sit in their shards: run the
    // policy once now, as a return that sends a slab to the pool would (never waits).
    _release_pending.store(true, std::memory_order_seq_cst);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    growth_section const section(*this, std::try_to_lock);
  }
}

fixed_size_host_memory_resource::slab_release_policy
fixed_size_host_memory_resource::get_slab_release_policy() const noexcept
{
  slab_release_policy policy;
  policy.enabled           = _release_enabled.load(std::memory_order_acquire);
  policy.retain_free_bytes = _release_retain_bytes.load(std::memory_order_relaxed);
  policy.min_slabs         = _release_min_slabs.load(std::memory_order_relaxed);
  return policy;
}

fixed_size_host_memory_resource::slab_stats fixed_size_host_memory_resource::get_slab_stats() const
{
  auto& slabs = *_slabs;
  auto& idx   = slabs.index;
  slab_stats stats;
  stats.block_size      = _block_size;
  stats.blocks_per_slab = _pool_size;
  stats.max_slabs       = idx.max_slabs();
  stats.occupancy_histogram.assign(_pool_size + 1, 0);
  std::size_t const end = std::min(slabs.high_water(), idx.max_slabs());
  for (std::size_t s = 0; s < end; ++s) {
    // One owner's lock at a time: exact when no call is in flight.
    for (;;) {
      std::uint32_t const o = idx.owner(s).load(std::memory_order_acquire);
      if (o == detail::shard_index::no_owner) { break; }
      auto& lock = o == detail::shard_index::pool_owner ? idx.pool().lock : idx.shard_at(o).lock;
      std::lock_guard<detail::shard_lock> guard(lock);
      if (idx.owner(s).load(std::memory_order_relaxed) != o) { continue; }
      ++stats.mapped_slabs;
      auto const free = std::min(idx.slab_free_blocks(s), _pool_size);
      if (free == _pool_size) { ++stats.fully_free_slabs; }
      ++stats.occupancy_histogram[_pool_size - free];
      break;
    }
  }
  stats.free_blocks    = idx.free_blocks();
  stats.slabs_grown    = slabs.grown.load(std::memory_order_relaxed);
  stats.slabs_released = slabs.released.load(std::memory_order_relaxed);
  stats.bytes_held     = stats.mapped_slabs * slabs.slab_bytes;
  stats.unbacked_bytes = _unbacked_bytes.load(std::memory_order_relaxed);
  return stats;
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

// ---------------------------------------------------------------------------------------------
// Reservations
// ---------------------------------------------------------------------------------------------

std::unique_ptr<reserved_arena> fixed_size_host_memory_resource::reserve(
  std::size_t bytes,
  std::unique_ptr<event_notifier> on_release,
  std::optional<std::size_t> expected_residual)
{
  bytes = rmm::align_up(bytes, _block_size);
  if (bytes > _memory_limit) {
    throw std::runtime_error(
      "cuCascade::memory::fixed_size_host_memory_resource: reservation size " +
      std::to_string(bytes) + " exceeds memory limit " + std::to_string(_memory_limit));
  }
  if (do_reserve(bytes, _memory_limit)) {
    auto host_slot = std::make_unique<chunked_reserved_area>(
      *this, bytes, std::move(on_release), expected_residual);
    this->register_reservation(host_slot.get());
    return host_slot;
  }
  return nullptr;
}

std::unique_ptr<reserved_arena> fixed_size_host_memory_resource::reserve_upto(
  std::size_t bytes,
  std::unique_ptr<event_notifier> on_release,
  std::optional<std::size_t> expected_residual)
{
  bytes               = rmm::align_up(bytes, _block_size);
  auto reserved_bytes = do_reserve_upto(bytes, _memory_limit);
  auto host_slot      = std::make_unique<chunked_reserved_area>(
    *this, reserved_bytes, std::move(on_release), expected_residual);
  this->register_reservation(host_slot.get());
  return host_slot;
}

bool fixed_size_host_memory_resource::grow_reservation_by(reserved_arena& arena, std::size_t bytes)
{
  auto* h_reservation_slot = dynamic_cast<chunked_reserved_area*>(&arena);
  assert(h_reservation_slot);
  std::lock_guard lock(_reservations_mutex);
  auto& tracker = *h_reservation_slot->_tracker;
  std::lock_guard tracker_lock(tracker.mutex);
  bytes = rmm::align_up(bytes, _block_size);
  // Bytes allocated past the end of the reservation are already charged to _allocated_bytes;
  // growing the reservation over them must not charge them again.
  std::size_t already_charged = 0;
  auto const over             = tracker.allocated_bytes - arena.size();
  if (over > 0) { already_charged = std::min(bytes, static_cast<std::size_t>(over)); }
  auto const new_bytes = bytes - already_charged;
  if (new_bytes == 0 || do_reserve(new_bytes, _memory_limit)) {
    arena._size += static_cast<int64_t>(bytes);
    _total_reserved_bytes.fetch_add(bytes, std::memory_order_release);
    return true;
  }
  return false;
}

void fixed_size_host_memory_resource::shrink_reservation_to_fit(reserved_arena& arena)
{
  auto* h_reservation_slot = dynamic_cast<chunked_reserved_area*>(&arena);
  assert(h_reservation_slot);
  std::lock_guard lock(_reservations_mutex);
  auto& tracker = *h_reservation_slot->_tracker;
  std::lock_guard tracker_lock(tracker.mutex);
  auto current = std::max(int64_t{0}, tracker.allocated_bytes);
  if (current < h_reservation_slot->size()) {
    auto const old_res   = std::exchange(h_reservation_slot->_size, current);
    auto const reclaimed = static_cast<std::size_t>(old_res - current);
    auto const new_size  = static_cast<std::size_t>(current);
    subtract_bytes(reclaimed);
    if (h_reservation_slot->_expected_residual > new_size) {
      auto const residual_diff               = h_reservation_slot->_expected_residual - new_size;
      h_reservation_slot->_expected_residual = new_size;
      _total_expected_residual_bytes.fetch_sub(residual_diff, std::memory_order_relaxed);
    }
    _total_reserved_bytes.fetch_sub(reclaimed, std::memory_order_release);
  }
}

std::size_t fixed_size_host_memory_resource::shrink_reservation_to(reservation& res,
                                                                   std::size_t bytes)
{
  auto* slot = dynamic_cast<chunked_reserved_area*>(res._arena.get());
  if (slot == nullptr || slot->_mr != this) {
    throw std::invalid_argument("shrink_reservation_to needs a reservation of this host resource");
  }
  std::lock_guard lock(_reservations_mutex);
  auto& tracker = *slot->_tracker;
  std::lock_guard tracker_lock(tracker.mutex);
  // A size past the largest block multiple cannot be below the current one.
  auto const max_aligned = std::numeric_limits<std::size_t>::max() / _block_size * _block_size;
  auto const target      = static_cast<int64_t>(
    std::min(bytes > max_aligned ? max_aligned : rmm::align_up(bytes, _block_size),
             static_cast<std::size_t>(std::numeric_limits<int64_t>::max())));
  auto const old_size = slot->size();
  if (target >= old_size) { return static_cast<std::size_t>(old_size); }
  // What the reservation and the allocations under it charge together is the larger of the
  // two: bytes allocated past the end are charged as they are allocated (see credit()).
  auto const allocated  = std::max(int64_t{0}, tracker.allocated_bytes);
  auto const charged    = std::max(old_size, allocated);
  auto const charged_to = std::max(target, allocated);
  slot->_size           = target;
  if (charged > charged_to) { subtract_bytes(static_cast<std::size_t>(charged - charged_to)); }
  auto const new_size = static_cast<std::size_t>(target);
  if (slot->_expected_residual > new_size) {
    auto const residual_diff = slot->_expected_residual - new_size;
    slot->_expected_residual = new_size;
    _total_expected_residual_bytes.fetch_sub(residual_diff, std::memory_order_relaxed);
  }
  _total_reserved_bytes.fetch_sub(static_cast<std::size_t>(old_size - target),
                                  std::memory_order_release);
  return new_size;
}

void fixed_size_host_memory_resource::expand_pools_parallel(std::size_t n_pools,
                                                            std::size_t n_threads)
{
  if (n_pools == 0) { return; }
  auto& slabs                  = *_slabs;
  const std::size_t total_size = slabs.slab_bytes;
  n_threads                    = std::clamp<std::size_t>(n_threads, 1, n_pools);

  std::vector<void*> allocations(n_pools, nullptr);
  std::atomic<std::size_t> next{0};
  std::exception_ptr error;
  std::mutex error_mutex;
  // device < 0: allocate on the calling thread, whose device is already current.
  auto allocate_pools = [&](int device) {
    try {
      if (device >= 0) { CUCASCADE_CUDA_TRY(cudaSetDevice(device)); }
      for (std::size_t i; (i = next.fetch_add(1)) < n_pools;) {
        allocations[i] =
          _upstream_mr.allocate(upstream_stream(), total_size, alignof(std::max_align_t));
        if (allocations[i] == nullptr) {
          throw rmm::out_of_memory("fixed_size_host_memory_resource: upstream returned null");
        }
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
        _upstream_mr.deallocate(upstream_stream(), p, total_size, alignof(std::max_align_t));
      }
    }
    std::rethrow_exception(error);
  }
  // The index has a slot for every initial pool (max_slabs_for counts them).  Initial slabs
  // start in the pool.
  for (std::size_t i = 0; i < n_pools; ++i) {
    slabs.install(i, allocations[i]);
    std::lock_guard<detail::shard_lock> lock(slabs.index.pool().lock);
    slabs.index.add_to_pool(i);
  }
}

void fixed_size_host_memory_resource::register_reservation(chunked_reserved_area* res)
{
  std::lock_guard lock(_reservations_mutex);
  [[maybe_unused]] auto r = _active_reservations.try_emplace(res->uuid(), res->_tracker);
  assert(r.second && "insertion failed");
  _total_reserved_bytes.fetch_add(static_cast<std::size_t>(std::max<int64_t>(0, res->size())),
                                  std::memory_order_release);
  _total_expected_residual_bytes.fetch_add(res->expected_residual(), std::memory_order_relaxed);
}

void fixed_size_host_memory_resource::release_reservation(chunked_reserved_area* arena)
{
  if (!arena) return;

  std::lock_guard guard(_reservations_mutex);
  auto iter = _active_reservations.find(arena->uuid());
  if (iter == _active_reservations.end()) {
    throw std::runtime_error("reservation was not registered or already freed");
  }
  {
    auto& tracker = *iter->second;
    std::lock_guard tracker_lock(tracker.mutex);
    auto current    = std::max(int64_t{0}, tracker.allocated_bytes);
    auto arena_size = arena->size();
    auto reclaimed_bytes =
      arena_size > current ? static_cast<std::size_t>(arena_size - current) : 0UL;
    if (reclaimed_bytes != 0) { subtract_bytes(reclaimed_bytes); }
    _total_expected_residual_bytes.fetch_sub(arena->expected_residual(), std::memory_order_relaxed);
    _total_reserved_bytes.fetch_sub(static_cast<std::size_t>(std::max<int64_t>(0, arena_size)),
                                    std::memory_order_release);
    // Allocations still out now settle as unreserved (see credit()).
    tracker.arena = nullptr;
  }
  _active_reservations.erase(iter);
}

}  // namespace memory
}  // namespace cucascade
