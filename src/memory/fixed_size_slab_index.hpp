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

// Internal to fixed_size_host_memory_resource: the shard index (which slabs are mapped, which
// shard or the pool owns each of them, and which of their blocks are free) and the pointer -> slab
// lookup (slab_directory).  The locking rules and the concurrency argument are in the design
// comment at the top of src/memory/fixed_size_host_memory_resource.cpp; the comments here say
// what each operation does and which lock its caller must hold.

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace cucascade::memory::detail {

/// Mask of bits [lo, hi) of a 64-bit word, 0 <= lo <= hi <= 64, without shifting by 64.
[[nodiscard]] constexpr std::uint64_t bit_range_mask(std::size_t lo, std::size_t hi) noexcept
{
  if (hi <= lo) { return 0; }
  std::size_t const len    = hi - lo;
  std::uint64_t const ones = len >= 64 ? ~std::uint64_t{0} : ((std::uint64_t{1} << len) - 1);
  return ones << lo;  // lo < 64 here: lo < hi <= 64
}

/// Brief pause in a retry loop that waits for another thread's (bounded) step.
inline void spin_pause(std::size_t& spins) noexcept
{
  if (++spins >= 64) {
    spins = 0;
    std::this_thread::yield();
  }
}

/// A hint to the CPU that the caller is spinning (on aarch64 `isb`, which waits a little longer
/// than `yield`, a near no-op there).
inline void cpu_relax() noexcept
{
#if defined(__aarch64__)
  asm volatile("isb" ::: "memory");
#elif defined(__x86_64__)
  __builtin_ia32_pause();
#endif
}

/// Value of a thread's index before it is assigned.
inline constexpr std::size_t unassigned_thread_index = std::numeric_limits<std::size_t>::max();

/// Assign the calling thread's index (out of line: once per thread).
[[gnu::noinline]] inline std::size_t assign_thread_index(std::size_t& slot) noexcept
{
  static std::atomic<std::size_t> next{0};
  slot = next.fetch_add(1, std::memory_order_relaxed);
  return slot;
}

/**
 * @brief A small process-wide index of the calling thread, assigned round-robin on first use.
 *
 * The only per-thread state of the resource: it picks the thread's shard and directory stripe.
 * Nothing needs to happen at thread exit.  Indices are never reused, so after threads come and
 * go, live threads can share a shard while others are idle.  The variable is constant-initialized
 * (no TLS guard or dynamic initializer); it uses the default TLS model, because the library is
 * also loaded with dlopen, where initial-exec TLS can make the load fail.  In such a module the
 * first access from a thread may make glibc allocate the thread's TLS block; that is accepted.
 */
[[nodiscard]] inline std::size_t this_thread_index() noexcept
{
  static constinit thread_local std::size_t index = unassigned_thread_index;
  std::size_t const i                             = index;
  if (i != unassigned_thread_index) [[likely]] { return i; }
  return assign_thread_index(index);
}

/**
 * @brief The lock of a shard and of the pool: a lock word with an inline uncontended
 * compare-and-swap, an out-of-line bounded spin that only reads the word, then a sleep on the
 * word (a futex on Linux).
 *
 * States: 0 free, 1 held, 2 held and a thread may be sleeping (the unlock then wakes one); the
 * three-state protocol of Drepper's "Futexes Are Tricky" (mutex 2).  The spin covers the short
 * critical sections of a thread that shares the shard; a waiter that outlasts it sleeps, so real
 * contention does not burn the CPU.  The lock takes a cache line of its own, so that waiters do
 * not steal the line of the data the holder reads.
 *
 * The lock barges: a thread that finds the word free takes it, even while woken sleepers are
 * on their way, so a woken waiter can lose several times in a row (as with glibc's normal mutex).
 * The spin bounds how long a thread competes before it sleeps.
 *
 * On Linux the futex is called directly rather than through std::atomic::wait: libstdc++ keeps
 * its waiters in a small process-wide table indexed by the address, which maps every 64-byte
 * aligned word (every shard's lock and the pool's) to the same entry, so all sleepers would share
 * one cache line and an unlock would wake through it whenever anyone in the process waits on that
 * entry; GCC 16 also moves that code into the shared library.  State 2 already says whether a
 * sleeper may exist.  Elsewhere std::atomic::wait is the fallback.
 */
class alignas(64) shard_lock {
 public:
  /// Reads of the word before sleeping (chosen by measurement, see the design comment).
  static constexpr int spin_tries = 64;

  void lock() noexcept
  {
    if (!try_lock()) [[unlikely]] { lock_slow(); }
    note_owner();
  }
  [[nodiscard]] bool try_lock() noexcept
  {
    std::uint32_t expected = 0;
    bool const taken       = _state.compare_exchange_strong(
      expected, 1, std::memory_order_acquire, std::memory_order_relaxed);
    if (taken) { note_owner(); }
    return taken;
  }
  void unlock() noexcept
  {
    check_and_clear_owner();
    if (_state.exchange(0, unlock_order) == 2) [[unlikely]] { wake_one(); }
  }

 private:
  [[gnu::noinline]] void lock_slow() noexcept
  {
    for (int i = 1; i < spin_tries; ++i) {
      cpu_relax();
      if (_state.load(std::memory_order_relaxed) == 0) {
        std::uint32_t expected = 0;
        if (_state.compare_exchange_strong(
              expected, 1, std::memory_order_acquire, std::memory_order_relaxed)) {
          return;
        }
      }
    }
    // Mark the lock contended; whoever finds it free this way owns it (in state 2, so its
    // unlock wakes a sleeper that may exist).  A wait that returns early (the word is no longer
    // 2, EINTR, a spurious wake-up) just goes round again.
    while (_state.exchange(2, std::memory_order_acquire) != 0) {
      sleep_while_contended();
    }
  }

#if defined(__linux__)
  // Release is enough here: the wake decision uses the value the unlock's own swap returns, and
  // sleeper and unlocker meet only through RMWs on this one word (and the kernel's compare under
  // its bucket lock), as in glibc's lll_unlock.
  static constexpr std::memory_order unlock_order = std::memory_order_release;

  // Both keep the caller's errno: a failed FUTEX_WAIT (EAGAIN when the word changed first, EINTR)
  // is routine, and these run inside returns, which run in destructors.
  [[gnu::noinline]] void sleep_while_contended() noexcept
  {
    int const saved = errno;
    ::syscall(SYS_futex, word(), FUTEX_WAIT_PRIVATE, 2L, nullptr, nullptr, 0L);
    errno = saved;
  }
  [[gnu::noinline]] void wake_one() noexcept
  {
    int const saved = errno;
    ::syscall(SYS_futex, word(), FUTEX_WAKE_PRIVATE, 1L, nullptr, nullptr, 0L);
    errno = saved;
  }
  [[nodiscard]] std::uint32_t* word() noexcept
  {
    // The kernel compares and waits on the 32-bit word itself.
    return reinterpret_cast<std::uint32_t*>(&_state);
  }
#else
  // seq_cst: std::atomic::wait's wake decision reads a waiter count after this store (a
  // store -> load pattern), which only seq_cst orders in the C++ model.
  static constexpr std::memory_order unlock_order = std::memory_order_seq_cst;

  [[gnu::noinline]] void sleep_while_contended() noexcept
  {
    _state.wait(2, std::memory_order_relaxed);
  }
  [[gnu::noinline]] void wake_one() noexcept { _state.notify_one(); }
#endif

  static_assert(sizeof(std::atomic<std::uint32_t>) == sizeof(std::uint32_t) &&
                std::atomic<std::uint32_t>::is_always_lock_free);
  /// The lock word, first so that it is at offset 0 in every build type.
  std::atomic<std::uint32_t> _state{0};

#ifdef NDEBUG
  void note_owner() noexcept {}
  void check_and_clear_owner() noexcept {}
#else
  // Debug builds only: catch an unlock by a thread that does not hold the lock.  Written and
  // read only by the holder.
  void note_owner() noexcept { _owner = std::this_thread::get_id(); }
  void check_and_clear_owner() noexcept
  {
    assert(_owner == std::this_thread::get_id() && "shard lock released by a non-owner");
    _owner = std::thread::id{};
  }
  std::thread::id _owner{};
#endif
};

/**
 * @brief A set of slot numbers with the smallest and largest member found in O(levels).
 *
 * Level 0 has one bit per slot; a bit of level l + 1 says whether the matching word of level l is
 * non-zero.  The top level is a single word.  Plain data: the owner of the set guards it.
 */
class slot_set {
 public:
  static constexpr std::size_t npos = std::numeric_limits<std::size_t>::max();

  slot_set() = default;
  explicit slot_set(std::size_t max_slots) { init(max_slots); }

  /// Size the set for slots [0, max_slots) (allocates; construction only).
  void init(std::size_t max_slots)
  {
    std::size_t n     = std::max<std::size_t>(max_slots, 1);
    std::size_t total = 0;
    _depth            = 0;
    do {
      n                 = (n + 63) / 64;
      _offset[_depth++] = total;
      total += n;
    } while (n > 1 && _depth < max_depth);
    assert(n == 1);
    _words.assign(total, 0);
  }

  void insert(std::size_t s) noexcept
  {
    for (std::size_t l = 0; l < _depth; ++l) {
      auto& word           = _words[_offset[l] + s / 64];
      bool const was_empty = word == 0;
      word |= std::uint64_t{1} << (s % 64);
      if (!was_empty) { return; }
      s /= 64;
    }
  }

  void erase(std::size_t s) noexcept
  {
    for (std::size_t l = 0; l < _depth; ++l) {
      auto& word = _words[_offset[l] + s / 64];
      word &= ~(std::uint64_t{1} << (s % 64));
      if (word != 0) { return; }
      s /= 64;
    }
  }

  [[nodiscard]] bool contains(std::size_t s) const noexcept
  {
    return ((_words[s / 64] >> (s % 64)) & 1U) != 0;
  }
  [[nodiscard]] bool empty() const noexcept { return _words[_offset[_depth - 1]] == 0; }

  /// The smallest member, or npos.
  [[nodiscard]] std::size_t leftmost() const noexcept
  {
    if (empty()) { return npos; }
    std::size_t w = 0;
    for (std::size_t l = _depth; l-- > 0;) {
      w = w * 64 + static_cast<std::size_t>(std::countr_zero(_words[_offset[l] + w]));
    }
    return w;
  }

  /// The largest member, or npos.
  [[nodiscard]] std::size_t rightmost() const noexcept
  {
    if (empty()) { return npos; }
    std::size_t w = 0;
    for (std::size_t l = _depth; l-- > 0;) {
      w = w * 64 + 63 - static_cast<std::size_t>(std::countl_zero(_words[_offset[l] + w]));
    }
    return w;
  }

 private:
  /// Levels at most: 64^6 slots is far above any slot count.
  static constexpr std::size_t max_depth = 6;

  std::vector<std::uint64_t> _words;  ///< Level 0 first, then each level above
  std::size_t _offset[max_depth]{};   ///< Start of each level in _words
  std::size_t _depth{0};
};

/**
 * @brief The slabs of the resource, their owners and their free blocks.
 *
 * Every mapped slab is owned by exactly one shard or by the pool; @c owner(slot) says which
 * (no_owner: the slot is not mapped).  A slab's free-block bitmap and free count are plain data
 * guarded by its owner's lock.  A shard keeps the set of its slabs that have a free block (taken
 * leftmost first) and a list of its completely free slabs; the pool holds only completely free
 * slabs, in a set handed out leftmost first and released rightmost first.
 *
 * All storage is allocated by the constructor; no operation allocates or throws.  Every method
 * that is not lock-free names the lock(s) its caller must hold.
 */
class shard_index {
 public:
  static constexpr std::size_t npos         = std::numeric_limits<std::size_t>::max();
  static constexpr std::uint32_t pool_owner = 0xFFFFFFFEU;
  static constexpr std::uint32_t no_owner   = 0xFFFFFFFFU;  ///< The slot is not mapped
  static constexpr std::size_t word_bits    = 64;
  static constexpr std::size_t max_shards   = 1024;

  struct alignas(64) shard {
    shard_lock lock;
    slot_set with_free;            ///< Owned slabs with at least one free block (under lock)
    std::uint32_t free_head{nil};  ///< Completely free owned slabs (under lock)
    std::atomic<std::size_t> free_blocks{0};  ///< Written under lock, readable without
    std::atomic<std::size_t> free_slabs{0};   ///< Completely free owned slabs; same rule
    std::atomic<std::size_t> credit{0};       ///< Byte credit (the resource's; same rule)
    std::atomic<std::size_t> victim{0};       ///< Shard to steal from first (a hint)
    std::size_t peak_seen{0};  ///< The resource's peak is at least this (the resource's; lock)
  };

  struct alignas(64) pool_type {
    shard_lock lock;
    slot_set slabs;                     ///< Completely free unowned slabs (under lock)
    std::atomic<std::size_t> count{0};  ///< Written under lock, readable without
  };

  shard_index(std::size_t max_slabs, std::size_t blocks_per_slab, std::size_t shards)
    : _max_slabs(max_slabs),
      _bps(blocks_per_slab),
      _words(ceil_div(blocks_per_slab, word_bits)),
      _stride(ceil_div(_words + 2, words_per_line) * words_per_line),
      _shard_count(std::clamp<std::size_t>(shards, 1, max_shards)),
      _records(static_cast<std::uint64_t*>(
        ::operator new[](max_slabs * _stride * sizeof(std::uint64_t), std::align_val_t{64}))),
      _owner(std::make_unique<std::atomic<std::uint32_t>[]>(max_slabs)),
      _shards(std::make_unique<shard[]>(_shard_count))
  {
    assert(max_slabs > 0 && max_slabs < no_owner && blocks_per_slab > 0);
    std::fill(_records.get(), _records.get() + max_slabs * _stride, std::uint64_t{0});
    for (std::size_t s = 0; s < max_slabs; ++s) {
      _owner[s].store(no_owner, std::memory_order_relaxed);
    }
    for (std::size_t i = 0; i < _shard_count; ++i) {
      _shards[i].with_free.init(max_slabs);
    }
    _pool.slabs.init(max_slabs);
  }

  shard_index(shard_index const&)            = delete;
  shard_index& operator=(shard_index const&) = delete;

  [[nodiscard]] std::size_t max_slabs() const noexcept { return _max_slabs; }
  [[nodiscard]] std::size_t blocks_per_slab() const noexcept { return _bps; }
  [[nodiscard]] std::size_t shard_count() const noexcept { return _shard_count; }
  [[nodiscard]] shard& shard_at(std::size_t i) noexcept { return _shards[i]; }
  [[nodiscard]] shard const& shard_at(std::size_t i) const noexcept { return _shards[i]; }
  [[nodiscard]] pool_type& pool() noexcept { return _pool; }
  [[nodiscard]] pool_type const& pool() const noexcept { return _pool; }
  [[nodiscard]] std::atomic<std::uint32_t>& owner(std::size_t slot) noexcept
  {
    return _owner[slot];
  }
  [[nodiscard]] std::atomic<std::uint32_t> const& owner(std::size_t slot) const noexcept
  {
    return _owner[slot];
  }

  /// Free blocks of all shards and the pool (lock-free; exact when no call is in flight).
  [[nodiscard]] std::size_t free_blocks() const noexcept
  {
    std::size_t n = _pool.count.load(std::memory_order_relaxed) * _bps;
    for (std::size_t i = 0; i < _shard_count; ++i) {
      n += _shards[i].free_blocks.load(std::memory_order_relaxed);
    }
    return n;
  }

  /// Free blocks of @p slot.  Its owner's lock is held.
  [[nodiscard]] std::size_t slab_free_blocks(std::size_t slot) const noexcept
  {
    return static_cast<std::size_t>(record(slot)[_words]);
  }

  /// Whether @p block of @p slot is free.  Its owner's lock is held.
  [[nodiscard]] bool block_free(std::size_t slot, std::size_t block) const noexcept
  {
    return ((record(slot)[block / word_bits] >> (block % word_bits)) & 1U) != 0;
  }

  /// Make unmapped @p slot a slab whose blocks are all free; it stays unowned until
  /// add_to_shard() or add_to_pool().  Only the thread mapping the slot touches it meanwhile.
  void prepare(std::size_t slot) noexcept
  {
    assert(_owner[slot].load(std::memory_order_relaxed) == no_owner);
    std::uint64_t* const r = record(slot);
    for (std::size_t w = 0; w < _words; ++w) {
      r[w] = bit_range_mask(0, std::min(word_bits, _bps - w * word_bits));
    }
    r[_words]     = _bps;
    r[_words + 1] = links(nil, nil);
  }

  /// Give prepared or completely free, unowned @p slot to shard @p sid.  Its lock is held.
  void add_to_shard(std::size_t sid, std::size_t slot) noexcept
  {
    assert(slab_free_blocks(slot) == _bps);
    auto& sh = _shards[sid];
    _owner[slot].store(static_cast<std::uint32_t>(sid), std::memory_order_release);
    sh.with_free.insert(slot);
    link_free_slab(sh, slot);
    add(sh.free_blocks, _bps);
  }

  /// Put prepared, unowned @p slot into the pool.  The pool lock is held.
  void add_to_pool(std::size_t slot) noexcept
  {
    assert(slab_free_blocks(slot) == _bps);
    _owner[slot].store(pool_owner, std::memory_order_release);
    _pool.slabs.insert(slot);
    add(_pool.count, 1);
  }

  /**
   * @brief Take up to @p k free blocks of shard @p sid: its leftmost slab first, the lowest free
   * blocks of a slab first.  Its lock is held.
   *
   * Calls @p emit(slot, block) for every block taken.  @return The number taken
   */
  template <typename Emit>
  std::size_t take(std::size_t sid, std::size_t k, Emit&& emit) noexcept
  {
    auto& sh        = _shards[sid];
    std::size_t got = 0;
    while (got < k) {
      std::size_t const slot = sh.with_free.leftmost();
      if (slot == slot_set::npos) { break; }
      std::uint64_t* const r = record(slot);
      if (r[_words] == _bps) { unlink_free_slab(sh, slot); }
      // Lowest set bits first, one ctz per block (no popcount: aarch64 has no scalar one).
      std::size_t taken = 0;
      for (std::size_t w = 0; w < _words && got + taken < k; ++w) {
        std::uint64_t bits = r[w];
        while (bits != 0 && got + taken < k) {
          emit(slot, w * word_bits + static_cast<std::size_t>(std::countr_zero(bits)));
          bits &= bits - 1;
          ++taken;
        }
        r[w] = bits;
      }
      r[_words] -= taken;
      if (r[_words] == 0) { sh.with_free.erase(slot); }
      got += taken;
    }
    if (got != 0) { sub(sh.free_blocks, got); }
    return got;
  }

  /// Move the pool's leftmost slab to shard @p sid.  The shard's lock and the pool lock are
  /// held.  @return Whether the pool had a slab
  bool adopt_locked(std::size_t sid) noexcept
  {
    std::size_t const slot = _pool.slabs.leftmost();
    if (slot == slot_set::npos) { return false; }
    _pool.slabs.erase(slot);
    sub(_pool.count, 1);
    add_to_shard(sid, slot);
    return true;
  }

  /// adopt_locked() with the pool lock taken here.  The shard's lock is held.
  bool adopt(std::size_t sid) noexcept
  {
    std::lock_guard<shard_lock> pool_lock(_pool.lock);
    return adopt_locked(sid);
  }

  /// Move a completely free slab of shard @p from to shard @p to.  Both locks are held.
  /// @return Whether @p from had one
  bool move_free_slab(std::size_t from, std::size_t to) noexcept
  {
    auto& src              = _shards[from];
    std::size_t const slot = src.free_head;
    if (slot == nil) { return false; }
    detach_free_slab(src, slot);
    add_to_shard(to, slot);
    return true;
  }

  /// Hand completely free @p slot of shard @p sid to the pool.  The shard's lock and the pool
  /// lock are held.
  void to_pool_locked(std::size_t sid, std::size_t slot) noexcept
  {
    detach_free_slab(_shards[sid], slot);
    _owner[slot].store(pool_owner, std::memory_order_release);
    _pool.slabs.insert(slot);
    add(_pool.count, 1);
  }

  /// to_pool_locked() with the pool lock taken here.  The shard's lock is held.
  void to_pool(std::size_t sid, std::size_t slot) noexcept
  {
    std::lock_guard<shard_lock> pool_lock(_pool.lock);
    to_pool_locked(sid, slot);
  }

  /// Hand every completely free slab of shard @p sid to the pool.  The shard's lock is held.
  /// @return The number of slabs moved
  std::size_t all_free_to_pool(std::size_t sid) noexcept
  {
    auto& sh = _shards[sid];
    if (sh.free_head == nil) { return 0; }
    std::lock_guard<shard_lock> pool_lock(_pool.lock);
    std::size_t n = 0;
    while (sh.free_head != nil) {
      to_pool_locked(sid, sh.free_head);
      ++n;
    }
    return n;
  }

  /// Remove @p slot from the pool and mark it unmapped.  The pool lock is held.
  void unmap_from_pool(std::size_t slot) noexcept
  {
    assert(_owner[slot].load(std::memory_order_relaxed) == pool_owner);
    _pool.slabs.erase(slot);
    sub(_pool.count, 1);
    _owner[slot].store(no_owner, std::memory_order_release);
  }

  /// Mark @p block of @p slot free; publish_free() must follow.  The owner's lock is held.
  void mark_free(std::size_t slot, std::size_t block) noexcept
  {
    std::uint64_t& word     = record(slot)[block / word_bits];
    std::uint64_t const bit = std::uint64_t{1} << (block % word_bits);
    assert((word & bit) == 0 && "block returned twice");
    word |= bit;
  }

  /**
   * @brief Count @p n blocks that mark_free() freed in @p slot, owned by shard @p sid.  Its lock
   * is held.
   *
   * @return Whether the slab became completely free
   */
  bool publish_free(std::size_t sid, std::size_t slot, std::size_t n) noexcept
  {
    if (n == 0) { return false; }
    auto& sh                 = _shards[sid];
    std::uint64_t* const r   = record(slot);
    std::size_t const before = static_cast<std::size_t>(r[_words]);
    std::size_t const after  = before + n;
    assert(after <= _bps);
    r[_words] = after;
    if (before == 0) { sh.with_free.insert(slot); }
    add(sh.free_blocks, n);
    if (after == _bps) {
      link_free_slab(sh, slot);
      return true;
    }
    return false;
  }

 private:
  static constexpr std::uint32_t nil          = 0xFFFFFFFFU;
  static constexpr std::size_t words_per_line = 64 / sizeof(std::uint64_t);

  struct aligned_delete {
    void operator()(std::uint64_t* p) const noexcept
    {
      ::operator delete[](p, std::align_val_t{64});
    }
  };

  [[nodiscard]] static constexpr std::size_t ceil_div(std::size_t a, std::size_t b) noexcept
  {
    return a / b + (a % b != 0 ? 1 : 0);
  }
  [[nodiscard]] static constexpr std::uint64_t links(std::uint32_t prev,
                                                     std::uint32_t next) noexcept
  {
    return (std::uint64_t{prev} << 32) | next;
  }
  static void add(std::atomic<std::size_t>& a, std::size_t n) noexcept
  {
    a.store(a.load(std::memory_order_relaxed) + n, std::memory_order_relaxed);
  }
  static void sub(std::atomic<std::size_t>& a, std::size_t n) noexcept
  {
    a.store(a.load(std::memory_order_relaxed) - n, std::memory_order_relaxed);
  }

  /// Per slot, on cache lines of its own: the bitmap words, the free count, the free-list links.
  [[nodiscard]] std::uint64_t* record(std::size_t slot) noexcept
  {
    return _records.get() + slot * _stride;
  }
  [[nodiscard]] std::uint64_t const* record(std::size_t slot) const noexcept
  {
    return _records.get() + slot * _stride;
  }
  [[nodiscard]] std::uint32_t prev_of(std::size_t slot) const noexcept
  {
    return static_cast<std::uint32_t>(record(slot)[_words + 1] >> 32);
  }
  [[nodiscard]] std::uint32_t next_of(std::size_t slot) const noexcept
  {
    return static_cast<std::uint32_t>(record(slot)[_words + 1] & 0xFFFFFFFFU);
  }
  void set_links(std::size_t slot, std::uint32_t prev, std::uint32_t next) noexcept
  {
    record(slot)[_words + 1] = links(prev, next);
  }

  void link_free_slab(shard& sh, std::size_t slot) noexcept
  {
    auto const s = static_cast<std::uint32_t>(slot);
    set_links(slot, nil, sh.free_head);
    if (sh.free_head != nil) { set_links(sh.free_head, s, next_of(sh.free_head)); }
    sh.free_head = s;
    add(sh.free_slabs, 1);
  }

  void unlink_free_slab(shard& sh, std::size_t slot) noexcept
  {
    std::uint32_t const prev = prev_of(slot);
    std::uint32_t const next = next_of(slot);
    if (prev != nil) {
      set_links(prev, prev_of(prev), next);
    } else {
      sh.free_head = next;
    }
    if (next != nil) { set_links(next, prev, next_of(next)); }
    set_links(slot, nil, nil);
    sub(sh.free_slabs, 1);
  }

  /// Take completely free @p slot out of shard @p sh entirely (no owner set).
  void detach_free_slab(shard& sh, std::size_t slot) noexcept
  {
    assert(slab_free_blocks(slot) == _bps);
    unlink_free_slab(sh, slot);
    sh.with_free.erase(slot);
    sub(sh.free_blocks, _bps);
  }

  std::size_t _max_slabs;
  std::size_t _bps;
  std::size_t _words;   ///< Bitmap words per slab
  std::size_t _stride;  ///< Words per slot record (whole cache lines)
  std::size_t _shard_count;
  std::unique_ptr<std::uint64_t[], aligned_delete> _records;
  std::unique_ptr<std::atomic<std::uint32_t>[]> _owner;
  std::unique_ptr<shard[]> _shards;
  pool_type _pool;
};

/**
 * @brief Pointer -> slab lookup over slabs at arbitrary addresses, lock-free for readers.
 *
 * Two sorted tables of (base, slot); readers use the active one, the single writer (serialized
 * by the caller) rebuilds the other one and flips.  Readers announce themselves in striped
 * counters per table; the writer waits for the inactive table's readers to leave before it
 * rewrites it.  Readers never wait for the writer.
 */
class slab_directory {
 public:
  static constexpr std::size_t npos        = std::numeric_limits<std::size_t>::max();
  static constexpr std::size_t min_stripes = 16;

  struct entry {
    std::uintptr_t base;
    std::size_t slot;
  };

  /// @param stripes Reader counters per table, rounded up to a power of two of at least
  ///        min_stripes (the resource passes its shard count).
  slab_directory(std::size_t max_slabs, std::size_t slab_bytes, std::size_t stripes = min_stripes)
    : _slab_bytes(slab_bytes),
      _stripes(std::bit_ceil(std::max(stripes, min_stripes))),
      _tables{std::make_unique<entry[]>(max_slabs), std::make_unique<entry[]>(max_slabs)},
      _readers(std::make_unique<stripe[]>(2 * _stripes))
  {
  }

  [[nodiscard]] std::size_t stripe_count() const noexcept { return _stripes; }

  slab_directory(slab_directory const&)            = delete;
  slab_directory& operator=(slab_directory const&) = delete;

  /// A read section: lookups are valid until it ends.  Never waits for the writer.
  class reader {
   public:
    explicit reader(slab_directory const& d) noexcept : _d(d)
    {
      std::size_t const k = this_thread_index() & (d._stripes - 1);
      for (;;) {
        std::size_t const b = d._active.load(std::memory_order_seq_cst);
        auto& counter       = d.counter(b, k);
        counter.fetch_add(1, std::memory_order_seq_cst);
        if (d._active.load(std::memory_order_seq_cst) == b) {
          _counter = &counter;
          _table   = d._tables[b].get();
          _size    = d._sizes[b];
          return;
        }
        counter.fetch_sub(1, std::memory_order_release);
      }
    }
    ~reader() { _counter->fetch_sub(1, std::memory_order_release); }

    reader(reader const&)            = delete;
    reader& operator=(reader const&) = delete;

    /// The slot of the slab containing @p p, or npos.  A branch-free search for the last
    /// base <= @p p: returned blocks lie in slabs at random places, so a branchy search
    /// mispredicts at almost every step.
    [[nodiscard]] std::size_t find(std::uintptr_t p, std::uintptr_t& base) const noexcept
    {
      if (_size == 0 || p < _table[0].base) { return npos; }
      entry const* it = _table;  // invariant: it->base <= p
      std::size_t n   = _size;
      while (n > 1) {
        std::size_t const half = n / 2;
        it                     = it[half].base <= p ? it + half : it;
        n -= half;
      }
      if (p - it->base >= _d._slab_bytes) { return npos; }
      base = it->base;
      return it->slot;
    }

   private:
    slab_directory const& _d;
    std::atomic<std::size_t>* _counter{nullptr};
    entry const* _table{nullptr};
    std::size_t _size{0};
  };

  /**
   * @brief Writer: publish a table holding the entries of the current one whose slot satisfies
   * @p keep (the caller drops released slots), plus (base, slot).
   *
   * The caller serializes writers.  Waits for readers that may still use the inactive table.
   */
  template <typename Keep>
  void insert(std::uintptr_t base, std::size_t slot, Keep&& keep) noexcept
  {
    std::size_t const cur = _active.load(std::memory_order_relaxed);
    std::size_t const w   = 1 - cur;
    for (std::size_t k = 0; k < _stripes; ++k) {
      std::size_t spins = 0;
      while (counter(w, k).load(std::memory_order_seq_cst) != 0) {
        spin_pause(spins);
      }
    }
    entry const* src     = _tables[cur].get();
    std::size_t const sz = _sizes[cur];
    entry* dst           = _tables[w].get();
    std::size_t n        = 0;
    bool placed          = false;
    for (std::size_t i = 0; i < sz; ++i) {
      if (src[i].slot == slot || !keep(src[i].slot)) { continue; }
      if (!placed && base < src[i].base) {
        dst[n++] = entry{base, slot};
        placed   = true;
      }
      dst[n++] = src[i];
    }
    if (!placed) { dst[n++] = entry{base, slot}; }
    _sizes[w] = n;
    _active.store(w, std::memory_order_seq_cst);
  }

 private:
  struct alignas(64) stripe {
    std::atomic<std::size_t> n{0};
  };

  [[nodiscard]] std::atomic<std::size_t>& counter(std::size_t table, std::size_t k) const noexcept
  {
    return _readers[table * _stripes + k].n;
  }

  std::size_t _slab_bytes;
  std::size_t _stripes;
  std::unique_ptr<entry[]> _tables[2];
  std::size_t _sizes[2]{0, 0};
  std::atomic<std::size_t> _active{0};
  std::unique_ptr<stripe[]> _readers;  ///< 2 x _stripes, each on its own cache line
};

}  // namespace cucascade::memory::detail
