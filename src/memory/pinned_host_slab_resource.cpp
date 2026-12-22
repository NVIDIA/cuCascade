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

#include "driver_stream.hpp"

#include <cucascade/error.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/detail/private_stream.hpp>
#include <cucascade/memory/pinned_host_pool_memory_resource.hpp>
#include <cucascade/memory/pinned_host_slab_resource.hpp>
#include <cucascade/nvtx.hpp>

#include <rmm/error.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cucascade {
namespace memory {

namespace {

constexpr std::string_view slab_component = "pinned_host_slab";
constexpr std::size_t pool_alignment      = pinned_host_pool_memory_resource::pool_alignment;
constexpr std::size_t no_slot             = std::numeric_limits<std::size_t>::max();

/**
 * @brief Returns the next monotonic non-zero slab instance id.
 *
 * Id @c 0 is reserved for default-constructed null @c pinned_host_slab_resource::block_handle
 * tokens.
 *
 * @return Process-wide unique non-zero slab instance identifier.
 */
[[nodiscard]] std::uint64_t next_slab_id() noexcept
{
  static std::atomic<std::uint64_t> counter{1};
  return counter.fetch_add(1, std::memory_order_relaxed);
}

/**
 * @brief RAII counter guard that increments a waiter count on entry and decrements it on scope
 * exit.
 */
struct scoped_waiter_count {
  /**
   * @brief Increments @p count for the lifetime of this guard.
   *
   * @param count Reference to the waiter counter guarded by the caller's mutex.
   */
  explicit scoped_waiter_count(std::size_t& count) noexcept : _count{count} { ++_count; }

  /**
   * @brief Decrements the referenced waiter counter.
   */
  ~scoped_waiter_count() { --_count; }
  scoped_waiter_count(scoped_waiter_count const&)            = delete;
  scoped_waiter_count& operator=(scoped_waiter_count const&) = delete;
  scoped_waiter_count(scoped_waiter_count&&)                 = delete;
  scoped_waiter_count& operator=(scoped_waiter_count&&)      = delete;

  std::size_t& _count;
};

/**
 * @brief Dynamic bitset with 128 bits (@c 2 * @c std::uint64_t) stored inline and heap overflow
 * above 128, used to track non-full chunk slots for O(1) lowest-index-first chunk lookup.
 */
class small_bitset {
 public:
  static constexpr std::size_t inline_word_count = 2;
  static constexpr std::size_t bits_per_word     = 64;
  static constexpr std::size_t inline_bit_count  = inline_word_count * bits_per_word;

  /**
   * @brief Ensures storage for at least @p bit_count bits, zero-initializing any newly added
   * overflow words.
   *
   * @param bit_count Minimum number of addressable bits required.
   * @throw std::bad_alloc if growing @c _extra_words runs out of heap memory.
   */
  void ensure_capacity(std::size_t bit_count)
  {
    if (bit_count > inline_bit_count) {
      auto const needed_extra =
        ((bit_count - inline_bit_count) + (bits_per_word - 1)) / bits_per_word;
      if (needed_extra > _extra_words.size()) { _extra_words.resize(needed_extra, 0); }
    }
  }

  /**
   * @brief Sets bit @p bit to 1.
   *
   * @param bit Zero-based bit index within the current capacity.
   */
  void set(std::size_t bit) noexcept { word(bit / bits_per_word) |= bit_mask(bit); }

  /**
   * @brief Clears bit @p bit to 0.
   *
   * @param bit Zero-based bit index within the current capacity.
   */
  void clear(std::size_t bit) noexcept { word(bit / bits_per_word) &= ~bit_mask(bit); }

  /**
   * @brief Finds the lowest set bit index at or above @p start_bit.
   *
   * @param start_bit Zero-based bit index from which to begin scanning.
   * @return Lowest set bit index >= @p start_bit, or @c no_slot if no such bit is set.
   */
  [[nodiscard]] std::size_t find_first_set_from(std::size_t start_bit) const noexcept
  {
    auto const total = word_count();
    auto w           = start_bit / bits_per_word;
    if (w >= total) { return no_slot; }
    auto const first = word(w) & (~std::uint64_t{0} << (start_bit % bits_per_word));
    if (first != 0) {
      return (w * bits_per_word) + static_cast<std::size_t>(std::countr_zero(first));
    }
    for (++w; w < total; ++w) {
      auto const bits = word(w);
      if (bits != 0) {
        return (w * bits_per_word) + static_cast<std::size_t>(std::countr_zero(bits));
      }
    }
    return no_slot;
  }

 private:
  /**
   * @brief Computes the single-bit mask for @p bit within its 64-bit word.
   *
   * @param bit Zero-based bit index.
   * @return 64-bit mask with only bit @c (bit % bits_per_word) set.
   */
  [[nodiscard]] static constexpr std::uint64_t bit_mask(std::size_t bit) noexcept
  {
    return std::uint64_t{1} << (bit % bits_per_word);
  }

  /**
   * @brief Returns the total number of 64-bit words currently addressable.
   *
   * @return Inline plus overflow 64-bit word count.
   */
  [[nodiscard]] std::size_t word_count() const noexcept
  {
    return inline_word_count + _extra_words.size();
  }

  /**
   * @brief Returns a mutable reference to 64-bit word @p word_idx.
   *
   * @param word_idx Zero-based word index in @c [0, word_count()).
   * @return Mutable reference to the selected 64-bit word.
   */
  [[nodiscard]] std::uint64_t& word(std::size_t word_idx) noexcept
  {
    assert(word_idx < word_count());
    return (word_idx < inline_word_count) ? _inline_words[word_idx]
                                          : _extra_words[word_idx - inline_word_count];
  }

  /**
   * @brief Returns the value of 64-bit word @p word_idx.
   *
   * @param word_idx Zero-based word index in @c [0, word_count()).
   * @return Value of the selected 64-bit word.
   */
  [[nodiscard]] std::uint64_t word(std::size_t word_idx) const noexcept
  {
    assert(word_idx < word_count());
    return (word_idx < inline_word_count) ? _inline_words[word_idx]
                                          : _extra_words[word_idx - inline_word_count];
  }

  std::array<std::uint64_t, inline_word_count> _inline_words{0, 0};
  std::vector<std::uint64_t> _extra_words{};
};
static_assert(std::is_nothrow_move_constructible_v<small_bitset>);

/**
 * @brief Validated immutable geometry for one @c pinned_host_slab_resource instance.
 */
struct validated_config {
  std::size_t block_size;        ///< Fixed byte size of every block
  std::size_t blocks_per_chunk;  ///< Number of blocks carved out of each pool chunk
  std::size_t block_alignment;   ///< Power-of-two byte alignment of every block pointer
  std::size_t chunk_bytes;       ///< Usable bytes per chunk (@c block_size * @c blocks_per_chunk)
  std::size_t raw_chunk_bytes;   ///< Bytes requested from the pool per chunk including slack
};

/**
 * @brief Validates constructor arguments for @c pinned_host_slab_resource before touching CUDA.
 *
 * @param block_size Fixed byte size of every block.
 * @param options Slab chunk-size and alignment options.
 * @return Validated slab configuration including derived chunk byte sizes.
 * @throw cucascade::logic_error if any configuration invariant is violated or chunk size overflows.
 */
[[nodiscard]] validated_config validate_arguments(std::size_t block_size,
                                                  pinned_host_slab_options const& options)
{
  if (!std::has_single_bit(options.block_alignment) || options.block_alignment < pool_alignment) {
    CUCASCADE_FAIL("pinned_host_slab: block_alignment must be a power of two >= " +
                   std::to_string(pool_alignment) + ", got " +
                   std::to_string(options.block_alignment));
  }
  if (block_size == 0 || (block_size % options.block_alignment) != 0) {
    CUCASCADE_FAIL("pinned_host_slab: block_size must be a positive multiple of block_alignment=" +
                   std::to_string(options.block_alignment) + ", got " + std::to_string(block_size));
  }
  if (options.blocks_per_chunk == 0) {
    CUCASCADE_FAIL("pinned_host_slab: blocks_per_chunk must not be 0");
  }
  if (block_size > std::numeric_limits<std::size_t>::max() / options.blocks_per_chunk) {
    CUCASCADE_FAIL("pinned_host_slab: block_size=" + std::to_string(block_size) +
                   " * blocks_per_chunk=" + std::to_string(options.blocks_per_chunk) +
                   " overflows size_t");
  }
  auto const chunk_bytes     = block_size * options.blocks_per_chunk;
  auto const raw_chunk_bytes = chunk_bytes + (options.block_alignment - pool_alignment);
  return validated_config{
    .block_size       = block_size,
    .blocks_per_chunk = options.blocks_per_chunk,
    .block_alignment  = options.block_alignment,
    .chunk_bytes      = chunk_bytes,
    .raw_chunk_bytes  = raw_chunk_bytes,
  };
}

/**
 * @brief Emits a debug log summary outside the slab mutex when one or more chunks were grown.
 *
 * @param chunks_grown Number of new chunks committed during the call.
 * @param chunk_bytes Usable byte size of each chunk.
 * @param total_blocks_after Total block count across live chunks after the call.
 */
void emit_growth_log(std::size_t chunks_grown,
                     std::size_t chunk_bytes,
                     std::size_t total_blocks_after) noexcept
{
  if (chunks_grown > 0) {
    CUCASCADE_LOG_DEBUG("pinned_host_slab: grew {} chunk(s) of {} bytes (total_blocks={})",
                        chunks_grown,
                        chunk_bytes,
                        total_blocks_after);
  }
}

/**
 * @brief Formats and delivers a rejected-handle error record from a fixed stack buffer so the slab
 * itself performs zero heap allocations on @c return_blocks() diagnostic paths.
 *
 * @param rejected Number of invalid, stale, or duplicate @c block_handle tokens skipped in one @c
 * return_blocks() call.
 * @param location Source location recorded in the delivered log record.
 */
void log_rejected_return_handles(
  std::size_t rejected,
  std::source_location const location = std::source_location::current()) noexcept
{
#if CUCASCADE_MIN_LOG_LEVEL <= 4
  if (!cucascade::log::is_enabled(cucascade::log::level::error)) { return; }
  try {
    std::array<char, 256> buf{};
    auto const res = std::format_to_n(
      buf.data(),
      buf.size(),
      "pinned_host_slab: ignored {} invalid, stale, or duplicate block_handle(s) in return_blocks",
      rejected);
    auto const len = std::min(buf.size(), static_cast<std::size_t>(res.out - buf.data()));
    cucascade::log::detail::deliver(
      cucascade::log::level::error, location, std::string_view{buf.data(), len});
  } catch (...) {
  }
#else
  (void)rejected;
  (void)location;
#endif
}

}  // namespace

//===--------------------------------------------------------------------------------------===//
// pinned_host_slab_resource::impl
//===--------------------------------------------------------------------------------------===//
/**
 * @brief Shared internal implementation behind every copy of a @c pinned_host_slab_resource handle
 * and every live @c pinned_host_slab_resource::allocation.
 *
 * Owns the backing @c pinned_host_pool_memory_resource handle, the slab's @c detail::private_stream
 * for single-flight chunk growth and teardown, the chunk table, free lists, per-block generation
 * counters, and block-count telemetry guarded by @c _mutex.
 */
class pinned_host_slab_resource::impl {
 public:
  /**
   * @brief Constructs an empty slab implementation backed by @p pool with validated geometry @p
   * config.
   *
   * @param pool Backing @c pinned_host_pool_memory_resource from which chunks are allocated.
   * @param config Validated slab block size, alignment, and chunk geometry.
   * @throw cucascade::cuda_error if creating @c _private_stream fails.
   */
  impl(pinned_host_pool_memory_resource pool, validated_config const& config)
    : _slab_id{next_slab_id()},
      _config{config},
      _pool{std::move(pool)},
      _private_stream{_pool.accessing_devices().front(), slab_component}
  {
  }

  /**
   * @brief Enqueues asynchronous deallocation of every live chunk on @c _private_stream without
   * synchronizing.
   *
   * Skips pushing a CUDA context entirely if no chunk was ever committed.
   */
  ~impl() noexcept
  {
    assert(_free_blocks == _total_blocks);
    bool has_live_chunk = false;
    for (auto const& slot : _chunks) {
      if (slot.raw_ptr != nullptr) {
        has_live_chunk = true;
        break;
      }
    }
    if (!has_live_chunk) { return; }

    detail::context_scope const scope{_private_stream.context()};
    if (scope.status() != CUDA_SUCCESS) {
      detail::report_failure(scope.status());
      return;
    }
    for (auto& slot : _chunks) {
      if (slot.raw_ptr != nullptr) {
        _pool.deallocate(
          _private_stream.ref(), slot.raw_ptr, _config.raw_chunk_bytes, pool_alignment);
        slot.raw_ptr      = nullptr;
        slot.aligned_base = nullptr;
      }
    }
  }

  impl(impl const&)            = delete;
  impl& operator=(impl const&) = delete;
  impl(impl&&)                 = delete;
  impl& operator=(impl&&)      = delete;

  /**
   * @brief Returns the configured block size in bytes.
   *
   * @return Fixed byte size of every block.
   */
  [[nodiscard]] std::size_t block_size() const noexcept { return _config.block_size; }

  /**
   * @brief Returns the usable block bytes per chunk.
   *
   * @return Usable bytes per chunk (@c _config.chunk_bytes).
   */
  [[nodiscard]] std::size_t chunk_bytes() const noexcept { return _config.chunk_bytes; }

  /**
   * @brief Returns the current number of free blocks across all live chunks.
   *
   * @return Free block count.
   */
  [[nodiscard]] std::size_t free_blocks() const noexcept
  {
    std::scoped_lock const lock{_mutex};
    return _free_blocks;
  }

  /**
   * @brief Returns the total number of blocks across all live chunks.
   *
   * @return Total block count.
   */
  [[nodiscard]] std::size_t total_blocks() const noexcept
  {
    std::scoped_lock const lock{_mutex};
    return _total_blocks;
  }

  /**
   * @brief Returns the current number of checked-out blocks across all live chunks.
   *
   * @return Checked-out block count (including blocks tentatively popped by in-flight growth).
   */
  [[nodiscard]] std::size_t allocated_blocks() const noexcept
  {
    std::scoped_lock const lock{_mutex};
    return _allocated_blocks;
  }

  /**
   * @brief Returns the high-water mark of caller-held blocks across completed allocations.
   *
   * @return Peak simultaneously caller-held block count.
   */
  [[nodiscard]] std::size_t peak_allocated_blocks() const noexcept
  {
    std::scoped_lock const lock{_mutex};
    return _peak_allocated_blocks;
  }

  /**
   * @brief Allocates @c ceil(total_bytes / _config.block_size) blocks and wraps them in an RAII @c
   * allocation retaining @p self.
   *
   * @param self Shared ownership handle to @c *this retained by the returned @c allocation.
   * @param total_bytes Positive minimum usable byte capacity requested by the caller.
   * @return RAII @c allocation owning the allocated @c block_handle tokens.
   * @throw rmm::out_of_memory if the request exceeds @c _pool.max_pool_bytes() or pool growth runs
   * out of memory.
   * @throw rmm::bad_alloc if a non-OOM CUDA runtime or driver error occurs during chunk growth.
   * @throw std::bad_alloc if host vector reservation or chunk bookkeeping runs out of heap memory.
   */
  [[nodiscard]] allocation allocate_blocks_from_self(std::shared_ptr<impl> self,
                                                     std::size_t total_bytes)
  {
    auto const needed_blocks = ((total_bytes - 1) / _config.block_size) + 1;
    if (needed_blocks > _pool.max_pool_bytes() / _config.block_size) {
      throw rmm::out_of_memory{
        "pinned_host_slab: request of " + std::to_string(total_bytes) + " bytes (" +
        std::to_string(needed_blocks) +
        " blocks) exceeds max_pool_bytes=" + std::to_string(_pool.max_pool_bytes())};
    }

    std::vector<block_handle> blocks;
    blocks.reserve(needed_blocks);

    std::size_t chunks_grown       = 0;
    std::size_t total_blocks_after = 0;
    bool notify_waiters            = false;
    std::exception_ptr failure;

    {
      std::unique_lock<std::mutex> lock{_mutex};
      try {
        std::size_t remaining = needed_blocks;
        while (remaining > 0) {
          if (_lowest_non_full_slot == no_slot && _stream_busy) {
            scoped_waiter_count const waiting{_growth_waiters};
            _growth_cv.wait(lock,
                            [this] { return _lowest_non_full_slot != no_slot || !_stream_busy; });
          }
          if (_lowest_non_full_slot == no_slot) {
            grow_one_chunk(lock, notify_waiters);
            ++chunks_grown;
          }
          auto const slot_idx = _lowest_non_full_slot;
          assert(slot_idx < _chunks.size());
          auto& slot      = _chunks[slot_idx];
          auto const take = std::min(remaining, slot.free_count);
          assert(take > 0);
          for (std::size_t i = 0; i < take; ++i) {
            auto const block_idx = slot.free_indices.back();
            slot.free_indices.pop_back();
            auto& gen = slot.block_generations[block_idx];
            assert((gen & std::uint64_t{1}) == 0);
            ++gen;  // odd generation indicates checked-out block owned by this handle
            blocks.push_back(block_handle{
              slot.aligned_base + (block_idx * _config.block_size), _slab_id, slot_idx, gen});
          }
          slot.free_count -= take;
          _free_blocks -= take;
          _allocated_blocks += take;
          remaining -= take;
          if (slot.free_count == 0) { clear_non_full_bit_and_advance_unlocked(slot_idx); }
        }
        _committed_allocated_blocks += needed_blocks;
        _peak_allocated_blocks = std::max(_peak_allocated_blocks, _committed_allocated_blocks);
        total_blocks_after     = _total_blocks;
        notify_waiters         = notify_waiters || (_growth_waiters > 0 && _free_blocks > 0);
      } catch (...) {
        assert(lock.owns_lock());
        [[maybe_unused]] auto const rolled_back = return_blocks_unlocked(blocks);
        assert(rolled_back == blocks.size());
        total_blocks_after = _total_blocks;
        notify_waiters     = notify_waiters || (_growth_waiters > 0);
        failure            = std::current_exception();
      }
    }

    if (notify_waiters) { _growth_cv.notify_all(); }

    if (failure) {
      emit_growth_log(chunks_grown, _config.chunk_bytes, total_blocks_after);
      std::rethrow_exception(failure);
    }

    allocation result{std::move(self), _config.block_size, std::move(blocks)};
    emit_growth_log(chunks_grown, _config.chunk_bytes, total_blocks_after);
    return result;
  }

  /**
   * @brief Returns @p blocks owned by a caller or @c allocation back to this slab and wakes any
   * threads waiting on chunk growth.
   *
   * Invalid, foreign, stale, or duplicate handles assert in debug builds and are skipped and logged
   * after releasing @c _mutex in release builds.
   *
   * @param blocks View of @c block_handle tokens to return.
   */
  void return_blocks_from_owner(std::span<block_handle const> blocks) noexcept
  {
    if (blocks.empty()) { return; }
    std::size_t accepted = 0;
    std::size_t rejected = 0;
    bool notify_waiters  = false;
    {
      std::scoped_lock const lock{_mutex};
      accepted = return_blocks_unlocked(blocks);
      rejected = blocks.size() - accepted;
      assert(_committed_allocated_blocks >= accepted);
      _committed_allocated_blocks -= accepted;
      notify_waiters = (_growth_waiters > 0 && accepted > 0);
    }
    if (notify_waiters) { _growth_cv.notify_all(); }
    if (rejected > 0) [[unlikely]] { log_rejected_return_handles(rejected); }
  }

 private:
  /**
   * @brief Bookkeeping for one chunk slot in @c _chunks.
   */
  struct chunk_slot {
    void* raw_ptr{nullptr};  ///< The exact unadjusted pointer returned by @c _pool.allocate()
    std::byte* aligned_base{nullptr};  ///< The aligned base pointer of the chunk
    std::size_t free_count{0};         ///< The number of free blocks in the chunk
    std::vector<std::size_t>
      free_indices{};  ///< The indices of the free blocks in the chunk in LIFO order
    std::vector<std::uint64_t>
      block_generations{};  ///< Per-block generation counter: even = free, odd = currently owned
  };
  static_assert(std::is_nothrow_move_constructible_v<chunk_slot>);

  /**
   * @brief Ensures an uncommitted @c chunk_slot with pre-sized bookkeeping is ready before dropping
   * @c _mutex for chunk growth.
   *
   * Must be called with @c _mutex held.
   *
   * @return Index of the prepared uncommitted slot in @c _chunks.
   * @throw std::bad_alloc if resizing @c _non_full_chunks, @c _chunks, or slot bookkeeping fails.
   */
  [[nodiscard]] std::size_t prepare_chunk_slot_unlocked()
  {
    // Growth is single-flight and committed chunks are never removed here, so at most the trailing
    // slot can be uncommitted (left behind after a failed pool growth). Reuse it in O(1) or append.
    if (!_chunks.empty() && _chunks.back().raw_ptr == nullptr) {
      auto const slot_idx = _chunks.size() - 1;
      assert(_chunks[slot_idx].free_indices.capacity() >= _config.blocks_per_chunk);
      assert(_chunks[slot_idx].block_generations.size() == _config.blocks_per_chunk);
      return slot_idx;
    }

    auto const slot_idx = _chunks.size();
    _non_full_chunks.ensure_capacity(slot_idx + 1);

    chunk_slot prepared;
    prepared.free_indices.reserve(_config.blocks_per_chunk);
    prepared.block_generations.assign(_config.blocks_per_chunk, 0);
    _chunks.push_back(std::move(prepared));
    return slot_idx;
  }

  /**
   * @brief Performs best-effort rollback of a failed chunk allocation on @c _private_stream.
   *
   * Matches @c pinned_host_pool_memory_resource_impl::allocate_sync: if the stream or context is
   * already faulted, a second @c cudaStreamSynchronize fails for the same reason, so secondary
   * errors are cleared rather than asserted in debug builds before the caller receives @c
   * rmm::bad_alloc.
   *
   * @param raw_ptr Unadjusted chunk pointer previously returned by @c _pool.allocate().
   */
  void rollback_raw_chunk_on_private_stream(void* raw_ptr) noexcept
  {
    _pool.deallocate(_private_stream.ref(), raw_ptr, _config.raw_chunk_bytes, pool_alignment);
    (void)cudaStreamSynchronize(_private_stream.get());
    (void)cudaGetLastError();
  }

  /**
   * @brief Allocates and synchronizes one raw chunk from @c _pool on @c _private_stream without
   * holding @c _mutex.
   *
   * Pushes @c _private_stream.context() and restores the calling thread's previous CUDA context
   * before returning.
   *
   * @return Synchronized unadjusted chunk pointer returned by @c _pool.allocate().
   * @throw rmm::out_of_memory if @c _pool or host pinned memory is exhausted.
   * @throw rmm::bad_alloc if context switching, stream synchronization, or context restoration
   * fails.
   */
  [[nodiscard]] void* allocate_raw_chunk_from_pool()
  {
    detail::context_scope scope{_private_stream.context()};
    if (auto const status = scope.status(); status != CUDA_SUCCESS) {
      throw rmm::bad_alloc{
        detail::failure_message(slab_component,
                                "switch to the private stream's context for chunk allocation of " +
                                  std::to_string(_config.raw_chunk_bytes) + " bytes",
                                detail::describe(status))};
    }

    void* const raw_ptr =
      _pool.allocate(_private_stream.ref(), _config.raw_chunk_bytes, pool_alignment);
    if (auto const status = cudaStreamSynchronize(_private_stream.get()); status != cudaSuccess) {
      rollback_raw_chunk_on_private_stream(raw_ptr);
      detail::throw_allocation_failure(
        slab_component, status, "chunk allocation", _config.raw_chunk_bytes);
    }

    if (auto const status = scope.restore(); status != CUDA_SUCCESS) {
      // Re-enter the private stream's context for best-effort rollback so a runtime free cannot
      // lazily create a context on device 0 when the thread was left without a current context.
      detail::context_scope const rollback_scope{_private_stream.context()};
      if (rollback_scope.status() == CUDA_SUCCESS) {
        rollback_raw_chunk_on_private_stream(raw_ptr);
      }
      throw rmm::bad_alloc{
        detail::failure_message(slab_component,
                                "restore the calling thread's context after chunk allocation of " +
                                  std::to_string(_config.raw_chunk_bytes) + " bytes",
                                detail::describe(status))};
    }
    return raw_ptr;
  }

  /**
   * @brief Publishes a synchronized raw chunk into prepared slot @p slot_idx and populates its
   * LIFO free list without allocating on the heap.
   *
   * Must be called with @c _mutex held.
   *
   * @param slot_idx Index in @c _chunks previously prepared by @c prepare_chunk_slot_unlocked().
   * @param raw_ptr Synchronized unadjusted chunk pointer returned by @c
   * allocate_raw_chunk_from_pool().
   */
  void commit_chunk_slot_unlocked(std::size_t slot_idx, void* raw_ptr) noexcept
  {
    void* base        = raw_ptr;
    std::size_t space = _config.raw_chunk_bytes;
    [[maybe_unused]] void* const aligned =
      std::align(_config.block_alignment, _config.chunk_bytes, base, space);
    assert(aligned != nullptr);

    auto& slot = _chunks[slot_idx];
    slot.free_indices.clear();
    for (std::size_t i = _config.blocks_per_chunk; i > 0; --i) {
      slot.free_indices.push_back(i - 1);
    }
    assert(slot.block_generations.size() == _config.blocks_per_chunk);
    assert(std::ranges::all_of(slot.block_generations, [](std::uint64_t g) noexcept {
      return (g & std::uint64_t{1}) == 0;
    }));
    slot.raw_ptr      = raw_ptr;
    slot.aligned_base = static_cast<std::byte*>(base);
    slot.free_count   = _config.blocks_per_chunk;

    _non_full_chunks.set(slot_idx);
    _lowest_non_full_slot = std::min(_lowest_non_full_slot, slot_idx);
    _total_blocks += _config.blocks_per_chunk;
    _free_blocks += _config.blocks_per_chunk;
  }

  /**
   * @brief Grows the slab by one chunk under single-flight serialization on @c _private_stream,
   * releasing @p lock across the backing pool allocation and stream synchronization.
   *
   * Always reacquires @p lock before returning or rethrowing.
   *
   * @param[in,out] lock Unique lock on @c _mutex held on entry and re-held on exit.
   * @param[in,out] notify_waiters Set to @c true if waiting allocators should be notified after
   * unlocking @c _mutex.
   * @throw rmm::out_of_memory if the backing pool or host pinned memory is exhausted.
   * @throw rmm::bad_alloc if a non-OOM CUDA runtime or driver error occurs during chunk growth.
   * @throw std::bad_alloc if preparing host chunk bookkeeping fails.
   */
  void grow_one_chunk(std::unique_lock<std::mutex>& lock, bool& notify_waiters)
  {
    assert(lock.owns_lock());
    assert(!_stream_busy);
    auto const slot_idx = prepare_chunk_slot_unlocked();
    _stream_busy        = true;
    lock.unlock();

    void* raw_ptr = nullptr;
    try {
      raw_ptr = allocate_raw_chunk_from_pool();
    } catch (...) {
      lock.lock();
      _stream_busy   = false;
      notify_waiters = notify_waiters || (_growth_waiters > 0);
      throw;
    }

    lock.lock();
    _stream_busy = false;
    commit_chunk_slot_unlocked(slot_idx, raw_ptr);
    notify_waiters = notify_waiters || (_growth_waiters > 0);
  }

  /**
   * @brief Clears the non-full bit for @p slot_idx and advances @c _lowest_non_full_slot when
   * needed.
   *
   * Must be called with @c _mutex held.
   *
   * @param slot_idx Chunk slot index whose free block count just reached zero.
   */
  void clear_non_full_bit_and_advance_unlocked(std::size_t slot_idx) noexcept
  {
    _non_full_chunks.clear(slot_idx);
    if (_lowest_non_full_slot == slot_idx) {
      _lowest_non_full_slot = _non_full_chunks.find_first_set_from(slot_idx);
    }
  }

  /**
   * @brief Validates each handle in @p blocks against slab id, chunk bounds, block alignment, and
   * per-block generation, returning every valid block to its chunk's LIFO free list without heap
   * allocation.
   *
   * Must be called with @c _mutex held.
   *
   * @param blocks View of @c block_handle tokens to validate and return.
   * @return Number of valid handles accepted and returned to free lists.
   */
  [[nodiscard]] std::size_t return_blocks_unlocked(std::span<block_handle const> blocks) noexcept
  {
    std::size_t accepted = 0;
    for (block_handle const& h : blocks) {
      assert(h._data != nullptr && "pinned_host_slab: cannot return a null block_handle");
      if (h._data == nullptr) [[unlikely]] { continue; }

      assert(h._slab_id == _slab_id &&
             "pinned_host_slab: block_handle belongs to a different slab instance");
      if (h._slab_id != _slab_id) [[unlikely]] { continue; }

      assert(h._slot < _chunks.size() &&
             "pinned_host_slab: block_handle slot out of range for this slab");
      if (h._slot >= _chunks.size()) [[unlikely]] { continue; }

      auto& chunk = _chunks[h._slot];
      assert(chunk.aligned_base != nullptr &&
             "pinned_host_slab: block_handle refers to an inactive chunk slot");
      if (chunk.aligned_base == nullptr) [[unlikely]] { continue; }

      auto const base_addr = reinterpret_cast<std::uintptr_t>(chunk.aligned_base);
      auto const ptr_addr  = reinterpret_cast<std::uintptr_t>(h._data);
      assert(ptr_addr >= base_addr && "pinned_host_slab: block_handle pointer precedes chunk base");
      if (ptr_addr < base_addr) [[unlikely]] { continue; }

      auto const offset = static_cast<std::size_t>(ptr_addr - base_addr);
      assert(offset < _config.chunk_bytes &&
             "pinned_host_slab: block_handle pointer exceeds chunk bounds");
      assert((offset % _config.block_size) == 0 &&
             "pinned_host_slab: block_handle pointer is not aligned to block_size");
      if (offset >= _config.chunk_bytes || (offset % _config.block_size) != 0) [[unlikely]] {
        continue;
      }

      auto const idx           = offset / _config.block_size;
      auto& gen                = chunk.block_generations[idx];
      bool const is_live_owner = ((gen & std::uint64_t{1}) != 0) && (gen == h._generation);
      assert(is_live_owner &&
             "pinned_host_slab: block_handle returned more than once, stale, or never allocated");
      if (!is_live_owner) [[unlikely]] { continue; }
      ++gen;  // advance to even generation so stale copies cannot match future owners

      assert(chunk.free_count < _config.blocks_per_chunk);
      assert(chunk.free_indices.size() < chunk.free_indices.capacity());
      chunk.free_indices.push_back(idx);
      if (chunk.free_count++ == 0) {
        _non_full_chunks.set(h._slot);
        _lowest_non_full_slot = std::min(_lowest_non_full_slot, h._slot);
      }
      ++_free_blocks;
      assert(_allocated_blocks > 0);
      --_allocated_blocks;
      ++accepted;
    }
    return accepted;
  }

  std::uint64_t const _slab_id;
  validated_config const _config;

  /// @c _pool is declared before @c _private_stream so @c _private_stream is destroyed before @c
  /// _pool.
  pinned_host_pool_memory_resource _pool;
  detail::private_stream const _private_stream;

  mutable std::mutex _mutex;
  std::condition_variable _growth_cv;
  bool _stream_busy{false};        ///< True while a thread is growing a chunk on _private_stream
  std::size_t _growth_waiters{0};  ///< Number of threads waiting on _growth_cv
  std::vector<chunk_slot> _chunks;
  small_bitset _non_full_chunks;  ///< Bitmap: 1 iff the chunk is live and has free blocks
  std::size_t _lowest_non_full_slot{no_slot};  ///< Index of the lowest live chunk with free blocks
  std::size_t _total_blocks{0};
  std::size_t _free_blocks{0};
  std::size_t _allocated_blocks{
    0};  ///< Blocks popped off free lists (including tentative blocks of an in-flight multi-chunk
         ///< @c allocate_blocks call while @c _mutex is unlocked for chunk growth), preserving @c
         ///< _total_blocks == _free_blocks + _allocated_blocks.
  std::size_t _committed_allocated_blocks{
    0};  ///< Blocks owned by completed @c allocate_blocks calls; updated only on commit and caller
         ///< return so a failed multi-chunk growth never inflates @c _peak_allocated_blocks.
  std::size_t _peak_allocated_blocks{0};
};

//===--------------------------------------------------------------------------------------===//
// pinned_host_slab_resource::allocation
//===--------------------------------------------------------------------------------------===//
pinned_host_slab_resource::allocation::allocation(std::shared_ptr<impl> slab,
                                                  std::size_t block_size,
                                                  std::vector<block_handle> blocks) noexcept
  : _slab{std::move(slab)}, _block_size{block_size}, _blocks{std::move(blocks)}
{
}

pinned_host_slab_resource::allocation::~allocation() noexcept
{
  if (!_blocks.empty()) {
    assert(_slab != nullptr);
    _slab->return_blocks_from_owner(_blocks);
  }
}

pinned_host_slab_resource::allocation::allocation(allocation&& other) noexcept
  : _slab{std::move(other._slab)},
    _block_size{std::exchange(other._block_size, 0)},
    _blocks{std::move(other._blocks)}
{
  other._slab.reset();
  other._blocks.clear();
}

pinned_host_slab_resource::allocation& pinned_host_slab_resource::allocation::operator=(
  allocation&& other) noexcept
{
  if (this != &other) {
    if (!_blocks.empty()) {
      assert(_slab != nullptr);
      _slab->return_blocks_from_owner(_blocks);
    }
    _slab       = std::move(other._slab);
    _block_size = std::exchange(other._block_size, 0);
    _blocks     = std::move(other._blocks);
    other._slab.reset();
    other._blocks.clear();
  }
  return *this;
}

std::span<std::byte> pinned_host_slab_resource::allocation::operator[](
  std::size_t index) const noexcept
{
  assert(index < _blocks.size());
  return std::span<std::byte>{_blocks[index].data(), _block_size};
}

std::span<std::byte> pinned_host_slab_resource::allocation::at(std::size_t index) const
{
  if (index >= _blocks.size()) {
    throw std::out_of_range{"pinned_host_slab: block index " + std::to_string(index) +
                            " out of range for allocation of size " +
                            std::to_string(_blocks.size())};
  }
  return std::span<std::byte>{_blocks[index].data(), _block_size};
}

std::vector<pinned_host_slab_resource::block_handle>
pinned_host_slab_resource::allocation::release_blocks() noexcept
{
  return std::exchange(_blocks, {});
}

//===--------------------------------------------------------------------------------------===//
// pinned_host_slab_resource
//===--------------------------------------------------------------------------------------===//

pinned_host_slab_resource::pinned_host_slab_resource(pinned_host_pool_memory_resource pool,
                                                     std::size_t block_size,
                                                     pinned_host_slab_options const& options)
  : _impl{[&] {
      nvtx3::scoped_range_in<libcucascade_domain> const range{"pinned_host_slab_resource"};
      auto const config = validate_arguments(block_size, options);
      return std::make_shared<impl>(std::move(pool), config);
    }()}
{
}

pinned_host_slab_resource::allocation pinned_host_slab_resource::allocate_blocks(
  std::size_t total_bytes)
{
  CUCASCADE_FUNC_RANGE();
  if (total_bytes == 0) { return allocation{_impl, _impl->block_size(), {}}; }
  return _impl->allocate_blocks_from_self(_impl, total_bytes);
}

void pinned_host_slab_resource::return_blocks(std::span<block_handle const> blocks) noexcept
{
  CUCASCADE_FUNC_RANGE();
  if (blocks.empty()) { return; }
  _impl->return_blocks_from_owner(blocks);
}

std::size_t pinned_host_slab_resource::block_size() const noexcept { return _impl->block_size(); }

std::size_t pinned_host_slab_resource::chunk_bytes() const noexcept { return _impl->chunk_bytes(); }

std::size_t pinned_host_slab_resource::free_blocks() const noexcept { return _impl->free_blocks(); }

std::size_t pinned_host_slab_resource::total_blocks() const noexcept
{
  return _impl->total_blocks();
}

std::size_t pinned_host_slab_resource::allocated_blocks() const noexcept
{
  return _impl->allocated_blocks();
}

std::size_t pinned_host_slab_resource::peak_allocated_blocks() const noexcept
{
  return _impl->peak_allocated_blocks();
}

}  // namespace memory
}  // namespace cucascade
