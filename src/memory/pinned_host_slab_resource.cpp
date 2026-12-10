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
#include <cucascade/memory/detail/pinned_host_pool_memory_resource_impl.hpp>
#include <cucascade/memory/pinned_host_pool_memory_resource.hpp>
#include <cucascade/memory/pinned_host_slab_resource.hpp>
#include <cucascade/nvtx.hpp>

#include <rmm/error.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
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

struct validated_config {
  std::size_t block_size;
  std::size_t blocks_per_chunk;
  std::size_t block_alignment;
  std::size_t chunk_bytes;
  std::size_t raw_chunk_bytes;
};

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

void emit_release_log(std::size_t chunks_released,
                      std::size_t chunk_bytes,
                      std::size_t total_blocks_after) noexcept
{
  if (chunks_released > 0) {
    CUCASCADE_LOG_DEBUG("pinned_host_slab: released {} chunk(s) of {} bytes (total_blocks={})",
                        chunks_released,
                        chunk_bytes,
                        total_blocks_after);
  }
}

}  // namespace

//===--------------------------------------------------------------------------------------===//
// pinned_host_slab_resource::impl
//===--------------------------------------------------------------------------------------===//
class pinned_host_slab_resource::impl {
 public:
  impl(pinned_host_pool_memory_resource pool, validated_config const& config)
    : _block_size{config.block_size},
      _blocks_per_chunk{config.blocks_per_chunk},
      _block_alignment{config.block_alignment},
      _chunk_bytes{config.chunk_bytes},
      _raw_chunk_bytes{config.raw_chunk_bytes},
      _pool{std::move(pool)},
      _private_stream{_pool.accessing_devices().front(), slab_component}
  {
  }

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
        _pool.deallocate(_private_stream.ref(), slot.raw_ptr, _raw_chunk_bytes, pool_alignment);
        slot.raw_ptr      = nullptr;
        slot.aligned_base = nullptr;
      }
    }
  }

  impl(impl const&)            = delete;
  impl& operator=(impl const&) = delete;
  impl(impl&&)                 = delete;
  impl& operator=(impl&&)      = delete;

  [[nodiscard]] std::size_t block_size() const noexcept { return _block_size; }
  [[nodiscard]] std::size_t chunk_bytes() const noexcept { return _chunk_bytes; }

  [[nodiscard]] std::size_t free_blocks() const noexcept
  {
    std::scoped_lock const lock{_mutex};
    return _free_blocks;
  }

  [[nodiscard]] std::size_t total_blocks() const noexcept
  {
    std::scoped_lock const lock{_mutex};
    return _total_blocks;
  }

  [[nodiscard]] std::size_t allocated_blocks() const noexcept
  {
    std::scoped_lock const lock{_mutex};
    return _allocated_blocks;
  }

  [[nodiscard]] std::size_t peak_allocated_blocks() const noexcept
  {
    std::scoped_lock const lock{_mutex};
    return _peak_allocated_blocks;
  }

  [[nodiscard]] allocation allocate_blocks_from_self(std::shared_ptr<impl> self,
                                                     std::size_t total_bytes)
  {
    auto const needed_blocks = ((total_bytes - 1) / _block_size) + 1;
    if (needed_blocks > _pool.max_pool_bytes() / _block_size) {
      throw rmm::out_of_memory{
        "pinned_host_slab: request of " + std::to_string(total_bytes) + " bytes (" +
        std::to_string(needed_blocks) +
        " blocks) exceeds max_pool_bytes=" + std::to_string(_pool.max_pool_bytes())};
    }

    std::vector<block_handle> blocks;
    blocks.reserve(needed_blocks);

    std::size_t chunks_grown       = 0;
    std::size_t total_blocks_after = 0;
    std::exception_ptr failure;

    {
      std::scoped_lock const lock{_mutex};
      try {
        std::size_t remaining = needed_blocks;
        while (remaining > 0) {
          if (_lowest_non_full_slot == no_slot) {
            grow_one_chunk_unlocked();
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
            blocks.push_back(block_handle{slot.aligned_base + (block_idx * _block_size), slot_idx});
          }
          slot.free_count -= take;
          _free_blocks -= take;
          _allocated_blocks += take;
          remaining -= take;
          if (slot.free_count == 0) { clear_non_full_bit_and_advance_unlocked(slot_idx); }
        }
        _peak_allocated_blocks = std::max(_peak_allocated_blocks, _allocated_blocks);
        total_blocks_after     = _total_blocks;
      } catch (...) {
        return_blocks_unlocked(blocks);
        total_blocks_after = _total_blocks;
        if (chunks_grown == 0) { throw; }
        failure = std::current_exception();
      }
    }

    if (failure) {
      emit_growth_log(chunks_grown, _chunk_bytes, total_blocks_after);
      std::rethrow_exception(failure);
    }

    allocation result{std::move(self), _block_size, std::move(blocks)};
    emit_growth_log(chunks_grown, _chunk_bytes, total_blocks_after);
    return result;
  }

  void return_blocks_from_owner(std::span<block_handle const> blocks) noexcept
  {
    if (blocks.empty()) { return; }
    std::scoped_lock const lock{_mutex};
    return_blocks_unlocked(blocks);
  }

  std::size_t release_free_chunks()
  {
    constexpr std::string_view operation = "releasing free chunks";
    auto const chunk_bytes               = _chunk_bytes;
    std::size_t chunks_released          = 0;
    std::size_t total_blocks_after       = 0;
    std::exception_ptr failure;

    {
      std::scoped_lock const lock{_mutex};
      if (_free_blocks < _blocks_per_chunk) { return 0; }

      std::size_t first_idx = 0;
      while (first_idx < _chunks.size() && !is_chunk_fully_free(_chunks[first_idx])) {
        ++first_idx;
      }
      if (first_idx == _chunks.size()) { return 0; }

      try {
        auto const stream_status =
          detail::in_context(_private_stream.context(), slab_component, operation, [&] {
            cudaError_t first_error = cudaSuccess;
            for (std::size_t slot_idx = first_idx; slot_idx < _chunks.size(); ++slot_idx) {
              auto& slot = _chunks[slot_idx];
              if (!is_chunk_fully_free(slot)) { continue; }
              assert(slot.free_indices.size() == _blocks_per_chunk);
              auto const free_status = _pool.get().try_deallocate(
                _private_stream.ref(), slot.raw_ptr, _raw_chunk_bytes, pool_alignment);
              if (free_status != cudaSuccess) {
                (void)cudaGetLastError();
                first_error = free_status;
                break;
              }
              slot.raw_ptr      = nullptr;
              slot.aligned_base = nullptr;
              slot.free_count   = 0;
              slot.free_indices.clear();
              clear_non_full_bit_unlocked(slot_idx);
              _total_blocks -= _blocks_per_chunk;
              _free_blocks -= _blocks_per_chunk;
              ++chunks_released;
            }

            if (chunks_released > 0) {
              _lowest_non_full_slot = find_non_full_slot_from_word_unlocked(0);
              total_blocks_after    = _total_blocks;
              if (auto const sync_status = cudaStreamSynchronize(_private_stream.get());
                  sync_status != cudaSuccess) {
                (void)cudaGetLastError();
                if (first_error == cudaSuccess) { first_error = sync_status; }
              }
            }
            return first_error;
          });
        if (stream_status != cudaSuccess) {
          detail::throw_cuda_error(slab_component, stream_status, operation);
        }
      } catch (...) {
        if (chunks_released == 0) { throw; }
        failure = std::current_exception();
      }
    }

    auto const released_bytes = chunks_released * chunk_bytes;
    emit_release_log(chunks_released, chunk_bytes, total_blocks_after);
    if (failure) { std::rethrow_exception(failure); }
    return released_bytes;
  }

 private:
  struct chunk_slot {
    void* raw_ptr{nullptr};  ///< The exact unadjusted pointer returned by @c _pool.allocate()
    std::byte* aligned_base{nullptr};  ///< The aligned base pointer of the chunk
    std::size_t free_count{0};         ///< The number of free blocks in the chunk
    std::vector<std::size_t>
      free_indices{};  ///< The indices of the free blocks in the chunk in LIFO order
  };
  static_assert(std::is_nothrow_move_constructible_v<chunk_slot>);

  void grow_one_chunk_unlocked()
  {
    std::size_t slot_idx = 0;
    while (slot_idx < _chunks.size() && _chunks[slot_idx].raw_ptr != nullptr) {
      ++slot_idx;
    }

    auto const word_idx = slot_idx / 64;
    if (word_idx >= _non_full_words.size()) { _non_full_words.resize(word_idx + 1, 0); }

    if (slot_idx == _chunks.size()) {
      chunk_slot prepared;
      prepared.free_indices.reserve(_blocks_per_chunk);
      _chunks.push_back(std::move(prepared));
    } else {
      _chunks[slot_idx].free_indices.reserve(_blocks_per_chunk);
    }

    detail::context_scope scope{_private_stream.context()};
    if (auto const status = scope.status(); status != CUDA_SUCCESS) {
      throw rmm::bad_alloc{
        detail::failure_message(slab_component,
                                "switch to the private stream's context for chunk allocation of " +
                                  std::to_string(_raw_chunk_bytes) + " bytes",
                                detail::describe(status))};
    }

    void* const raw_ptr = _pool.allocate(_private_stream.ref(), _raw_chunk_bytes, pool_alignment);
    if (auto const status = cudaStreamSynchronize(_private_stream.get()); status != cudaSuccess) {
      _pool.deallocate(_private_stream.ref(), raw_ptr, _raw_chunk_bytes, pool_alignment);
      (void)cudaStreamSynchronize(_private_stream.get());
      (void)cudaGetLastError();
      detail::throw_allocation_failure(
        slab_component,
        status,
        "chunk allocation of " + std::to_string(_raw_chunk_bytes) + " bytes");
    }

    if (auto const status = scope.restore(); status != CUDA_SUCCESS) {
      // Re-enter the private stream's context for best-effort rollback so a runtime free cannot
      // lazily create a context on device 0 when the thread was left without a current context.
      detail::context_scope const rollback_scope{_private_stream.context()};
      if (rollback_scope.status() == CUDA_SUCCESS) {
        _pool.deallocate(_private_stream.ref(), raw_ptr, _raw_chunk_bytes, pool_alignment);
        (void)cudaStreamSynchronize(_private_stream.get());
        (void)cudaGetLastError();
      }
      throw rmm::bad_alloc{
        detail::failure_message(slab_component,
                                "restore the calling thread's context after chunk allocation of " +
                                  std::to_string(_raw_chunk_bytes) + " bytes",
                                detail::describe(status))};
    }

    void* base                           = raw_ptr;
    std::size_t space                    = _raw_chunk_bytes;
    [[maybe_unused]] void* const aligned = std::align(_block_alignment, _chunk_bytes, base, space);
    assert(aligned != nullptr);

    auto& slot = _chunks[slot_idx];
    slot.free_indices.clear();
    for (std::size_t i = _blocks_per_chunk; i > 0; --i) {
      slot.free_indices.push_back(i - 1);
    }
    slot.raw_ptr      = raw_ptr;
    slot.aligned_base = static_cast<std::byte*>(base);
    slot.free_count   = _blocks_per_chunk;

    _non_full_words[word_idx] |= (std::uint64_t{1} << (slot_idx % 64));
    _lowest_non_full_slot = std::min(_lowest_non_full_slot, slot_idx);
    _total_blocks += _blocks_per_chunk;
    _free_blocks += _blocks_per_chunk;
  }

  [[nodiscard]] bool is_chunk_fully_free(chunk_slot const& slot) const noexcept
  {
    return slot.raw_ptr != nullptr && slot.free_count == _blocks_per_chunk;
  }

  void clear_non_full_bit_unlocked(std::size_t slot_idx) noexcept
  {
    _non_full_words[slot_idx / 64] &= ~(std::uint64_t{1} << (slot_idx % 64));
  }

  [[nodiscard]] std::size_t find_non_full_slot_from_word_unlocked(
    std::size_t start_word) const noexcept
  {
    for (std::size_t w = start_word; w < _non_full_words.size(); ++w) {
      auto const word = _non_full_words[w];
      if (word != 0) { return (w * 64) + static_cast<std::size_t>(std::countr_zero(word)); }
    }
    return no_slot;
  }

  void clear_non_full_bit_and_advance_unlocked(std::size_t slot_idx) noexcept
  {
    clear_non_full_bit_unlocked(slot_idx);
    if (_lowest_non_full_slot == slot_idx) {
      _lowest_non_full_slot = find_non_full_slot_from_word_unlocked(slot_idx / 64);
    }
  }

  void return_blocks_unlocked(std::span<block_handle const> blocks) noexcept
  {
    for (block_handle const& h : blocks) {
      assert(h._slot < _chunks.size());
      auto& chunk = _chunks[h._slot];
      assert(chunk.aligned_base != nullptr);
      assert(h._data != nullptr);
      auto const base_addr = reinterpret_cast<std::uintptr_t>(chunk.aligned_base);
      auto const ptr_addr  = reinterpret_cast<std::uintptr_t>(h._data);
      assert(ptr_addr >= base_addr);
      assert(ptr_addr - base_addr < _chunk_bytes);
      assert((ptr_addr - base_addr) % _block_size == 0);
      assert(chunk.free_count < _blocks_per_chunk);

      auto const idx = static_cast<std::size_t>(ptr_addr - base_addr) / _block_size;
      assert(chunk.free_indices.size() < chunk.free_indices.capacity());
      chunk.free_indices.push_back(idx);
      if (chunk.free_count++ == 0) {
        _non_full_words[h._slot / 64] |= (std::uint64_t{1} << (h._slot % 64));
        _lowest_non_full_slot = std::min(_lowest_non_full_slot, h._slot);
      }
      ++_free_blocks;
      assert(_allocated_blocks > 0);
      --_allocated_blocks;
    }
  }

  std::size_t const _block_size;
  std::size_t const _blocks_per_chunk;
  std::size_t const _block_alignment;
  std::size_t const _chunk_bytes;
  std::size_t const _raw_chunk_bytes;

  /// @c _pool is declared before @c _private_stream so @c _private_stream is destroyed before @c
  /// _pool.
  pinned_host_pool_memory_resource _pool;
  detail::private_stream const _private_stream;

  mutable std::mutex _mutex;
  std::vector<chunk_slot> _chunks;
  std::vector<std::uint64_t>
    _non_full_words;  ///< Bitmap: 1 iff the chunk is live and has free blocks
  std::size_t _lowest_non_full_slot{no_slot};  ///< Index of the lowest live chunk with free blocks
  std::size_t _total_blocks{0};
  std::size_t _free_blocks{0};
  std::size_t _allocated_blocks{0};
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

std::size_t pinned_host_slab_resource::release_free_chunks()
{
  CUCASCADE_FUNC_RANGE();
  auto const self = _impl;
  return self->release_free_chunks();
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
