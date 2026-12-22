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

#include <cassert>
#include <cstddef>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace cucascade {
namespace memory {
namespace detail {

/**
 * @brief Contiguous FIFO ring buffer with explicit capacity reservation and non-allocating
 *        push/pop operations.
 *
 * Backing storage grows only when reserve_capacity() is called. Once capacity is reserved,
 * push_back() and pop_front() perform no dynamic memory allocations and are unconditionally
 * noexcept. Elements are stored in std::optional<T> slots so T does not need to be
 * default-constructible, copyable, or move-assignable.
 *
 * Invariants:
 * - size() <= capacity()
 * - When capacity() == 0, _head == 0 and _size == 0
 * - When capacity() > 0, _head < capacity()
 * - Occupied slots are (_head + i) % capacity() for i in [0, size()) in FIFO order; all other
 *   slots are empty.
 *
 * @tparam T Element type; must be nothrow move-constructible and nothrow destructible.
 */
template <typename T>
  requires(std::is_nothrow_move_constructible_v<T> && std::is_nothrow_destructible_v<T>)
class fifo_ring_buffer {
 public:
  fifo_ring_buffer() noexcept = default;

  /**
   * @brief Construct an empty ring buffer with pre-allocated storage for @p initial_capacity items.
   *
   * @param initial_capacity Number of element slots to pre-allocate.
   */
  explicit fifo_ring_buffer(std::size_t initial_capacity) : _slots(initial_capacity) {}

  ~fifo_ring_buffer() noexcept = default;

  fifo_ring_buffer(fifo_ring_buffer const&)            = delete;
  fifo_ring_buffer& operator=(fifo_ring_buffer const&) = delete;

  fifo_ring_buffer(fifo_ring_buffer&& other) noexcept
    : _slots(std::move(other._slots)),
      _head(std::exchange(other._head, 0)),
      _size(std::exchange(other._size, 0))
  {
  }

  fifo_ring_buffer& operator=(fifo_ring_buffer&& other) noexcept
  {
    if (this != &other) {
      _slots = std::move(other._slots);
      _head  = std::exchange(other._head, 0);
      _size  = std::exchange(other._size, 0);
    }
    return *this;
  }

  /// @brief Returns true if no elements are stored.
  [[nodiscard]] bool empty() const noexcept { return _size == 0; }

  /// @brief Returns true if size() == capacity().
  [[nodiscard]] bool full() const noexcept { return _size == _slots.size(); }

  /// @brief Returns the number of currently stored elements.
  [[nodiscard]] std::size_t size() const noexcept { return _size; }

  /// @brief Returns the total number of pre-allocated element slots.
  [[nodiscard]] std::size_t capacity() const noexcept { return _slots.size(); }

  /**
   * @brief Ensure backing storage can hold at least @p min_capacity elements without allocating on
   *        subsequent push_back() calls.
   *
   * Provides the strong exception guarantee: if allocation fails, the buffer's contents, FIFO
   * order, size, and capacity remain unchanged.
   *
   * @param min_capacity Minimum required slot count.
   * @throws std::bad_alloc or std::length_error if allocating the new backing buffer fails.
   */
  void reserve_capacity(std::size_t min_capacity)
  {
    auto const old_capacity = _slots.size();
    if (min_capacity <= old_capacity) { return; }

    std::size_t new_capacity = old_capacity;
    if (new_capacity == 0) {
      new_capacity = min_capacity;
    } else {
      constexpr auto half_max = std::numeric_limits<std::size_t>::max() / 2;
      while (new_capacity < min_capacity) {
        if (new_capacity > half_max) {
          new_capacity = min_capacity;
          break;
        }
        new_capacity *= 2;
      }
    }

    // Allocate the entire replacement storage before mutating any state (strong guarantee).
    std::vector<std::optional<T>> next_slots(new_capacity);

    std::size_t src = _head;
    for (std::size_t i = 0; i < _size; ++i) {
      next_slots[i].emplace(std::move(*_slots[src]));
      _slots[src].reset();
      if (++src == old_capacity) { src = 0; }
    }

    _slots = std::move(next_slots);
    _head  = 0;
  }

  /**
   * @brief Append @p value to the back of the FIFO buffer without allocating.
   *
   * @pre size() < capacity()
   */
  void push_back(T&& value) noexcept
  {
    assert(_size < _slots.size());
    auto const cap  = _slots.size();
    auto const tail = (_size < cap - _head) ? (_head + _size) : (_size - (cap - _head));
    _slots[tail].emplace(std::move(value));
    ++_size;
  }

  /**
   * @brief Remove and return the oldest element from the front of the FIFO buffer without
   *        allocating.
   *
   * @pre !empty()
   */
  [[nodiscard]] T pop_front() noexcept
  {
    assert(_size > 0);
    T value(std::move(*_slots[_head]));
    _slots[_head].reset();
    if (++_head == _slots.size()) { _head = 0; }
    --_size;
    return value;
  }

 private:
  std::vector<std::optional<T>> _slots;
  std::size_t _head{0};
  std::size_t _size{0};
};

}  // namespace detail
}  // namespace memory
}  // namespace cucascade
