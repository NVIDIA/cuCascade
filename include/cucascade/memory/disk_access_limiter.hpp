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

#include <atomic>
#include <memory>
#include <optional>
#include <string_view>

// Include existing reservation system
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/notification_channel.hpp>
#include <cucascade/utils/atomics.hpp>

namespace cucascade {
namespace memory {

class disk_access_limiter {
 public:
  struct disk_reserved_arena : public reserved_arena {
    friend class disk_access_limiter;

    explicit disk_reserved_arena(disk_access_limiter& mr,
                                 std::size_t bytes,
                                 std::string_view base_fname,
                                 std::unique_ptr<event_notifier> notifier,
                                 std::optional<std::size_t> expected_residual = std::nullopt)
      : reserved_arena(static_cast<int64_t>(bytes), std::move(notifier), expected_residual),
        _base_name(base_fname.data(), base_fname.size()),
        _mr(&mr)
    {
    }

    ~disk_reserved_arena() noexcept { _mr->do_release_reservation(this); }

    std::string_view base_name() const noexcept { return _base_name; }

    bool grow_by(std::size_t) final { return false; }

    void shrink_to_fit() final {}

   private:
    std::string _base_name;
    disk_access_limiter* _mr;
  };

  explicit disk_access_limiter(memory_space_id space_id,
                               std::size_t capacity,
                               std::string_view mount_path);

  /**
   * @brief Constructs a per-stream tracking resource adaptor.
   *
   * @param space_id The unique identifier for this memory space
   * @param memory_limit The memory limit for reservations
   * @param capacity The total capacity for allocations
   */
  explicit disk_access_limiter(memory_space_id space_id,
                               std::size_t memory_limit,
                               std::size_t capacity,
                               std::string_view mount_path);

  /**
   * @brief Destructor.
   */
  ~disk_access_limiter() = default;

  /**
   * @brief Get the mount path for this disk access limiter.
   */
  [[nodiscard]] std::string_view get_mount_path() const noexcept { return mounting_path_; }

  /**
   * @brief Returns the available memory left in the resource
   */
  [[nodiscard]] std::size_t get_available_memory() const noexcept;

  /**
   * @brief Gets the total reserved bytes across all streams.
   * @return The total reserved bytes
   */
  [[nodiscard]] std::size_t get_total_reserved_bytes() const;

  /**
   * @brief Gets the total allocated bytes (reservations) across all streams.
   */
  [[nodiscard]] std::size_t get_total_allocated_bytes() const noexcept;

  /**
   * @brief Gets the total materialized bytes tracked by the limiter (always 0 for disk).
   */
  [[nodiscard]] std::size_t get_total_materialized_bytes() const noexcept;

  /**
   * @brief Gets the unclaimed bytes tracked by the limiter (always 0 for disk).
   */
  [[nodiscard]] std::size_t get_total_unclaimed_bytes() const noexcept;

  /**
   * @brief Gets the sum of expected residual bytes across active reservations.
   */
  [[nodiscard]] std::size_t get_expected_residual_reserved_bytes() const noexcept;

  /**
   * @brief Gets the total reserved bytes across all streams.
   * @return The total reserved bytes
   */
  [[nodiscard]] std::size_t get_peak_reserved_bytes() const;

  //===----------------------------------------------------------------------===//
  // Reservation Management
  //===----------------------------------------------------------------------===//

  /**
   * @brief makes reservations
   * @param bytes the size of reservation
   * @param release_notifer used to hook callbacks for when the reservation is released
   * @param expected_residual optional expected bytes remaining live after release
   */
  std::unique_ptr<reserved_arena> reserve(
    std::size_t bytes,
    std::unique_ptr<event_notifier> release_notifer = nullptr,
    std::optional<std::size_t> expected_residual    = std::nullopt);

  /**
   * @brief makes reservations
   * @param bytes the size of reservation
   * @param release_notifer used to hook callbacks for when the reservation is released
   * @param expected_residual optional expected bytes remaining live after release
   */
  std::unique_ptr<reserved_arena> reserve_upto(
    std::size_t bytes,
    std::unique_ptr<event_notifier> release_notifer = nullptr,
    std::optional<std::size_t> expected_residual    = std::nullopt);

  /**
   * @brief Return number of activate reservation count
   */
  std::size_t get_active_reservation_count() const noexcept;

 private:
  /**
   * @brief releases reservations and returns the unused reservation back to allocator
   * @param size_bytes requested size in bytes
   * @param limit_bytes limit in bytes
   */
  bool do_reserve(std::size_t size_bytes, std::size_t limit_bytes);

  /**
   * @brief releases reservations and returns the unused reservation back to allocator
   * @param size_bytes requested size in bytes
   * @param limit_bytes limit in bytes
   */
  std::size_t do_reserve_upto(std::size_t size_bytes, std::size_t limit_bytes);

  /**
   * @brief releases reservations and returns the unused reservation back to allocator
   * @param reservation pointer to the reservation being released
   */
  void do_release_reservation(disk_reserved_arena* reservation) noexcept;

  /**
   * @brief grows reservation by a `bytes` size
   * @param res current_reservation
   * @param bytes the size of reservation
   */
  bool grow_reservation_by(reserved_arena& res, std::size_t bytes);

  /**
   * @brief grows reservation by a `bytes` size
   * @param res current_reservation
   */
  void shrink_reservation_to_fit(reserved_arena& res);

  memory_space_id _space_id;

  /// The upstream memory resource
  const std::size_t _memory_limit;
  const std::size_t _capacity;

  /// Global totals for efficiency
  utils::atomic_bounded_counter<std::size_t> _total_allocated_bytes{0};
  std::atomic<std::size_t> _total_expected_residual_bytes{0};
  utils::atomic_peak_tracker<std::size_t> _peak_total_allocated_bytes{0};
  std::atomic<std::size_t> _total_reservation_count{0};
  std::string mounting_path_;
};

}  // namespace memory
}  // namespace cucascade
