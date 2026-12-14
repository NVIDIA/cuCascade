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

#include <cucascade/io/execution/arena_slots.hpp>
#include <cucascade/io/execution/context.hpp>
#include <cucascade/io/execution/types.hpp>
#include <cucascade/io/types.hpp>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <vector>

/**
 * @file lane_context.hpp
 * @brief RX and TX contexts whose execution units are lanes: threads that block in one transport
 *        call at a time.
 *
 * This is the shape of cuFile (GPUDirect Storage): a synchronous call moves bytes between a file
 * and registered device memory, so the depth of the backend is the number of threads that can sit
 * in such a call.  A lane is one execution unit; a lease reserves lanes, and with them slots of
 * the device arena the lanes move bytes through (@c execution_request::device_slots).
 *
 * Execution and storage are separate here as everywhere:
 *
 *  - A lane is held from the moment an operation is handed to it until the transport call
 *    returned and was checked.  It is back in its lease (or in the pool) before the result is
 *    delivered, so the next read of the lease can start while the bytes of the last one are
 *    still being copied out of their slot.
 *  - A slot is storage.  The submitter checks slots out (@c execution_context::checkout_slots),
 *    attaches them as the storage of its extents and keeps them, through the staged result, until
 *    the last copy out of them retired.  No lane ever waits for a slot: a request arrives with
 *    its storage, and an admitted lease found its slots when it was granted.
 *
 * One operation fills one span with one transport call, so there is no gather and no gap fusion:
 * a submitter that wants neighbouring ranges in one call asks for the window that covers them as
 * one extent and copies the parts it wants out of the slot.
 */

namespace cucascade::io {

/**
 * @brief How a lane moves bytes.  Every call blocks; a lane makes one at a time.
 *
 * Thread safety: @ref accepts is called from submitting threads, the rest from lane threads, any
 * of them concurrently.
 */
class lane_transport {
 public:
  virtual ~lane_transport() = default;

  /**
   * @brief Whether the transport can serve @p object in @p direction.
   *
   * Asked before a request is accepted, so a file the transport cannot reach is refused up front
   * rather than served by a slower path nobody admitted.
   *
   * @return null, or the error the submission completes with.
   */
  [[nodiscard]] virtual std::exception_ptr accepts(io_object const& object,
                                                   io_direction direction) const noexcept = 0;

  /**
   * @brief Called once on every lane thread before it serves anything (select the lane's GPU).
   * @throws anything: the context then does not start, and submissions complete with the error.
   */
  virtual void enter_lane(io_direction direction, std::size_t lane)
  {
    (void)direction;
    (void)lane;
  }

  /// Called on a lane thread that is about to exit.
  virtual void leave_lane(io_direction direction, std::size_t lane) noexcept
  {
    (void)direction;
    (void)lane;
  }

  /**
   * @brief Read <tt>[offset, offset + size)</tt> of @p object into @p dst.
   *
   * @return bytes read: fewer than @p size only when the call was cut short (the lane calls
   *         again for the rest), 0 when the object has no bytes there.
   * @throws on failure; the operation fails with the exception.
   */
  [[nodiscard]] virtual std::size_t read(io_object const& object,
                                         std::uint64_t offset,
                                         std::uint8_t* dst,
                                         std::size_t size) = 0;

  /// Write @p size bytes of @p src at @p offset of @p object.  @return bytes written, as for
  /// @ref read.
  [[nodiscard]] virtual std::size_t write(io_object const& object,
                                          std::uint64_t offset,
                                          std::uint8_t const* src,
                                          std::size_t size) = 0;

  /// Make every write of @p object that completed durable.
  virtual void flush(io_object const& object) = 0;
};

/// Configuration of a @c lane_exec_context.
struct lane_context_config {
  execution_backend backend{execution_backend::cufile};
  /// Lanes that read and lanes that write: the execution units of the RX and of the TX context.
  /// They are separate threads, so reads never wait behind writes.  0 = no such direction.
  std::size_t read_lanes{4};
  std::size_t write_lanes{4};
  /// What the lanes move bytes into and out of: decides whether the contexts report device or
  /// host capabilities.
  storage_kind memory{storage_kind::device};
  /// Offsets and lengths that are multiples of this take the transport's direct path.
  std::size_t alignment{IO_BLOCK_SIZE};
  /// The most one transport call moves: the size of an arena slot.
  std::size_t max_op_bytes{std::size_t{8} << 20};
  int device{-1};         ///< GPU the lanes serve (reported with the capacity), or -1
  int numa_node{-1};      ///< host node of the lanes, or -1
  std::vector<int> cpus;  ///< CPUs the lane threads are pinned to; empty leaves them unpinned
  std::string thread_name{"lane"};
};

/// Counters of a @c lane_exec_context since it was created.
struct lane_context_stats {
  std::uint64_t reads{0};        ///< physical reads completed
  std::uint64_t read_bytes{0};   ///< bytes they moved
  std::uint64_t writes{0};       ///< physical writes completed
  std::uint64_t write_bytes{0};  ///< bytes they moved
  std::uint64_t flushes{0};
  std::uint64_t failures{0};  ///< operations the transport failed
  std::uint64_t resumed{0};   ///< transport calls made to continue a short transfer
};

/**
 * @brief Lanes over one transport, seen as an @c rx_context and a @c tx_context.
 *
 * The two contexts have their own lanes and their own units; their slots come from the two pools
 * bound with @ref bind_slots (read slots and write slots of the shared arena).  Creating the
 * object is cheap: the lane threads exist from the first @c warmup, @c warm or submission on.
 *
 * Thread safety: every member may be called from any thread.  Completion callbacks run on lane
 * threads.
 */
class lane_exec_context : public std::enable_shared_from_this<lane_exec_context> {
 public:
  [[nodiscard]] static std::shared_ptr<lane_exec_context> create(
    lane_context_config config, std::shared_ptr<lane_transport> transport);

  ~lane_exec_context();
  lane_exec_context(lane_exec_context const&)            = delete;
  lane_exec_context& operator=(lane_exec_context const&) = delete;

  /// The contexts.  They are valid while this object is.
  [[nodiscard]] rx_context& rx() noexcept;
  [[nodiscard]] tx_context& tx() noexcept;
  /// The same, keeping this object alive.
  [[nodiscard]] std::shared_ptr<rx_context> rx_shared();
  [[nodiscard]] std::shared_ptr<tx_context> tx_shared();

  /**
   * @brief The pools leases of the two contexts reserve @c device_slots from, and
   *        @c checkout_slots hands out of.
   *
   * Either may be null (no slots in that direction: a lease asking for some is refused).  The
   * pools are shared with every other user of the arena, so what the contexts report as
   * reservable is what is left of the arena, not a share of their own.  Rebinding affects later
   * leases and checkouts only.
   */
  void bind_slots(std::shared_ptr<arena_slots> read_slots,
                  std::shared_ptr<arena_slots> write_slots);
  [[nodiscard]] std::shared_ptr<arena_slots> read_slots() const;
  [[nodiscard]] std::shared_ptr<arena_slots> write_slots() const;

  /// Start the lanes.  Idempotent.
  /// @throws whatever @c lane_transport::enter_lane threw on a lane that could not start.
  void start();

  /// Stop the lanes: what was never handed to one settles as @c io_exec_errc::shutdown, and a
  /// lane inside a transport call finishes it.  Leases stay valid, and the next @c start,
  /// @c warmup or submission starts the lanes again.
  void stop() noexcept;

  /// @ref stop for good: no lease is granted and no submission accepted any more.  This is what
  /// @c shutdown() of either context does, for both directions.
  void shutdown() noexcept;

  [[nodiscard]] lane_context_stats stats() const noexcept;
  [[nodiscard]] lane_context_config const& config() const noexcept;

 private:
  class impl;
  explicit lane_exec_context(std::shared_ptr<impl> state) noexcept;

  std::shared_ptr<impl> _impl;
};

}  // namespace cucascade::io
