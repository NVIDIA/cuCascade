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

#include <cucascade/io/execution/context.hpp>
#include <cucascade/io/types.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

/**
 * @file exec_context.hpp
 * @brief The RX and TX contexts of local files: a ring of their own.
 *
 * The execution contract is served by a dedicated @c io_uring with its own driver thread rather
 * than by the queue of a @c uring_reactor.  A lease reserves ring operations nothing else can
 * occupy: legacy traffic stays on the reactor's ring and never shares a queue with leased work,
 * and the ring is only ever touched by its one driver thread.
 *
 * There is no staging here.  Reads land in the spans the submitter attached and writes come from
 * them; an operation whose file offset, length and addresses are block aligned uses the object's
 * @c O_DIRECT descriptor, anything else goes through the page cache.  Short transfers are
 * resubmitted on the same unit and an @c O_DIRECT refusal falls back to the buffered descriptor.
 */

namespace cucascade::io::uring {

/// Configuration of an @c exec_context.
struct exec_context_config {
  /// Ring operations that may be in flight at once: the execution units of the context.
  std::size_t queue_depth{32};
  /// Units only metadata runs on (see @c execution_context::set_control_units).
  std::size_t metadata_units{0};
  /// Use an object's @c O_DIRECT descriptor for block-aligned operations.
  bool use_odirect{true};
  /// Size one physical read aims at.
  std::size_t target_op_bytes{std::size_t{8} << 20};
  /// Smallest piece a run is cut into to use idle units of a lease.
  std::size_t min_op_bytes{std::size_t{1} << 20};
  /// Largest physical read.
  std::size_t max_op_bytes{std::size_t{256} << 20};
  /// Largest gap between two extents worth reading through (into the request's scratch).
  std::size_t max_gap_bytes{IO_BLOCK_SIZE};
  int device{-1};         ///< GPU the context serves (reported with its capacity), or -1
  int numa_node{-1};      ///< host node of the driver, or -1
  std::vector<int> cpus;  ///< CPUs the driver thread is pinned to; empty leaves it unpinned
  std::string thread_name{"uring-exec"};
};

/// Counters of an @c exec_context since it was created.
struct exec_context_stats {
  std::uint64_t reads{0};        ///< physical reads completed
  std::uint64_t read_bytes{0};   ///< bytes they moved, gaps included
  std::uint64_t writes{0};       ///< physical writes completed
  std::uint64_t write_bytes{0};  ///< bytes they moved
  std::uint64_t flushes{0};
  std::uint64_t direct_ops{0};    ///< operations issued on the @c O_DIRECT descriptor
  std::uint64_t buffered_ops{0};  ///< operations issued on the buffered descriptor
  std::uint64_t resubmits{0};     ///< short or interrupted transfers continued
  std::uint64_t fallbacks{0};     ///< direct operations redone through the page cache
};

/**
 * @brief One ring with its driver, seen as an @c rx_context and a @c tx_context over the same
 *        units.
 *
 * The objects of a request must be @c local_io_object (or derived); a write needs a writable one.
 * Creating the context is cheap: the ring and the thread exist from the first @c warmup, @c warm
 * or submission on.  If the ring cannot be set up, submissions complete with that error.
 *
 * Thread safety: every member may be called from any thread.  Completion callbacks run on the
 * driver thread.
 */
class exec_context : public std::enable_shared_from_this<exec_context> {
 public:
  [[nodiscard]] static std::shared_ptr<exec_context> create(exec_context_config config = {});

  ~exec_context();
  exec_context(exec_context const&)            = delete;
  exec_context& operator=(exec_context const&) = delete;

  /// The contexts.  They are valid while this object is.
  [[nodiscard]] rx_context& rx() noexcept;
  [[nodiscard]] tx_context& tx() noexcept;
  /// The same, keeping this object alive.
  [[nodiscard]] std::shared_ptr<rx_context> rx_shared();
  [[nodiscard]] std::shared_ptr<tx_context> tx_shared();

  /// Set up the ring and start the driver.  Idempotent.
  /// @throws std::system_error when the ring cannot be created (see
  ///         @c uring_reactor::init_error_hint).
  void start();

  /// Stop the driver: what was never issued settles as @c io_exec_errc::shutdown and the
  /// operations on the ring finish.  Leases stay valid, and the next @c start, @c warmup or
  /// submission sets up a new ring and driver.
  void stop() noexcept;

  /// @ref stop for good: no lease is granted and no submission accepted any more.  This is what
  /// @c shutdown() of either context does, for both directions.
  void shutdown() noexcept;

  [[nodiscard]] exec_context_stats stats() const noexcept;
  [[nodiscard]] exec_context_config const& config() const noexcept;

 private:
  class impl;
  explicit exec_context(std::shared_ptr<impl> state) noexcept;

  std::shared_ptr<impl> _impl;
};

}  // namespace cucascade::io::uring
