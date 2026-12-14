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

#include <cucascade/io/range.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <system_error>
#include <type_traits>

/**
 * @file types.hpp
 * @brief Vocabulary of the I/O execution contract (see docs/io/io-execution-plan.md).
 *
 * Three lifetimes are kept apart on purpose:
 *  - execution: driver capacity plus a transport operation (a connection, a ring operation, a
 *    lane).  Held through an @c execution_lease, returned when the physical I/O is validated or
 *    has terminally failed and the transport no longer touches the buffers;
 *  - storage: the bytes a read produced.  Held through the @c owned_span of every extent,
 *    returned when the last reference and the last copy out of it have retired;
 *  - interest: what a split still wants.  Held through a @c read_handle.
 */

namespace cucascade::io {

/// Which way bytes move through a context.
enum class io_direction : std::uint8_t { rx, tx };

/**
 * @brief Who a piece of work is for.
 *
 * An admitter (Sirius' @c io_exec_manager) keeps a separate budget per class.  Inside cuCascade
 * the class only decides which capacity a reservation may be drawn from: @c metadata draws from
 * the shared control pool of a driver (every control request of the driver may use a unit of
 * it), every other class reserves units exclusively for the holder of the lease.
 */
enum class traffic_class : std::uint8_t { metadata, demand, speculative, spill, restore, legacy };

[[nodiscard]] constexpr char const* to_string(traffic_class value) noexcept
{
  switch (value) {
    case traffic_class::metadata: return "metadata";
    case traffic_class::demand: return "demand";
    case traffic_class::speculative: return "speculative";
    case traffic_class::spill: return "spill";
    case traffic_class::restore: return "restore";
    case traffic_class::legacy: return "legacy";
  }
  return "unknown";
}

/// Where the bytes of an @c owned_span live.
enum class storage_kind : std::uint8_t {
  host_pinned,    ///< page-locked host memory (an H2D source without a bounce)
  host_pageable,  ///< ordinary host memory
  device,         ///< GPU memory (a cuFile arena slot, a caller's device buffer)
};

/// Actual placement of a span: the node or GPU that supplied it, not the one that was asked for.
struct storage_placement {
  storage_kind kind{storage_kind::host_pageable};
  int numa_node{-1};  ///< host node of the pages, or -1 when unknown
  int device{-1};     ///< CUDA ordinal for @c storage_kind::device, else -1

  [[nodiscard]] friend constexpr bool operator==(storage_placement const&,
                                                 storage_placement const&) noexcept = default;
};

/// The backend behind a context.  Mirrors @c io_context_type without including the ioctx header.
enum class execution_backend : std::uint8_t { fake, uring, rest, cufile, s3rdma };

[[nodiscard]] constexpr char const* to_string(execution_backend value) noexcept
{
  switch (value) {
    case execution_backend::fake: return "fake";
    case execution_backend::uring: return "uring";
    case execution_backend::rest: return "rest";
    case execution_backend::cufile: return "cufile";
    case execution_backend::s3rdma: return "s3rdma";
  }
  return "unknown";
}

/**
 * @brief What one context can do.
 *
 * A capability is reported only for a path that is complete: a context that cannot serve attached
 * host spans leaves @c rx_host false rather than routing the call somewhere slower.
 */
struct io_capabilities {
  execution_backend backend{execution_backend::fake};
  bool rx_host{false};    ///< reads into attached host spans
  bool rx_device{false};  ///< reads into attached device spans (GPU slots)
  bool tx_host{false};    ///< writes from attached host spans, flush
  bool tx_device{false};  ///< writes from attached device spans
  /// @c try_acquire reserves immediately runnable capacity; a leased submission never waits
  /// behind unleased work.
  bool leases{false};
  /// A backend thread drives the context: @c progress only observes, and the owner must not
  /// drive from another thread.  False for a context its owner drives (a task-owned ring).
  bool fixed_driver{false};
  bool gather{false};          ///< one physical operation may fill several spans
  bool gap_fusion{false};      ///< ranges separated by a gap can share an operation (needs scratch)
  bool cache_eligible{false};  ///< host reads of this context may fill the HOST prefetch cache
  /// Offsets, lengths and addresses that are multiples of this take the direct path; anything
  /// else is still served, through the buffered path.  1 when the backend addresses single bytes.
  std::size_t alignment{1};
  std::size_t min_op_bytes{0};      ///< smallest physical operation worth issuing
  std::size_t target_op_bytes{0};   ///< size one physical operation aims at; 0 = no preference
  std::size_t max_op_bytes{0};      ///< largest physical operation; 0 = unbounded
  std::size_t max_spans_per_op{0};  ///< spans one operation may fill; 0 = unbounded
  std::size_t max_gap_bytes{0};     ///< largest gap worth bridging; 0 = adjacent ranges only
};

/**
 * @brief Actual capacity of one context, as of the call.
 *
 * @c units are the things a physical operation occupies while it runs: REST connections, io_uring
 * operations, cuFile lanes.  Every unit is in exactly one of these states, so the counters add up:
 *
 *     units = control_units + (general units)
 *     general units = reserved_units + unleased_busy_units + reservable_units
 *
 *  - @c control_units is the metadata pool.  Only @c traffic_class::metadata work runs on it:
 *    the context's own control calls (LIST, HEAD, suffix probes), ordinary host reads submitted as
 *    metadata (a footer read after a stash miss) and submissions under a metadata lease.  Legacy
 *    traffic and exclusive leases can never occupy it.
 *  - @c reserved_units are held by exclusive leases, running or idle.
 *  - @c unleased_busy_units are occupied by unleased work right now, including units an unleased
 *    request keeps through a device copy and metadata work that overflowed the control pool.
 *  - @c reservable_units is what an exclusive lease could take right now.
 *
 * Of the general units, @c protected_units can only ever be taken by leases: unleased work never
 * holds more than <tt>general - protected_units</tt>, however deep its backlog.
 */
struct usable_capacity {
  std::size_t units{0};
  std::size_t control_units{0};
  std::size_t protected_units{0};
  std::size_t reserved_units{0};
  std::size_t unleased_busy_units{0};
  std::size_t control_busy_units{0};  ///< metadata operations running on the control pool
  std::size_t leased_busy_units{0};   ///< reserved units running a physical operation
  std::size_t reservable_units{0};
  /// Units whose transport state exists already (established connections, registered ring
  /// entries, started lanes).  A unit that is not ready yet still runs, after it was set up.
  std::size_t ready_units{0};
  /// GPU slots of the device staging the context reads into (cuFile); 0 for host backends.  The
  /// arena is shared by every context of the GPU, so these describe the arena, not the context.
  std::size_t device_slots{0};
  std::size_t reservable_device_slots{0};
  std::size_t device_slot_bytes{0};
  int device{-1};     ///< GPU the driver serves, or -1
  int numa_node{-1};  ///< host node of the driver, or -1
  /// Value of the context's execution-return notifier when the counters were read.
  std::uint64_t generation{0};
};

/// What a lease asks for.  Granted whole or not at all: no partial grant is ever held.
struct execution_request {
  traffic_class traffic{traffic_class::demand};
  std::size_t units{1};         ///< execution units (connections, ring operations, lanes)
  std::size_t device_slots{0};  ///< GPU slots to reserve with them (cuFile RX/TX)
};

/// Errors of the execution contract itself (backend failures keep their own types).
enum class io_exec_errc : int {
  not_supported = 1,  ///< the context has no complete path for the request
  no_lease,           ///< the submission carries no lease, or one of another context
  lease_exhausted,    ///< the lease has no idle unit and the request cannot queue behind itself
  invalid_request,    ///< malformed extents (overlap, unsorted, storage too small, null data)
  cancelled,          ///< the owner cancelled its interest before the bytes were produced
  shutdown,           ///< the context stopped; nothing further will be issued
  not_covered,        ///< a destination names bytes no valid extent holds
};

namespace detail {
class io_exec_category_impl final : public std::error_category {
 public:
  [[nodiscard]] char const* name() const noexcept override { return "cucascade.io.execution"; }
  [[nodiscard]] std::string message(int value) const override
  {
    switch (static_cast<io_exec_errc>(value)) {
      case io_exec_errc::not_supported: return "the context has no complete path for the request";
      case io_exec_errc::no_lease: return "the submission carries no lease of this context";
      case io_exec_errc::lease_exhausted: return "the lease has no idle execution unit";
      case io_exec_errc::invalid_request: return "malformed execution request";
      case io_exec_errc::cancelled: return "interest was cancelled";
      case io_exec_errc::shutdown: return "the execution context was shut down";
      case io_exec_errc::not_covered: return "requested bytes are not covered by a valid extent";
    }
    return "unknown execution error";
  }
};
}  // namespace detail

[[nodiscard]] inline std::error_category const& io_exec_category() noexcept
{
  static detail::io_exec_category_impl const instance;
  return instance;
}

[[nodiscard]] inline std::error_code make_error_code(io_exec_errc value) noexcept
{
  return {static_cast<int>(value), io_exec_category()};
}

}  // namespace cucascade::io

template <>
struct std::is_error_code_enum<cucascade::io::io_exec_errc> : std::true_type {};
