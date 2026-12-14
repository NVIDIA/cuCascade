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

#include <cucascade/io/execution/operation.hpp>
#include <cucascade/io/execution/owned_span.hpp>
#include <cucascade/io/execution/staged_result.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <utility>
#include <vector>

/**
 * @file copy.hpp
 * @brief Moving staged bytes to their logical destinations, independently of the transport.
 *
 * A read's execution units are back with their lease before any copy is queued.  What a copy
 * holds is storage: the engine keeps the source spans alive until the last DMA out of them has
 * retired, drops them, and only then completes the copy.  A device read is usable -- and a public
 * device future may settle -- when the copy operation completed, never earlier.
 */

namespace cucascade::io {

/// A CUDA stream (@c cudaStream_t) carried without the CUDA headers.
using stream_handle = void*;

/// Which memories a copy moves between.
enum class copy_kind : std::uint8_t {
  host_to_host,
  host_to_device,    ///< H2D from pinned staging
  device_to_device,  ///< D2D from a GPU slot
  device_to_host,    ///< D2H into staging, for a write from device memory
};

/// The copies of one window.
struct copy_request {
  copy_plan plan;
  /// The storage the segments read from.  Released when the copy retired, before it completes.
  std::vector<owned_span> sources;
  copy_kind kind{copy_kind::host_to_device};
  /// Stream the copies are ordered on, resolved by the submitter (never a per-thread default);
  /// work queued on it before the submission is ordered before the copies.
  stream_handle stream{nullptr};
  int device{-1};  ///< GPU of the device side, or -1 for a host copy
};

/// Outcome of a copy.  On failure the sources are still valid host bytes; the destinations are
/// not usable.
struct copy_result {
  std::size_t bytes{0};
  std::exception_ptr error;

  [[nodiscard]] bool ok() const noexcept { return error == nullptr; }
};

using copy_operation = io_operation<copy_result>;

/**
 * @brief Queues copies and reports when the destinations are usable.
 */
class copy_engine {
 public:
  virtual ~copy_engine() = default;

  /**
   * @brief Queue the copies of @p request.
   *
   * Everything the retirement needs is set aside here, so this either throws before anything was
   * queued or returns an operation that settles.
   */
  [[nodiscard]] virtual std::shared_ptr<copy_operation> submit(copy_request request) = 0;

  /// Retire copies that finished since the last call.  An engine with its own completion driver
  /// retires them by itself, so this may find nothing to do at any time.  Never blocks on a copy.
  /// @return copies retired by this call.
  virtual std::size_t poll() = 0;

  /// Copies queued and not retired yet.
  [[nodiscard]] virtual std::size_t pending() const noexcept = 0;

  /// Copies that were failed without proof that their DMA had stopped.  Their sources were set
  /// aside for good (kept alive, never handed back to their pool) instead of being released.
  [[nodiscard]] virtual std::size_t quarantined() const noexcept { return 0; }
};

/// Copies with @c memcpy and completes inline.  For host destinations.
class host_copy_engine final : public copy_engine {
 public:
  [[nodiscard]] std::shared_ptr<copy_operation> submit(copy_request request) override
  {
    auto operation = std::make_shared<copy_operation>();
    for (auto const& segment : request.plan.segments) {
      std::memcpy(segment.dst, segment.src, segment.size);
    }
    auto const bytes = request.plan.bytes;
    request.sources.clear();
    operation->complete(copy_result{bytes, nullptr});
    return operation;
  }

  std::size_t poll() override { return 0; }
  [[nodiscard]] std::size_t pending() const noexcept override { return 0; }
};

/// Options of @ref make_cuda_copy_engine.
struct cuda_copy_options {
  /// Copies expected in flight per GPU: that many completion events stay pooled per GPU once
  /// they were created.  More copies may be in flight; their events come and go with them.
  std::size_t max_pending{256};
  /// Run a completion thread that retires copies as they finish, so continuations advance
  /// without anyone calling @c poll().  Without it copies retire only inside @c poll().
  bool driver{true};
  /// Shortest sleep of the completion thread between sweeps while none of the copies it watches
  /// has finished (it backs off to eight times this).  It never blocks on one copy, so a copy
  /// held behind its caller's stream delays no other.
  std::chrono::microseconds poll_interval{20};
  /// How long a copy whose state CUDA cannot report may stay undecided before it is failed and
  /// its sources are quarantined.  Zero keeps watching for as long as it takes.
  std::chrono::milliseconds undecided_timeout{30'000};
  /// How long destroying the engine waits for copies still in flight; the sources of whatever
  /// is left then are quarantined and its operations fail with @c io_exec_errc::shutdown.
  std::chrono::milliseconds shutdown_timeout{30'000};
};

/**
 * @brief The engine for device destinations: one batch of copies per request on the request's
 *        stream, one completion event per request.
 *
 * Defined in @c cucascade_io (needs the CUDA runtime).  It makes no CUDA call until the first
 * device copy is submitted, and none at all for @c copy_kind::host_to_host or an empty plan, which
 * complete inline.
 *
 *   - A request whose stream is null is ordered on the legacy default stream; one whose device is
 *     negative uses the device current on the submitting thread.  The caller's current device is
 *     restored before @c submit and @c poll return.
 *   - The event is taken before any copy is queued, so @c submit throws only while nothing is
 *     queued.  If the driver rejects the batch after part of it may have been queued, the
 *     operation still settles -- with the error, once the stream has passed that point -- and
 *     the sources stay alive until then.
 *   - A status that puts the GPU's context out of service fails the copy at once: nothing queued
 *     there runs any more, so the sources are released.
 *   - Any other failure to learn a copy's state keeps the copy pending and its sources alive.
 *     After @c undecided_timeout it is failed and its sources are quarantined: the destinations
 *     of such a copy may still be written to, so they must not be reused either.
 *
 * Completion callbacks run on the completion thread, or on the thread inside @c poll().
 */
[[nodiscard]] std::shared_ptr<copy_engine> make_cuda_copy_engine(cuda_copy_options options = {});

}  // namespace cucascade::io
