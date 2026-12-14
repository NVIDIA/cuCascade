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
#include <cucascade/io/execution/range_planner.hpp>
#include <cucascade/io/execution/staged_result.hpp>
#include <cucascade/io/execution/types.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <system_error>
#include <utility>
#include <vector>

/**
 * @file request_state.hpp
 * @brief What every context keeps for one accepted request, so that all of them validate, plan
 *        and settle requests the same way.
 *
 * Everything the completion needs is built when the request is accepted: the result (with its
 * extents and their storage), the plan and the per-extent counters.  Settling a physical
 * operation and delivering the result allocate nothing.
 */

namespace cucascade::io {

/// An exception carrying an error of the execution contract.
[[nodiscard]] inline std::exception_ptr make_exec_error(io_exec_errc code, char const* what)
{
  return std::make_exception_ptr(std::system_error(make_error_code(code), what));
}

/**
 * @brief Check the shape of @p request.
 * @return null when it is well formed, the error to complete it with otherwise.
 */
[[nodiscard]] inline std::exception_ptr validate(rx_request const& request)
{
  for (std::size_t i = 0; i < request.extents.size(); ++i) {
    auto const& extent = request.extents[i];
    if (extent.file.empty()) {
      return make_exec_error(io_exec_errc::invalid_request, "rx extent is empty");
    }
    if (extent.storage.data == nullptr || extent.storage.size < extent.file.size) {
      return make_exec_error(io_exec_errc::invalid_request,
                             "rx extent storage is null or smaller than its range");
    }
    if (i != 0 && extent.file.offset < request.extents[i - 1].file.end()) {
      return make_exec_error(io_exec_errc::invalid_request,
                             "rx extents must be sorted by offset and must not overlap");
    }
  }
  if (request.extents.empty()) {
    return make_exec_error(io_exec_errc::invalid_request, "rx request has no extents");
  }
  return nullptr;
}

/// The same for a write.  Overlap is checked by the backend, which sorts the extents anyway.
[[nodiscard]] inline std::exception_ptr validate(tx_request const& request)
{
  for (auto const& extent : request.extents) {
    if (extent.file.empty()) {
      return make_exec_error(io_exec_errc::invalid_request, "tx extent is empty");
    }
    if (extent.source.data == nullptr || extent.source.size < extent.file.size) {
      return make_exec_error(io_exec_errc::invalid_request,
                             "tx extent source is null or smaller than its range");
    }
  }
  if (request.extents.empty() && !request.flush) {
    return make_exec_error(io_exec_errc::invalid_request, "tx request has nothing to do");
  }
  return nullptr;
}

/**
 * @brief The planning limits of @p request on a context with @p capabilities.
 *
 * @param usable_units units that can run the request at once: the idle units of its lease, or 1
 *                     for unleased work (which must not assume capacity it does not hold)
 * @param object_size  size of the object, or the largest value when unknown
 */
[[nodiscard]] inline plan_limits limits_for(io_capabilities const& capabilities,
                                            rx_request const& request,
                                            std::size_t usable_units,
                                            std::size_t object_size) noexcept
{
  plan_limits limits;
  limits.target_op_bytes =
    request.target_op_bytes != 0 ? request.target_op_bytes : capabilities.target_op_bytes;
  limits.max_op_bytes     = capabilities.max_op_bytes;
  limits.min_op_bytes     = capabilities.min_op_bytes;
  limits.max_spans_per_op = capabilities.gather ? capabilities.max_spans_per_op : 1;
  limits.parallelism      = std::max<std::size_t>(usable_units, 1);
  if (request.max_parallel != 0) {
    limits.parallelism = std::min(limits.parallelism, request.max_parallel);
  }
  limits.max_gap_bytes = capabilities.gap_fusion ? capabilities.max_gap_bytes : 0;
  limits.scratch_bytes = capabilities.gap_fusion ? request.scratch.size : 0;
  limits.alignment     = std::max<std::size_t>(capabilities.alignment, 1);
  limits.eof           = object_size;
  return limits;
}

/**
 * @brief The state of one accepted read: its plan and the result it will deliver.
 *
 * A context creates one per request, issues @c plan().ops in any order and reports each exactly
 * once with @ref op_succeeded, @ref op_failed or @ref op_dropped.  When @ref settled turns true it
 * returns its execution units and then calls @ref deliver.
 */
class rx_request_state {
 public:
  /// @throws std::invalid_argument for unsorted extents (see @c validate), std::bad_alloc.
  rx_request_state(rx_request request, plan_limits const& limits)
    : _object(std::move(request.object)), _scratch(std::move(request.scratch))
  {
    std::vector<range> ranges;
    ranges.reserve(request.extents.size());
    for (auto const& extent : request.extents) {
      ranges.push_back(extent.file);
    }
    _plan = plan_physical_reads(ranges, limits);
    _remaining.assign(_plan.ops_per_extent.begin(), _plan.ops_per_extent.end());
    _result.extents.reserve(request.extents.size());
    for (std::size_t i = 0; i < request.extents.size(); ++i) {
      staged_extent staged;
      staged.file    = _plan.clamped[i];
      staged.storage = std::move(request.extents[i].storage);
      staged.tag     = request.extents[i].tag;
      staged.at_eof  = _plan.clamped[i].size != request.extents[i].file.size;
      _result.extents.push_back(std::move(staged));
    }
    _outstanding = _plan.ops.size();
  }

  [[nodiscard]] std::shared_ptr<const io_object> const& object() const noexcept { return _object; }
  [[nodiscard]] read_plan const& plan() const noexcept { return _plan; }
  [[nodiscard]] owned_span const& scratch() const noexcept { return _scratch; }
  /// The extents, with the storage each physical part goes to.
  [[nodiscard]] std::span<staged_extent const> extents() const noexcept { return _result.extents; }

  /// The address the bytes of @p part go to.
  [[nodiscard]] std::uint8_t* address_of(planned_part const& part) const noexcept
  {
    return part.is_gap() ? _scratch.data + part.offset
                         : _result.extents[part.extent].storage.data + part.offset;
  }

  /// Physical operation @p index delivered every byte of its range.
  void op_succeeded(std::size_t index) noexcept { settle(index, extent_status::valid, nullptr); }
  /// Physical operation @p index failed terminally (after the transport's own retries).
  void op_failed(std::size_t index, std::exception_ptr error) noexcept
  {
    settle(index, extent_status::failed, std::move(error));
  }
  /// Physical operation @p index was never issued (cancellation, an earlier failure, shutdown).
  void op_dropped(std::size_t index, std::exception_ptr error) noexcept
  {
    settle(index, extent_status::cancelled, std::move(error));
  }

  /// Whether every physical operation was reported.
  [[nodiscard]] bool settled() const noexcept
  {
    std::lock_guard lock(_mutex);
    return _outstanding == 0;
  }

  /// Whether a physical operation failed: a context stops issuing the rest of the request.
  [[nodiscard]] bool failed() const noexcept
  {
    std::lock_guard lock(_mutex);
    return _result.error != nullptr;
  }

  /// Build the result and complete @p operation with it.  Call once, after @ref settled, with
  /// the execution units already returned.
  void deliver(rx_operation& operation) noexcept
  {
    staged_result result;
    {
      std::lock_guard lock(_mutex);
      for (std::size_t i = 0; i < _result.extents.size(); ++i) {
        auto& extent = _result.extents[i];
        if (extent.status == extent_status::pending) {
          // No physical operation touched it: empty at EOF, hence trivially valid.
          extent.status = extent_status::valid;
        }
        if (extent.valid()) { _result.logical_bytes += extent.file.size; }
      }
      result = std::move(_result);
    }
    _scratch.reset();
    try {
      operation.complete(std::move(result));
    } catch (...) {  // a consumer's callback failed; the result itself was delivered
    }
  }

 private:
  void settle(std::size_t index, extent_status status, std::exception_ptr error) noexcept
  {
    std::lock_guard lock(_mutex);
    auto const& op = _plan.ops[index];
    if (status == extent_status::valid) {
      _result.physical_bytes += op.file.size;
      ++_result.physical_ops;
    } else {
      if (status == extent_status::failed) { ++_result.physical_ops; }
      if (_result.error == nullptr || (status == extent_status::failed && !_error_is_failure)) {
        _result.error     = error;
        _error_is_failure = status == extent_status::failed;
      }
    }
    for (auto const& part : op.parts) {
      if (part.is_gap()) { continue; }
      auto& extent = _result.extents[part.extent];
      // A failure outranks a cancellation, and either outranks success: one bad piece is enough
      // to keep the extent from being published.
      if (status == extent_status::failed) {
        extent.status = extent_status::failed;
        extent.error  = error;
      } else if (status == extent_status::cancelled && extent.status != extent_status::failed) {
        extent.status = extent_status::cancelled;
        extent.error  = error;
      }
      if (--_remaining[part.extent] == 0 && extent.status == extent_status::pending) {
        extent.status = extent_status::valid;
      }
    }
    --_outstanding;
  }

  std::shared_ptr<const io_object> _object;
  owned_span _scratch;
  read_plan _plan;
  mutable std::mutex _mutex;
  staged_result _result;
  std::vector<std::size_t> _remaining;
  std::size_t _outstanding{0};
  bool _error_is_failure{false};
};

}  // namespace cucascade::io
