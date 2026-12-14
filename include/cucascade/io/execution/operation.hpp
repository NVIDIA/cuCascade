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

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cucascade::io {

/**
 * @brief The shared state of one submitted operation: its result, its waiters and its cancel flag.
 *
 * Unlike a @c semi_future it has any number of consumers: every holder of the pointer can wait,
 * read the result and register a callback.  The result is set exactly once and never changes.
 *
 * Callbacks run on the thread that completes the operation (usually a backend driver), or inline
 * in @ref on_complete when the operation completed already -- which can be before the submitting
 * call returns, so prepare whatever a callback needs before submitting.  A callback must not
 * block on work that needs the completing driver.
 */
template <class Result>
class io_operation {
 public:
  using callback = std::function<void(Result const&)>;

  io_operation()                               = default;
  io_operation(io_operation const&)            = delete;
  io_operation& operator=(io_operation const&) = delete;

  /// Whether the result is set.
  [[nodiscard]] bool ready() const noexcept { return _ready.load(std::memory_order_acquire); }

  /// Block until the result is set or @p timeout passes.  @return whether it is set.
  template <class Rep, class Period>
  [[nodiscard]] bool wait_for(std::chrono::duration<Rep, Period> timeout) const
  {
    if (ready()) { return true; }
    std::unique_lock lock(_mutex);
    return _changed.wait_for(lock, timeout, [&] { return _result.has_value(); });
  }

  /// The result.  @throws std::logic_error if the operation has not completed.
  [[nodiscard]] Result const& result() const
  {
    if (!ready()) { throw std::logic_error("io_operation: result read before completion"); }
    return *_result;
  }

  /**
   * @brief Run @p fn with the result once it is set.
   *
   * Runs inline when the operation already completed.  Any number of callbacks may be registered;
   * they run in registration order.
   */
  void on_complete(callback fn)
  {
    {
      std::lock_guard lock(_mutex);
      if (!_result.has_value()) {
        _callbacks.push_back(std::move(fn));
        return;
      }
    }
    fn(*_result);
  }

  /**
   * @brief Withdraw interest.
   *
   * Physical operations not issued yet are dropped and reported as cancelled.  Ones already on
   * the transport run to their end (the transport may still write into the storage, which the
   * operation keeps alive), so the result still arrives and still says which extents are valid.
   */
  void cancel() noexcept
  {
    if (_cancel.exchange(true, std::memory_order_acq_rel)) { return; }
    std::function<void()> hook;
    {
      std::lock_guard lock(_mutex);
      hook = _cancel_hook;
    }
    if (hook) { hook(); }
  }

  [[nodiscard]] bool cancel_requested() const noexcept
  {
    return _cancel.load(std::memory_order_acquire);
  }

  // ---- producer side --------------------------------------------------------------------------

  /// Set the result and run the callbacks.  @return false if a result was set before.
  bool complete(Result result)
  {
    std::vector<callback> callbacks;
    {
      std::lock_guard lock(_mutex);
      if (_result.has_value()) { return false; }
      _result.emplace(std::move(result));
      _ready.store(true, std::memory_order_release);
      callbacks.swap(_callbacks);
      _cancel_hook = nullptr;
    }
    _changed.notify_all();
    for (auto& fn : callbacks) {
      fn(*_result);
    }
    return true;
  }

  /// Let the producer learn about a cancellation (to wake its driver).  Runs at most once, on the
  /// cancelling thread; set it before the operation is visible to anyone who could cancel it.
  void set_cancel_hook(std::function<void()> hook)
  {
    std::lock_guard lock(_mutex);
    _cancel_hook = std::move(hook);
  }

 private:
  mutable std::mutex _mutex;
  mutable std::condition_variable _changed;
  std::optional<Result> _result;
  std::vector<callback> _callbacks;
  std::function<void()> _cancel_hook;
  std::atomic<bool> _ready{false};
  std::atomic<bool> _cancel{false};
};

}  // namespace cucascade::io
