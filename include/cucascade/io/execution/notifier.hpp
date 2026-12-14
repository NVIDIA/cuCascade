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
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace cucascade::io {

namespace detail {

/// Subscriber list and generation of a @c capacity_notifier, shared with its subscriptions so
/// that one outliving the notifier stays safe to drop.
struct notifier_state {
  using callback = std::function<void(std::uint64_t generation)>;
  struct entry {
    callback fn;
    std::atomic<bool> alive{true};
  };
  using entry_list = std::vector<std::shared_ptr<entry>>;

  mutable std::mutex mutex;
  mutable std::condition_variable changed;
  std::atomic<std::uint64_t> generation{0};
  /// Replaced, never modified, so a notification iterates a list nothing else touches.
  std::shared_ptr<entry_list const> entries;

  void forget(std::shared_ptr<entry> const& gone) noexcept
  {
    try {
      std::lock_guard lock(mutex);
      if (entries == nullptr) { return; }
      auto next = std::make_shared<entry_list>();
      next->reserve(entries->size());
      for (auto const& e : *entries) {
        if (e != gone) { next->push_back(e); }
      }
      entries = std::move(next);
    } catch (...) {  // out of memory: the dead entry stays listed and is skipped
    }
  }
};

}  // namespace detail

/**
 * @brief Tells waiters that capacity came back.
 *
 * One notifier per kind of capacity: a context has one for execution return and a storage pool has
 * its own for storage return, so a waiter for one is not woken by the other.
 *
 * To wait without losing a wakeup: read @ref generation, try to take the capacity, and if that
 * fails wait for the generation to move past the value read (@ref wait_for_change), or subscribe
 * and recheck the generation after registering.
 *
 * Callbacks run on whatever thread returned the capacity, usually a backend driver.  They must not
 * block and must not submit work that needs that driver to return first.  A callback may subscribe
 * or unsubscribe.  After a subscription is dropped no new call starts, but one that is already
 * running on another thread may still finish: capture shared state, not references.
 */
class capacity_notifier {
 public:
  using callback = detail::notifier_state::callback;

  /// Drops its subscription on destruction.
  class subscription {
   public:
    subscription() noexcept = default;
    subscription(subscription&& other) noexcept
      : _owner(std::move(other._owner)), _entry(std::move(other._entry))
    {
      other._owner.reset();
      other._entry.reset();
    }
    subscription& operator=(subscription&& other) noexcept
    {
      if (this != &other) {
        reset();
        _owner = std::move(other._owner);
        _entry = std::move(other._entry);
        other._owner.reset();
        other._entry.reset();
      }
      return *this;
    }
    subscription(subscription const&)            = delete;
    subscription& operator=(subscription const&) = delete;
    ~subscription() { reset(); }

    [[nodiscard]] explicit operator bool() const noexcept { return _entry != nullptr; }

    void reset() noexcept
    {
      if (_entry == nullptr) { return; }
      _entry->alive.store(false, std::memory_order_release);
      if (auto owner = _owner.lock()) { owner->forget(_entry); }
      _entry.reset();
      _owner.reset();
    }

   private:
    friend class capacity_notifier;
    subscription(std::weak_ptr<detail::notifier_state> owner,
                 std::shared_ptr<detail::notifier_state::entry> e) noexcept
      : _owner(std::move(owner)), _entry(std::move(e))
    {
    }
    std::weak_ptr<detail::notifier_state> _owner;
    std::shared_ptr<detail::notifier_state::entry> _entry;
  };

  capacity_notifier() : _state(std::make_shared<detail::notifier_state>()) {}
  capacity_notifier(capacity_notifier const&)            = delete;
  capacity_notifier& operator=(capacity_notifier const&) = delete;

  /// Counts the times capacity came back.
  [[nodiscard]] std::uint64_t generation() const noexcept
  {
    return _state->generation.load(std::memory_order_acquire);
  }

  /// Call @p fn every time capacity comes back, until the subscription is dropped.
  [[nodiscard]] subscription subscribe(callback fn)
  {
    auto e = std::make_shared<detail::notifier_state::entry>();
    e->fn  = std::move(fn);
    {
      std::lock_guard lock(_state->mutex);
      auto next = _state->entries
                    ? std::make_shared<detail::notifier_state::entry_list>(*_state->entries)
                    : std::make_shared<detail::notifier_state::entry_list>();
      next->push_back(e);
      _state->entries = std::move(next);
    }
    return subscription{_state, std::move(e)};
  }

  /// Block until the generation differs from @p seen or @p timeout passes.
  /// @return whether it changed.
  template <class Rep, class Period>
  [[nodiscard]] bool wait_for_change(std::uint64_t seen,
                                     std::chrono::duration<Rep, Period> timeout) const
  {
    std::unique_lock lock(_state->mutex);
    return _state->changed.wait_for(
      lock, timeout, [&] { return _state->generation.load(std::memory_order_acquire) != seen; });
  }

  /// Record that capacity came back and tell everyone.  Allocates nothing.
  void notify() noexcept
  {
    std::shared_ptr<detail::notifier_state::entry_list const> entries;
    std::uint64_t generation = 0;
    {
      std::lock_guard lock(_state->mutex);
      generation = _state->generation.fetch_add(1, std::memory_order_acq_rel) + 1;
      entries    = _state->entries;
    }
    _state->changed.notify_all();
    if (entries == nullptr) { return; }
    for (auto const& e : *entries) {
      if (!e->alive.load(std::memory_order_acquire)) { continue; }
      try {
        e->fn(generation);
      } catch (...) {  // a waiter's failure must not reach the driver that returned the capacity
      }
    }
  }

 private:
  std::shared_ptr<detail::notifier_state> _state;
};

}  // namespace cucascade::io
