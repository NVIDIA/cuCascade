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

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>

namespace cucascade {
namespace memory {

struct notification_channel : std::enable_shared_from_this<notification_channel> {
  struct event_notifier {
    explicit event_notifier(notification_channel& channel);
    ~event_notifier();

    void post();

   private:
    std::shared_ptr<notification_channel> _channel;
  };

  /// @brief Why scoped_waiter::wait() returned.
  enum class wait_status {
    IDLE,      ///< No notifier is active
    NOTIFIED,  ///< A notifier posted since the waiter was created or last returned NOTIFIED
    SHUTDOWN   ///< The channel was shut down
  };

  /**
   * @brief A blocking caller's view of the channel for the duration of one wait.
   *
   * Create the waiter before checking the condition being waited for, and call wait() each time
   * the check fails. A notification posted after the waiter was created is never lost, even when
   * it arrives between a failed check and the next wait(), and every waiter observes it.
   */
  class scoped_waiter {
   public:
    explicit scoped_waiter(notification_channel& channel);

    scoped_waiter(const scoped_waiter&)            = delete;
    scoped_waiter& operator=(const scoped_waiter&) = delete;
    scoped_waiter(scoped_waiter&&)                 = delete;
    scoped_waiter& operator=(scoped_waiter&&)      = delete;

    /**
     * @brief Block until a notifier posts (NOTIFIED), no notifier is active (IDLE), or the
     * channel shuts down (SHUTDOWN).
     */
    wait_status wait();

   private:
    std::shared_ptr<notification_channel> _channel;
    std::uint64_t _seen_notifications;
  };

  ~notification_channel();

  std::unique_ptr<event_notifier> get_notifier();

  /// @brief Stop the channel; every current and future wait() returns SHUTDOWN.
  void shutdown();

 private:
  void notify();

  void release_notifier();

  void acquire_notifier();

  mutable std::mutex _mutex;
  std::condition_variable _cv;
  std::uint64_t _n_notifications{0};
  std::size_t _n_active_notifiers{0};
  bool _is_running{true};
};

using event_notifier = notification_channel::event_notifier;

struct notify_on_exit {
  explicit notify_on_exit(std::unique_ptr<event_notifier> notifier) noexcept;
  ~notify_on_exit() noexcept;

  /**
   * @brief Replaces the @c event_notifier that @c notify_on_exit posts on destruction.
   *
   * Used by @c reserved_arena implementations that construct an unarmed arena before committing
   * reservation accounting and attach @p notifier only once the reservation succeeds. Replacing an
   * existing non-null notifier releases it without posting.
   *
   * @param notifier The @c event_notifier to post when this @c notify_on_exit is destroyed, or
   *        null to disarm notification.
   */
  void set_notifier(std::unique_ptr<event_notifier> notifier) noexcept;

 private:
  std::unique_ptr<event_notifier> _notifier;
};

}  // namespace memory
}  // namespace cucascade
