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
  /**
   * @brief Move-only RAII registration keeping a @c notification_channel non-IDLE while held.
   *
   * A default-constructed or moved-from notifier is disengaged (@c bool(*this) == false) and all
   * operations on it are safe no-ops.
   */
  struct event_notifier {
    /**
     * @brief Constructs an @c event_notifier holding no Active Notifier registration.
     *
     * The resulting @c event_notifier is not associated with any @c notification_channel
     * (@c bool(*this) is @c false), and subsequent member calls on it are no-ops.
     */
    event_notifier() noexcept = default;

    /**
     * @brief Registers an Active Notifier on @p channel.
     *
     * Retains shared ownership of @p channel and increments its Active Notifier count so
     * @c notification_channel::scoped_waiter::wait() will not return
     * @c notification_channel::wait_status::IDLE while this @c event_notifier holds the
     * registration.
     *
     * @throw std::bad_weak_ptr if @p channel is not managed by a @c std::shared_ptr
     *
     * @param[in,out] channel The @c notification_channel on which to register an Active Notifier
     */
    explicit event_notifier(notification_channel& channel);

    event_notifier(event_notifier const&)            = delete;
    event_notifier& operator=(event_notifier const&) = delete;

    /**
     * @brief Transfers an Active Notifier registration from @p other.
     *
     * Moves ownership of the Active Notifier registration and the shared reference to
     * @c notification_channel from @p other without locking the @c notification_channel or changing
     * its Active Notifier count. Leaves @p other holding no registration.
     *
     * @param[in,out] other The @c event_notifier to transfer ownership from
     */
    event_notifier(event_notifier&& other) noexcept;

    /**
     * @brief Drops any held registration and transfers ownership from @p other.
     *
     * If this @c event_notifier holds an Active Notifier registration, drops it on its
     * @c notification_channel without posting a notification (waking any waiting
     * @c notification_channel::scoped_waiter with @c notification_channel::wait_status::IDLE if it
     * was the last Active Notifier). Transfers ownership from @p other and leaves @p other holding
     * no registration. Self-assignment is a no-op.
     *
     * @param[in,out] other The @c event_notifier to transfer ownership from
     * @return This @c event_notifier
     */
    event_notifier& operator=(event_notifier&& other) noexcept;

    /**
     * @brief Drops the Active Notifier registration, if one is held.
     *
     * If this @c event_notifier is registered with a @c notification_channel, drops its Active
     * Notifier registration without posting a notification. When this was the last Active Notifier
     * on the @c notification_channel, waiting @c notification_channel::scoped_waiter calls wake
     * with @c notification_channel::wait_status::IDLE.
     */
    ~event_notifier() noexcept;

    /**
     * @brief Checks whether this @c event_notifier holds an Active Notifier registration.
     *
     * @return @c true if this @c event_notifier is currently registered on a
     *         @c notification_channel, @c false otherwise
     */
    [[nodiscard]] explicit operator bool() const noexcept { return _channel != nullptr; }

    /**
     * @brief Drops the Active Notifier registration without posting a notification.
     *
     * Detaches this @c event_notifier from its @c notification_channel so @c bool(*this) becomes
     * @c false. When this was the last Active Notifier on the @c notification_channel, waiting
     * @c notification_channel::scoped_waiter calls wake with
     * @c notification_channel::wait_status::IDLE. Calling @c reset() when no registration is held
     * is a no-op.
     */
    void reset() noexcept;

    /**
     * @brief Posts a notification to the channel, waking all waiters.
     *
     * Safe no-op when disengaged. Concurrent @c post() calls on the same engaged notifier are
     * thread-safe; mutating operations (@c reset(), @c post_and_release(), move-assignment, and
     * destruction) require external synchronization.
     */
    void post() const noexcept;

    /**
     * @brief Atomically posts a notification and drops the active-notifier registration.
     *
     * Disengages this notifier so subsequent calls are no-ops. Performs both transitions under a
     * single channel lock, ensuring @c wait_status::NOTIFIED is observed before
     * @c wait_status::IDLE when this was the last active notifier.
     */
    void post_and_release() noexcept;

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
    [[nodiscard]] wait_status wait();

   private:
    std::shared_ptr<notification_channel> _channel;
    std::uint64_t _seen_notifications{0};
  };

  ~notification_channel();

  [[nodiscard]] std::unique_ptr<event_notifier> get_notifier();

  /// @brief Stop the channel; every current and future wait() returns SHUTDOWN.
  void shutdown() noexcept;

 private:
  void notify() noexcept;

  void notify_and_release() noexcept;

  void release_notifier() noexcept;

  void acquire_notifier() noexcept;

  mutable std::mutex _mutex;
  std::condition_variable _cv;
  std::uint64_t _n_notifications{0};
  std::size_t _n_active_notifiers{0};
  bool _is_running{true};
};

using event_notifier = notification_channel::event_notifier;

/**
 * @brief Non-copyable, non-movable RAII guard that calls @c event_notifier::post_and_release() on
 * destruction.
 */
struct notify_on_exit {
  /**
   * @brief Constructs a guard that takes ownership of @p notifier and posts and releases it on
   * destruction.
   *
   * @param notifier The @c event_notifier to post on destruction, or null for a no-op guard.
   */
  explicit notify_on_exit(std::unique_ptr<event_notifier> notifier) noexcept;
  notify_on_exit(notify_on_exit const&)            = delete;
  notify_on_exit& operator=(notify_on_exit const&) = delete;
  notify_on_exit(notify_on_exit&&)                 = delete;
  notify_on_exit& operator=(notify_on_exit&&)      = delete;

  /// @brief Calls @c event_notifier::post_and_release() on the held notifier, if non-null.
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
