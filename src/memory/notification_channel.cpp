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

#include <cucascade/memory/notification_channel.hpp>

#include <cassert>

namespace cucascade {
namespace memory {

//===----------------------------------------------------------------------===//
// notification_channel::event_notifier
//===----------------------------------------------------------------------===//

notification_channel::event_notifier::event_notifier(notification_channel& channel)
  : _channel(channel.shared_from_this())
{
  _channel->acquire_notifier();
}

notification_channel::event_notifier::event_notifier(event_notifier&& other) noexcept
  : _channel(std::exchange(other._channel, nullptr))
{
}

notification_channel::event_notifier& notification_channel::event_notifier::operator=(
  event_notifier&& other) noexcept
{
  if (this == &other) { return *this; }
  auto old = std::exchange(_channel, std::exchange(other._channel, nullptr));
  if (old != nullptr) { old->release_notifier(); }
  return *this;
}

notification_channel::event_notifier::~event_notifier() noexcept
{
  if (_channel != nullptr) { _channel->release_notifier(); }
}

void notification_channel::event_notifier::reset() noexcept
{
  if (auto ch = std::exchange(_channel, nullptr)) { ch->release_notifier(); }
}

void notification_channel::event_notifier::post() const noexcept
{
  if (_channel != nullptr) { _channel->notify(); }
}

void notification_channel::event_notifier::post_and_release() noexcept
{
  if (auto ch = std::exchange(_channel, nullptr)) { ch->notify_and_release(); }
}

void notification_channel::acquire_notifier() noexcept
{
  std::scoped_lock lock(_mutex);
  ++_n_active_notifiers;
}

//===----------------------------------------------------------------------===//
// notification_channel::scoped_waiter
//===----------------------------------------------------------------------===//

notification_channel::scoped_waiter::scoped_waiter(notification_channel& channel)
  : _channel(channel.shared_from_this())
{
  std::scoped_lock lock(_channel->_mutex);
  _seen_notifications = _channel->_n_notifications;
}

notification_channel::wait_status notification_channel::scoped_waiter::wait()
{
  auto& ch = *_channel;
  std::unique_lock lock(ch._mutex);
  ch._cv.wait(lock, [&] {
    return ch._n_notifications != _seen_notifications || ch._n_active_notifiers == 0 ||
           !ch._is_running;
  });
  bool const notified =
    std::exchange(_seen_notifications, ch._n_notifications) != ch._n_notifications;
  return !ch._is_running ? wait_status::SHUTDOWN
         : (notified)    ? wait_status::NOTIFIED
                         : wait_status::IDLE;
}

//===----------------------------------------------------------------------===//
// notification_channel
//===----------------------------------------------------------------------===//

notification_channel::~notification_channel() { shutdown(); }

std::unique_ptr<notification_channel::event_notifier> notification_channel::get_notifier()
{
  return std::make_unique<event_notifier>(*this);
}

void notification_channel::shutdown() noexcept
{
  bool was_running = false;
  {
    std::scoped_lock lock(_mutex);
    was_running = std::exchange(_is_running, false);
  }
  if (was_running) { _cv.notify_all(); }
}

void notification_channel::notify() noexcept
{
  {
    std::scoped_lock lock(_mutex);
    ++_n_notifications;
  }
  _cv.notify_all();
}

void notification_channel::notify_and_release() noexcept
{
  {
    std::scoped_lock lock(_mutex);
    assert(_n_active_notifiers > 0);
    ++_n_notifications;
    --_n_active_notifiers;
  }
  _cv.notify_all();
}

void notification_channel::release_notifier() noexcept
{
  bool became_idle = false;
  {
    std::scoped_lock lock(_mutex);
    assert(_n_active_notifiers > 0);
    became_idle = (--_n_active_notifiers == 0);
  }
  if (became_idle) { _cv.notify_all(); }
}

//===----------------------------------------------------------------------===//
// notify_on_exit
//===----------------------------------------------------------------------===//

notify_on_exit::notify_on_exit(std::unique_ptr<event_notifier> notifier) noexcept
  : _notifier(std::move(notifier))
{
}

void notify_on_exit::set_notifier(std::unique_ptr<event_notifier> notifier) noexcept
{
  _notifier = std::move(notifier);
}

notify_on_exit::~notify_on_exit() noexcept
{
  if (_notifier) { _notifier->post_and_release(); }
}

}  // namespace memory
}  // namespace cucascade
