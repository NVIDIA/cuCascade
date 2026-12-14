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
#include <cucascade/io/execution/staged_result.hpp>
#include <cucascade/io/execution/storage.hpp>
#include <cucascade/io/range.hpp>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

/**
 * @file read_handle.hpp
 * @brief The public I/O handle: one split's interest in ranges of one source.
 *
 * A handle registers ranges, attaches storage, starts reads, promotes speculative work to demand,
 * observes coverage per extent and cancels its interest.  Handles of the same object generation
 * share extents through a @c read_registry: each extent has one producer claim, its completed
 * storage is immutable and shared, and every consumer takes its own pin before use.
 *
 * | Extent when demand arrives | What @ref read_handle::promote does |
 * |---|---|
 * | unstarted, or only queued for speculation | demand takes the claim; the speculative producer
 * finds nothing left to issue and backs out | | reading | nothing: the operation keeps its driver
 * and its claim, and this handle joins it | | ready | nothing: pin it | | failed | demand takes the
 * claim again, while the extent has attempts left |
 *
 * A handle never waits for a whole producer: it settles when its own extents did.
 */

namespace cucascade::io {

class read_registry;

/// One generation of an object: what extents are indexed by.  Two opens of a path whose bytes
/// may differ must not share a generation (use the validation tag, or the open generation).
struct object_generation {
  std::string id;
  std::uint64_t generation{0};

  [[nodiscard]] friend bool operator==(object_generation const&,
                                       object_generation const&) noexcept = default;
  [[nodiscard]] friend bool operator<(object_generation const& lhs,
                                      object_generation const& rhs) noexcept
  {
    return lhs.generation != rhs.generation ? lhs.generation < rhs.generation : lhs.id < rhs.id;
  }
};

/// Where one extent is on its way to being readable.
enum class extent_phase : std::uint8_t {
  unstarted,  ///< nobody produces it
  queued,     ///< claimed by a producer, not submitted to a context yet
  reading,    ///< submitted: on a driver, with storage attached
  ready,      ///< every byte is in shared storage
  failed,     ///< the last attempt failed; see @c read_handle::promote
};

/// What a claim on an extent is for.
enum class claim_kind : std::uint8_t { none, speculative, demand };

/// One extent as a handle sees it.
struct extent_view {
  range file;
  extent_phase phase{extent_phase::unstarted};
  claim_kind claim{claim_kind::none};
  bool mine{false};  ///< this handle holds the producer claim
};

/// Coverage of a handle's extents, counted at one instant.
struct handle_coverage {
  std::size_t extents{0};
  std::size_t unstarted{0};
  std::size_t queued{0};
  std::size_t reading{0};
  std::size_t ready{0};
  std::size_t failed{0};
  std::size_t mine{0};  ///< extents this handle must issue (claimed by it, not submitted)
  std::size_t total_bytes{0};
  std::size_t ready_bytes{0};

  /// Every extent is readable.
  [[nodiscard]] constexpr bool complete() const noexcept { return ready == extents; }
  /// Nothing is in flight and nothing waits for a producer other than this handle.
  [[nodiscard]] constexpr bool settled() const noexcept { return ready + failed == extents; }
};

namespace detail {

struct handle_state;

struct extent_entry {
  extent_phase phase{extent_phase::unstarted};
  claim_kind claim{claim_kind::none};
  std::uint64_t producer{0};  ///< id of the handle holding the claim, or 0
  owned_span storage;         ///< attached while reading, shared once ready
  range file;                 ///< the bytes the extent holds (cut at the end of the object)
  std::exception_ptr error;
  std::size_t attempts{0};
  bool orphan{false};  ///< its last subscriber left while it was reading
  std::vector<std::weak_ptr<handle_state>> watchers;
};

struct handle_state {
  std::uint64_t id{0};
  object_generation object;
  std::vector<std::size_t> extents;  ///< extent indices, sorted and unique
  std::vector<std::function<void()>> on_settled;
  std::condition_variable changed;
  bool cancelled{false};
};

}  // namespace detail

/**
 * @brief Transient index of extents by object generation and range.
 *
 * An extent exists while a handle subscribes to it and is dropped with its last subscriber:
 * nothing here outlives the splits that asked for it, which is the @c prefetch policy (query-owned
 * blocks, returned after use).  Storage that consumers pinned stays valid after the extent is
 * dropped, until their copies retired.
 *
 * Thread safety: every member of the registry and of its handles may be called from any thread.
 * Callbacks run outside the registry's lock.
 */
class read_registry : public std::enable_shared_from_this<read_registry> {
 public:
  /**
   * @param extent_bytes granularity of sharing: extent @c k of an object is its bytes
   *        <tt>[k * extent_bytes, (k + 1) * extent_bytes)</tt>.  Use the staging block size, so
   *        one block holds one extent and adjacent extents fuse into one physical read.
   * @param max_attempts times an extent may be issued before a failure is final
   */
  [[nodiscard]] static std::shared_ptr<read_registry> create(std::size_t extent_bytes,
                                                             std::size_t max_attempts = 2)
  {
    return std::shared_ptr<read_registry>(new read_registry(extent_bytes, max_attempts));
  }

  read_registry(read_registry const&)            = delete;
  read_registry& operator=(read_registry const&) = delete;

  [[nodiscard]] std::size_t extent_bytes() const noexcept { return _extent_bytes; }

  /// Extents the registry tracks right now.  Zero once every handle is gone.
  [[nodiscard]] std::size_t tracked_extents() const
  {
    std::lock_guard lock(_mutex);
    std::size_t count = 0;
    for (auto const& [object, table] : _objects) {
      count += table.size();
    }
    return count;
  }

 private:
  friend class read_handle;

  read_registry(std::size_t extent_bytes, std::size_t max_attempts)
    : _extent_bytes(std::max<std::size_t>(extent_bytes, 1)),
      _max_attempts(std::max<std::size_t>(max_attempts, 1))
  {
  }

  using table = std::map<std::size_t, detail::extent_entry>;

  [[nodiscard]] range range_of(std::size_t index, std::size_t object_size) const noexcept
  {
    auto const begin = index * _extent_bytes;
    auto const end   = std::min(begin + _extent_bytes, object_size);
    return range{begin, end > begin ? end - begin : 0};
  }

  /// Whether every extent of @p handle is ready or failed.  Caller holds @c _mutex.
  [[nodiscard]] bool settled_locked(detail::handle_state const& handle) const
  {
    auto const found = _objects.find(handle.object);
    if (found == _objects.end()) { return true; }
    for (auto index : handle.extents) {
      auto const entry = found->second.find(index);
      if (entry == found->second.end()) { continue; }
      if (entry->second.phase != extent_phase::ready &&
          entry->second.phase != extent_phase::failed) {
        return false;
      }
    }
    return true;
  }

  /// Collect the watchers of @p entry for a notification.  Caller holds @c _mutex.
  static void collect_watchers(detail::extent_entry const& entry,
                               std::vector<std::shared_ptr<detail::handle_state>>& out)
  {
    for (auto const& watcher : entry.watchers) {
      if (auto alive = watcher.lock()) {
        if (std::find(out.begin(), out.end(), alive) == out.end()) { out.push_back(alive); }
      }
    }
  }

  /// Wake waiters of @p handles and run the callbacks of those that settled.
  void notify(std::vector<std::shared_ptr<detail::handle_state>> const& handles)
  {
    for (auto const& handle : handles) {
      std::vector<std::function<void()>> callbacks;
      {
        std::lock_guard lock(_mutex);
        if (!handle->cancelled && settled_locked(*handle)) { callbacks.swap(handle->on_settled); }
      }
      handle->changed.notify_all();
      for (auto& fn : callbacks) {
        try {
          fn();
        } catch (...) {  // one consumer's failure must not keep the others from being told
        }
      }
    }
  }

  std::size_t const _extent_bytes;
  std::size_t const _max_attempts;
  mutable std::mutex _mutex;
  std::map<object_generation, table> _objects;
  std::uint64_t _next_id{1};
};

/**
 * @brief One split's interest in ranges of one source.  Move-only; destroying it cancels.
 */
class read_handle {
 public:
  read_handle() noexcept = default;

  /**
   * @brief Register interest in @p ranges of @p object.
   *
   * @param object_size size of the object if known: extents are cut at it
   */
  read_handle(std::shared_ptr<read_registry> registry,
              object_generation object,
              std::span<range const> ranges,
              std::size_t object_size = std::numeric_limits<std::size_t>::max())
    : _registry(std::move(registry)),
      _state(std::make_shared<detail::handle_state>()),
      _object_size(object_size)
  {
    _state->object = std::move(object);
    {
      std::lock_guard lock(_registry->_mutex);
      _state->id = _registry->_next_id++;
    }
    for (auto const& wanted : ranges) {
      add(wanted);
    }
  }

  read_handle(read_handle&& other) noexcept
    : _registry(std::move(other._registry)),
      _state(std::move(other._state)),
      _object_size(other._object_size)
  {
  }
  read_handle& operator=(read_handle&& other) noexcept
  {
    if (this != &other) {
      cancel();
      _registry    = std::move(other._registry);
      _state       = std::move(other._state);
      _object_size = other._object_size;
    }
    return *this;
  }
  read_handle(read_handle const&)            = delete;
  read_handle& operator=(read_handle const&) = delete;
  ~read_handle() { cancel(); }

  [[nodiscard]] explicit operator bool() const noexcept { return _state != nullptr; }

  /// Register interest in one more range.
  void add(range wanted)
  {
    if (_state == nullptr || wanted.empty()) { return; }
    auto const extent_bytes = _registry->_extent_bytes;
    auto const end          = std::min(wanted.end(), _object_size);
    if (wanted.offset >= end) { return; }
    auto const first = wanted.offset / extent_bytes;
    auto const last  = (end - 1) / extent_bytes;
    std::lock_guard lock(_registry->_mutex);
    auto& table = _registry->_objects[_state->object];
    for (auto index = first; index <= last; ++index) {
      auto const at = std::lower_bound(_state->extents.begin(), _state->extents.end(), index);
      if (at != _state->extents.end() && *at == index) { continue; }
      _state->extents.insert(at, index);
      auto& entry = table[index];
      if (entry.watchers.empty() && entry.phase == extent_phase::unstarted) {
        entry.file = _registry->range_of(index, _object_size);
      }
      entry.watchers.push_back(_state);
    }
  }

  /// The handle's extents, in file order.
  [[nodiscard]] std::vector<extent_view> extents() const
  {
    std::vector<extent_view> out;
    if (_state == nullptr) { return out; }
    std::lock_guard lock(_registry->_mutex);
    auto const& table = _registry->_objects[_state->object];
    out.reserve(_state->extents.size());
    for (auto index : _state->extents) {
      auto const& entry = table.at(index);
      out.push_back(
        extent_view{entry.file, entry.phase, entry.claim, entry.producer == _state->id});
    }
    return out;
  }

  /// Count the handle's extents by phase.
  [[nodiscard]] handle_coverage observe() const
  {
    handle_coverage out;
    for (auto const& view : extents()) {
      ++out.extents;
      out.total_bytes += view.file.size;
      switch (view.phase) {
        case extent_phase::unstarted: ++out.unstarted; break;
        case extent_phase::queued:
          ++out.queued;
          if (view.mine) { ++out.mine; }
          break;
        case extent_phase::reading: ++out.reading; break;
        case extent_phase::ready:
          ++out.ready;
          out.ready_bytes += view.file.size;
          break;
        case extent_phase::failed: ++out.failed; break;
      }
    }
    return out;
  }

  /**
   * @brief Claim, as @p kind, the extents nobody produces yet.
   *
   * At most <tt>max_extents</tt> of them, in file order.  A speculative producer calls this when
   * it is published and submits later, once it borrowed capacity; a claim it has not submitted
   * can be taken over by demand (@ref promote).
   *
   * @return extents now claimed by this handle and not submitted.
   */
  std::size_t claim(claim_kind kind,
                    std::size_t max_extents = std::numeric_limits<std::size_t>::max())
  {
    if (_state == nullptr || kind == claim_kind::none) { return 0; }
    std::lock_guard lock(_registry->_mutex);
    auto& table       = _registry->_objects[_state->object];
    std::size_t mine  = 0;
    std::size_t taken = 0;
    for (auto index : _state->extents) {
      auto& entry = table.at(index);
      if (entry.phase == extent_phase::unstarted && taken < max_extents) {
        entry.phase    = extent_phase::queued;
        entry.claim    = kind;
        entry.producer = _state->id;
        ++taken;
      }
      if (entry.phase == extent_phase::queued && entry.producer == _state->id) { ++mine; }
    }
    return mine;
  }

  /**
   * @brief Take over for demand everything of this handle that is not on a driver yet.
   *
   * Unstarted extents, extents a speculative producer claimed but has not submitted, and failed
   * extents with attempts left become this handle's to issue.  Extents being read keep their
   * driver and producer; ready ones are untouched.
   *
   * @return extents this handle must now issue (see @ref start).
   */
  std::size_t promote()
  {
    if (_state == nullptr) { return 0; }
    std::lock_guard lock(_registry->_mutex);
    auto& table      = _registry->_objects[_state->object];
    std::size_t mine = 0;
    for (auto index : _state->extents) {
      auto& entry = table.at(index);
      bool const retry =
        entry.phase == extent_phase::failed && entry.attempts < _registry->_max_attempts;
      bool const unissued =
        entry.phase == extent_phase::unstarted ||
        (entry.phase == extent_phase::queued && entry.claim != claim_kind::demand);
      if (retry || unissued) {
        entry.phase    = extent_phase::queued;
        entry.claim    = claim_kind::demand;
        entry.producer = _state->id;
        entry.error    = nullptr;
      }
      if (entry.phase == extent_phase::queued && entry.producer == _state->id) { ++mine; }
    }
    return mine;
  }

  /**
   * @brief Attach storage to this handle's claimed extents and submit them.
   *
   * Takes the claimed extents in file order, one block of @p window each, as many as the window
   * has blocks; the rest stay claimed for a later call with another (or the drained) window.
   * Adjacent extents go to adjacent blocks, so the context fuses them into one physical read.
   * The extents are marked as being read before the submission, because the result can arrive
   * inline; it is published to every subscriber as it arrives.
   *
   * @param lease the lease to read under, or an empty reference for an unleased read of
   *              @p unleased_traffic
   * @return the operation, to observe execution coming back; null when this handle has nothing
   *         to issue (a late borrower whose claim was promoted away backs out here).
   * @throws std::invalid_argument if a block of @p window cannot hold an extent
   */
  [[nodiscard]] std::shared_ptr<rx_operation> start(
    rx_context& context,
    lease_ref const& lease,
    backed_window const& window,
    std::shared_ptr<const io_object> object = {},
    traffic_class unleased_traffic          = traffic_class::legacy)
  {
    if (_state == nullptr) { return nullptr; }
    if (window.block_bytes() < _registry->_extent_bytes) {
      throw std::invalid_argument("read_handle::start: a window block cannot hold an extent");
    }
    rx_request request;
    request.object = std::move(object);
    std::vector<std::size_t> issued;
    {
      std::lock_guard lock(_registry->_mutex);
      auto& table = _registry->_objects[_state->object];
      for (auto index : _state->extents) {
        if (issued.size() == window.blocks()) { break; }
        auto& entry = table.at(index);
        if (entry.phase != extent_phase::queued || entry.producer != _state->id) { continue; }
        entry.phase   = extent_phase::reading;
        entry.storage = window.spans()[issued.size()].subspan(0, entry.file.size);
        ++entry.attempts;
        rx_extent extent;
        extent.file    = entry.file;
        extent.storage = entry.storage;
        extent.tag     = index;
        request.extents.push_back(std::move(extent));
        issued.push_back(index);
      }
    }
    if (issued.empty()) { return nullptr; }

    auto registry = _registry;
    auto key      = _state->object;
    std::shared_ptr<rx_operation> operation;
    try {
      operation = lease.valid() ? context.submit(lease, std::move(request))
                                : context.submit_unleased(std::move(request), unleased_traffic);
    } catch (...) {
      // Nothing was accepted: the extents go back to being claimed and unsubmitted.
      std::lock_guard lock(registry->_mutex);
      auto& table = registry->_objects[key];
      for (auto index : issued) {
        auto& entry = table.at(index);
        entry.phase = extent_phase::queued;
        entry.storage.reset();
        --entry.attempts;
      }
      throw;
    }
    // One producer callback publishes the outcome to the shared extents and wakes subscribers.
    operation->on_complete(
      [registry, key](staged_result const& result) { publish(*registry, key, result); });
    return operation;
  }

  /// Give up claims that were not submitted.  @return extents released.
  std::size_t unclaim()
  {
    if (_state == nullptr) { return 0; }
    std::vector<std::shared_ptr<detail::handle_state>> watchers;
    std::size_t released = 0;
    {
      std::lock_guard lock(_registry->_mutex);
      auto& table = _registry->_objects[_state->object];
      for (auto index : _state->extents) {
        auto& entry = table.at(index);
        if (entry.phase == extent_phase::queued && entry.producer == _state->id) {
          entry.phase    = extent_phase::unstarted;
          entry.claim    = claim_kind::none;
          entry.producer = 0;
          ++released;
          read_registry::collect_watchers(entry, watchers);
        }
      }
    }
    _registry->notify(watchers);
    return released;
  }

  /**
   * @brief Pin what is ready: the handle's readable extents with shared ownership of their
   *        storage.
   *
   * Each call is the caller's own pin: the storage stays valid for as long as the returned
   * extents (or copies of their spans) live, whatever happens to the handle or the registry.
   */
  [[nodiscard]] std::vector<staged_extent> pin() const
  {
    std::vector<staged_extent> out;
    if (_state == nullptr) { return out; }
    std::lock_guard lock(_registry->_mutex);
    auto const& table = _registry->_objects[_state->object];
    for (auto index : _state->extents) {
      auto const& entry = table.at(index);
      if (entry.phase != extent_phase::ready) { continue; }
      staged_extent staged;
      staged.file    = entry.file;
      staged.storage = entry.storage;
      staged.tag     = index;
      staged.status  = extent_status::valid;
      out.push_back(std::move(staged));
    }
    return out;
  }

  /// The first failure among the handle's extents, or null.
  [[nodiscard]] std::exception_ptr error() const
  {
    if (_state == nullptr) { return nullptr; }
    std::lock_guard lock(_registry->_mutex);
    auto const& table = _registry->_objects[_state->object];
    for (auto index : _state->extents) {
      auto const& entry = table.at(index);
      if (entry.phase == extent_phase::failed) { return entry.error; }
    }
    return nullptr;
  }

  /// Run @p fn once every extent of this handle is ready or failed; at once if that is so now.
  void on_settled(std::function<void()> fn)
  {
    if (_state == nullptr) { return; }
    {
      std::lock_guard lock(_registry->_mutex);
      if (!_registry->settled_locked(*_state)) {
        _state->on_settled.push_back(std::move(fn));
        return;
      }
    }
    fn();
  }

  /// Block until every extent of this handle is ready or failed, or @p timeout passes.
  template <class Rep, class Period>
  [[nodiscard]] bool wait_for(std::chrono::duration<Rep, Period> timeout) const
  {
    if (_state == nullptr) { return true; }
    std::unique_lock lock(_registry->_mutex);
    return _state->changed.wait_for(
      lock, timeout, [&] { return _registry->settled_locked(*_state); });
  }

  /**
   * @brief Drop this handle's interest.
   *
   * Extents nobody else subscribes to are dropped: unissued ones at once, ones being read when
   * their operation ends (it keeps their storage alive until then).  A claim this handle held on
   * an extent others still want is released, and they are told, so one of them can take it.
   */
  void cancel() noexcept
  {
    if (_state == nullptr) { return; }
    std::vector<std::shared_ptr<detail::handle_state>> watchers;
    std::vector<owned_span> dropped;  // released after the lock: returning a block notifies
    try {
      std::lock_guard lock(_registry->_mutex);
      _state->cancelled = true;
      _state->on_settled.clear();
      auto const found = _registry->_objects.find(_state->object);
      if (found != _registry->_objects.end()) {
        auto& table = found->second;
        for (auto index : _state->extents) {
          auto const at = table.find(index);
          if (at == table.end()) { continue; }
          auto& entry = at->second;
          std::erase_if(entry.watchers, [&](std::weak_ptr<detail::handle_state> const& watcher) {
            auto const alive = watcher.lock();
            return alive == nullptr || alive == _state;
          });
          if (entry.watchers.empty()) {
            if (entry.phase == extent_phase::reading) {
              entry.orphan = true;  // dropped when its operation publishes
            } else {
              dropped.push_back(std::move(entry.storage));
              table.erase(at);
            }
            continue;
          }
          if (entry.phase == extent_phase::queued && entry.producer == _state->id) {
            entry.phase    = extent_phase::unstarted;
            entry.claim    = claim_kind::none;
            entry.producer = 0;
            read_registry::collect_watchers(entry, watchers);
          }
        }
        if (table.empty()) { _registry->_objects.erase(found); }
      }
    } catch (...) {  // out of memory while collecting: the extents stay until the registry goes
    }
    dropped.clear();
    auto registry = std::move(_registry);
    _state.reset();
    try {
      registry->notify(watchers);
    } catch (...) {
    }
  }

 private:
  /// Publish the outcome of a read to the shared extents.
  static void publish(read_registry& registry,
                      object_generation const& key,
                      staged_result const& result)
  {
    std::vector<std::shared_ptr<detail::handle_state>> watchers;
    std::vector<owned_span> dropped;
    {
      std::lock_guard lock(registry._mutex);
      auto const found = registry._objects.find(key);
      if (found != registry._objects.end()) {
        auto& table = found->second;
        for (auto const& staged : result.extents) {
          auto const at = table.find(static_cast<std::size_t>(staged.tag));
          if (at == table.end()) { continue; }
          auto& entry = at->second;
          if (entry.phase != extent_phase::reading) { continue; }
          if (entry.orphan) {
            dropped.push_back(std::move(entry.storage));
            table.erase(at);
            continue;
          }
          if (staged.valid()) {
            entry.phase = extent_phase::ready;
            entry.file  = staged.file;
          } else {
            // Unwritten or partly written bytes are never published.
            entry.phase = extent_phase::failed;
            entry.error = staged.error != nullptr ? staged.error : result.error;
            dropped.push_back(std::move(entry.storage));
          }
          entry.claim    = claim_kind::none;
          entry.producer = 0;
          read_registry::collect_watchers(entry, watchers);
        }
        if (table.empty()) { registry._objects.erase(found); }
      }
    }
    dropped.clear();
    registry.notify(watchers);
  }

  std::shared_ptr<read_registry> _registry;
  std::shared_ptr<detail::handle_state> _state;
  std::size_t _object_size{std::numeric_limits<std::size_t>::max()};
};

}  // namespace cucascade::io
