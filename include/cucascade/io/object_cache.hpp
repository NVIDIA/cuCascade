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

#include <cucascade/io/types.hpp>

#include <cstddef>
#include <exception>
#include <functional>
#include <future>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace cucascade::io {

/**
 * @brief Remembers opened @c io_object handles by path, so opening an object a second time needs
 * no request.
 *
 * Opening an object-store object resolves its size, its version tag and, for a parquet file, its
 * footer, with one request. A scan opens the same files for every query, so without this the
 * request is paid again by each one. A kept handle also keeps its version tag, which the
 * prefetching cache needs to share cached chunks between opens: an object opened with only a known
 * size has no tag, and its chunks are cached for that open alone.
 *
 * A handle can hold memory of its own, such as the footer bytes an open fetched. The cache counts
 * that memory with a caller-supplied measure and keeps it within a byte budget, dropping the least
 * recently used handles beyond it; a dropped path is opened again on its next use.
 *
 * A kept handle is not checked against the store when it is found again. The caller finds out that
 * an object changed when a read on its handle fails, and then calls @ref forget so the next open
 * asks the store.
 *
 * Thread-safe.
 */
class object_cache {
 public:
  /// Bytes a handle holds, for the budget.
  using measure_fn = std::function<std::size_t(io_object const&)>;
  /// Whether an opened handle may be kept.
  using keep_fn = std::function<bool(io_object const&)>;

  /**
   * @param max_retained_bytes Budget for the bytes the kept handles hold, by @p measure. Handles
   * beyond it are dropped, least recently used first.
   * @param measure Bytes a handle holds. Null counts every handle as 0 bytes.
   * @param keep Whether an opened handle may be kept. One it refuses is returned to the callers
   * that opened it and is neither measured nor kept, so it drops no other handle. Null keeps every
   * handle.
   */
  explicit object_cache(std::size_t max_retained_bytes = std::numeric_limits<std::size_t>::max(),
                        measure_fn measure             = {},
                        keep_fn keep                   = {})
    : _max_retained_bytes(max_retained_bytes), _measure(std::move(measure)), _keep(std::move(keep))
  {
  }

  /**
   * @brief The handle kept for @p path, opening it with @p open on the first call.
   *
   * Concurrent first calls for one path share one call of @p open. If it throws or returns null,
   * every one of them throws and nothing is kept, so a later call opens again.
   */
  template <typename Open>
  std::shared_ptr<io_object> find_or_open(std::string const& path, Open&& open)
  {
    std::promise<std::shared_ptr<io_object>> opening;
    std::shared_future<std::shared_ptr<io_object>> opened;
    {
      std::lock_guard lock(_mutex);
      if (auto const it = _objects.find(path); it != _objects.end()) {
        if (it->second.kept) { _lru.splice(_lru.begin(), _lru, it->second.lru); }
        opened = it->second.handle;
      } else {
        // Both allocations happen before anything is published.
        _lru.push_front(path);
        try {
          _objects.try_emplace(
            path,
            entry{.handle = opening.get_future().share(), .object = nullptr, .lru = _lru.begin()});
        } catch (...) {
          _lru.pop_front();
          throw;
        }
      }
    }
    if (opened.valid()) { return opened.get(); }

    std::shared_ptr<io_object> object;
    try {
      object = std::forward<Open>(open)();
      if (!object) { throw std::runtime_error("object_cache: opening " + path + " returned null"); }
    } catch (...) {
      {
        std::lock_guard lock(_mutex);
        auto const it = _objects.find(path);
        _lru.erase(it->second.lru);
        _objects.erase(it);
      }
      opening.set_exception(std::current_exception());
      throw;
    }
    // Waiters block on `opening`, so nothing may throw between the open and setting it.
    bool kept = true;
    try {
      kept = !_keep || _keep(*object);
    } catch (...) {
      kept = false;
    }
    if (!kept) {
      {
        std::lock_guard lock(_mutex);
        auto const it = _objects.find(path);
        _lru.erase(it->second.lru);
        _objects.erase(it);
      }
      opening.set_value(object);
      return object;
    }
    std::size_t bytes = 0;
    try {
      if (_measure) { bytes = _measure(*object); }
    } catch (...) {
      bytes = 0;
    }
    // Mark the handle kept before the waiters get it, so that a waiter whose read finds the object
    // changed can forget it.
    {
      std::lock_guard lock(_mutex);
      auto& entry  = _objects.find(path)->second;
      entry.object = object;
      entry.bytes  = bytes;
      entry.kept   = true;
      _retained_bytes += bytes;
      drop_beyond_budget();
    }
    opening.set_value(object);
    return object;
  }

  /// The handle kept for @p path, or null if none is kept or it is still being opened. Opens
  /// nothing.
  [[nodiscard]] std::shared_ptr<io_object> find(std::string const& path) const
  {
    std::lock_guard lock(_mutex);
    auto const it = _objects.find(path);
    if (it == _objects.end() || !it->second.kept) { return nullptr; }
    return it->second.object;
  }

  /**
   * @brief Stop keeping @p object for @p path, so the next call of @ref find_or_open opens it
   * again.
   *
   * Does nothing if the handle kept for @p path is another one, such as one opened after
   * @p object was dropped, or if it is still being opened.
   */
  void forget(std::string const& path, io_object const& object)
  {
    std::lock_guard lock(_mutex);
    auto const it = _objects.find(path);
    if (it == _objects.end() || !it->second.kept || it->second.object.get() != &object) { return; }
    _retained_bytes -= it->second.bytes;
    _lru.erase(it->second.lru);
    _objects.erase(it);
  }

  /// Number of handles kept or being opened.
  [[nodiscard]] std::size_t size() const
  {
    std::lock_guard lock(_mutex);
    return _objects.size();
  }

  /// Bytes the kept handles hold, by the measure given at construction.
  [[nodiscard]] std::size_t retained_bytes() const
  {
    std::lock_guard lock(_mutex);
    return _retained_bytes;
  }

 private:
  struct entry {
    std::shared_future<std::shared_ptr<io_object>> handle;
    std::shared_ptr<io_object> object;     // the opened handle, set together with `kept`
    std::list<std::string>::iterator lru;  // position in _lru, most recently used first
    std::size_t bytes{0};
    bool kept{false};  // false while the open runs: it cannot be dropped then
  };

  /// Drop the least recently used kept handles until the retained bytes fit the budget.
  void drop_beyond_budget() noexcept
  {
    auto it = _lru.end();
    while (_retained_bytes > _max_retained_bytes && it != _lru.begin()) {
      --it;
      auto const found = _objects.find(*it);
      if (!found->second.kept) { continue; }
      _retained_bytes -= found->second.bytes;
      _objects.erase(found);
      it = _lru.erase(it);
    }
  }

  std::size_t _max_retained_bytes;
  measure_fn _measure;
  keep_fn _keep;
  mutable std::mutex _mutex;
  std::list<std::string> _lru;
  std::unordered_map<std::string, entry> _objects;
  std::size_t _retained_bytes{0};
};

}  // namespace cucascade::io
