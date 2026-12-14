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

#include <cucascade/io/execution/types.hpp>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

namespace cucascade::io {

/**
 * @brief A span of bytes together with whatever keeps it alive.
 *
 * The storage half of the execution contract: a context reads into (or writes from) the bytes and
 * never owns them.  Copying the span shares the owner, so the bytes stay valid until the last
 * copy of the span goes -- the transport's own reference is dropped when it has finished touching
 * them, which is why execution can be returned while a device copy still reads the bytes.
 *
 * A null @c owner is allowed for memory the submitter keeps alive itself until the operation and
 * every copy out of it have settled (the managed adapter does this for caller buffers).
 */
struct owned_span {
  std::uint8_t* data{nullptr};
  std::size_t size{0};
  std::shared_ptr<void> owner{};
  storage_placement placement{};

  owned_span() noexcept = default;
  owned_span(std::uint8_t* bytes,
             std::size_t length,
             std::shared_ptr<void> keep_alive = {},
             storage_placement where          = {}) noexcept
    : data(bytes), size(length), owner(std::move(keep_alive)), placement(where)
  {
  }

  [[nodiscard]] bool empty() const noexcept { return data == nullptr || size == 0; }

  /// The bytes [offset, offset + length) of this span, sharing its owner.
  [[nodiscard]] owned_span subspan(std::size_t offset, std::size_t length) const noexcept
  {
    assert(offset <= size && length <= size - offset);
    return owned_span{data + offset, length, owner, placement};
  }

  /// Drop this reference to the storage.
  void reset() noexcept
  {
    data = nullptr;
    size = 0;
    owner.reset();
  }
};

}  // namespace cucascade::io
