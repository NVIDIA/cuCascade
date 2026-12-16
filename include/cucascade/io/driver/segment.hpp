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

#include <cucascade/exec/function_ref.hpp>

#include <cstddef>
#include <cstdint>

namespace cucascade::io::driver {

/// One transfer between a file and memory.
struct segment {
  std::uint64_t offset{0};  ///< position in the file
  std::size_t size{0};      ///< bytes to move; when the request is done, the bytes moved
  void* buffer{nullptr};    ///< where they go to (a read) or come from (a write)
};

/**
 * @brief What a driver calls to say how much room it has.
 *
 * Called on the driver's worker thread at the end of every pass in which a transfer finished or
 * something came off the driver's queue: by then the worker has started every queued transfer
 * it has a slot for, and @p free_slots (one slot runs one segment) are left, possibly none.
 * The callee may enqueue from inside the call, and what it queues is started in the same pass;
 * it must not block or throw.
 *
 * Returning true asks for another call on the next pass even if nothing changes, and keeps the
 * worker awake until a call returns false: for a feeder that has work of its own to poll on the
 * worker's thread.
 */
using reap_hook = exec::function_ref<bool(std::size_t free_slots)>;

}  // namespace cucascade::io::driver
