/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <cstddef>
#include <limits>

namespace cucascade {
namespace memory {

/**
 * @brief Optional settings of a `pinned_host_pool_memory_resource`, fixed at construction.
 *
 * The defaults keep every freed byte for reuse and grow the pool only on demand.
 */
struct pinned_host_pool_options {
  /**
   * @brief The idle bytes the pool keeps; when a stream, event or device is synchronized, the
   *        driver tries to return idle memory above it to the operating system.
   *
   * 0 is legal: each synchronization then tries to release all idle memory. The driver releases
   * only memory it can safely release, so the pool may keep more than the threshold.
   */
  std::size_t release_threshold = std::numeric_limits<std::size_t>::max();

  /**
   * @brief The bytes reserved at construction, so the first allocations do not pay for growing the
   *        pool.
   *
   * At most `max_pool_bytes` and at most `release_threshold`. The driver may reserve more; because
   * it releases whole growth steps, a later synchronization may release any idle step that pushes
   * reserved memory above `release_threshold`, including the pre-grown step itself.
   */
  std::size_t initial_pool_bytes = 0;
};

}  // namespace memory
}  // namespace cucascade
