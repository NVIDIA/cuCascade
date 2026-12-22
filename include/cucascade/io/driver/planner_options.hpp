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

#include <cstddef>

namespace cucascade::io::driver {

/// Bytes that are in pinned host memory already, and the device memory they go to.
struct host_copy {
  std::byte const* from{nullptr};
  std::byte* to{nullptr};
  std::size_t size{0};
};

/**
 * @brief The staging the requests of one job may hold at once.
 *
 * A device planner counts the staging of the chunks of every request that names the budget, and
 * starts no further chunk of them while `held` has reached `cap`, but for one chunk of a block:
 * a request is never stopped for want of budget, only slowed.  Requests that share a budget go
 * to one planner, whose worker is the only thread that touches `held`.
 */
struct staging_budget {
  std::size_t cap{0};   ///< bytes
  std::size_t held{0};  ///< bytes out in chunks now: the planner's
};

}  // namespace cucascade::io::driver
