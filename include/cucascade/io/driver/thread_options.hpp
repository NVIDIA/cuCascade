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

#include <cucascade/exec/thread_util.hpp>

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cucascade::io::driver {

/**
 * @brief How a driver's worker thread runs.
 *
 * The worker applies it to itself once, when it starts.  A setting left empty keeps what the
 * thread inherited; one the system refuses (a real-time policy without the privilege, say) is
 * logged and skipped, and the driver runs without it.
 */
struct thread_options {
  /// Thread name, at most 15 characters.  Empty keeps the driver's own.
  std::string name{};
  /// CPUs the worker may run on, narrowed to those the process is allowed.  A worker spins while
  /// I/O is in flight, so give it a CPU on the NUMA node of the memory it fills.
  std::vector<int> cpus{};
  /// Nice value, -20 (most favoured) to 19.
  std::optional<int> niceness{};
  /// Scheduler class and priority, e.g. `{scheduling_policy::fifo, 10}`.
  std::optional<exec::thread_util::scheduling_info> scheduling{};

  /// Apply to the calling thread, naming it @p default_name when @ref name is empty.
  void apply(std::string_view default_name) const;
};

}  // namespace cucascade::io::driver
