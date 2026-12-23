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

#include <cucascade/io/driver/thread_options.hpp>
#include <cucascade/log/logging.hpp>

namespace cucascade::io::driver {

void thread_options::apply(std::string_view default_name) const
{
  namespace tu      = exec::thread_util;
  auto const called = name.empty() ? default_name : std::string_view{name};
  if (!tu::set_current_thread_name(called)) {
    CUCASCADE_LOG_WARN("io driver: cannot name the worker thread '{}'", called);
  }
  // Within the process's startup affinity, not the thread's: the worker inherits the affinity of
  // the thread that made the driver, which may be pinned to a single core of its own.
  if (!cpus.empty() && !tu::pin_current_thread_within_startup_affinity(cpus)) {
    CUCASCADE_LOG_WARN("io driver '{}': cannot set the CPU affinity", called);
  }
  if (niceness && !tu::set_current_thread_niceness(*niceness)) {
    CUCASCADE_LOG_WARN("io driver '{}': cannot set niceness {}", called, *niceness);
  }
  if (scheduling && !tu::set_current_thread_scheduling(scheduling->policy, scheduling->priority)) {
    CUCASCADE_LOG_WARN(
      "io driver '{}': cannot set scheduling priority {}", called, scheduling->priority);
  }
}

}  // namespace cucascade::io::driver
