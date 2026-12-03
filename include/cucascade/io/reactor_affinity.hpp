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

#include <cucascade/cuda/stream.hpp>
#include <cucascade/exec/thread_util.hpp>

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace cucascade::io {

/// Settings applied once to each user-space worker of a reactor. Empty settings
/// inherit the pool's automatic placement and the thread's scheduling attributes.
struct reactor_thread_features {
  std::vector<int> cpus{};
  std::optional<int> niceness{};
  std::optional<exec::thread_util::scheduling_info> scheduling{};

  /// Narrow the inherited CPU mask and apply explicit scheduling settings.
  void apply(std::span<int const> default_cpus = {}) const;
};

/// Pick the worker profile for a pool index. An empty list inherits defaults.
[[nodiscard]] inline reactor_thread_features worker_features(
  std::span<reactor_thread_features const> profiles, std::size_t index)
{
  return profiles.empty() ? reactor_thread_features{} : profiles[index % profiles.size()];
}

/// A worker's CUDA ordinal (-1 for host only) and preferred host NUMA node.
struct reactor_affinity {
  int device{-1};
  int numa_node{-1};
};

/// NUMA node on which the submitting thread is executing, or -1 if unknown.
[[nodiscard]] int current_numa_node() noexcept;

/// NUMA node containing the current worker's entire CPU mask, or -1 when the
/// worker can migrate between nodes. Sample once after applying its placement.
[[nodiscard]] int current_worker_numa_node();

/// Resolve the owning GPU of a device buffer on the submitting thread. Managed
/// and mapped host memory follow the stream. An explicit stream must agree with
/// the device allocation it will access.
[[nodiscard]] int buffer_device(void const* data, ::cuda::stream_ref stream);

/// Look up the host node of a CUDA ordinal.
[[nodiscard]] reactor_affinity affinity_for_device(int device);

/// Place @p reactors_per_gpu workers on each GPU, round-robin in device order.
/// Empty @p devices discovers visible GPUs. With no GPU, create one host group.
[[nodiscard]] std::vector<reactor_affinity> plan_reactor_affinities(
  std::size_t reactors_per_gpu, std::span<int const> devices = {});

}  // namespace cucascade::io
