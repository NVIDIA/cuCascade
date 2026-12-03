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

#include <cucascade/error.hpp>
#include <cucascade/io/reactor_affinity.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/net_topology.hpp>
#include <cucascade/memory/topology_discovery.hpp>

#include <cuda_runtime_api.h>

#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <stdexcept>
#include <tuple>

namespace cucascade::io {

void reactor_thread_features::apply(std::span<int const> default_cpus) const
{
  namespace tu    = exec::thread_util;
  auto const mask = cpus.empty() ? default_cpus : std::span<int const>{cpus};
  if (!mask.empty() && !tu::narrow_current_thread_affinity(mask)) {
    CUCASCADE_LOG_WARN("cannot set reactor CPU affinity");
  }
  if (niceness && !tu::set_current_thread_niceness(*niceness)) {
    CUCASCADE_LOG_WARN("cannot set reactor niceness to {}", *niceness);
  }
  if (scheduling && !tu::set_current_thread_scheduling(scheduling->policy, scheduling->priority)) {
    CUCASCADE_LOG_WARN("cannot set reactor scheduling priority to {}", scheduling->priority);
  }
}

int current_numa_node() noexcept
{
  unsigned int node{};
  return syscall(SYS_getcpu, nullptr, &node, nullptr) == 0 ? static_cast<int>(node) : -1;
}

int current_worker_numa_node()
{
  int const node = current_numa_node();
  if (node < 0) return -1;
  auto const local   = memory::cpus_of_numa_node(node);
  auto const allowed = exec::thread_util::get_current_thread_affinity();
  bool const on_node = !allowed.empty() && std::ranges::all_of(allowed, [&](int cpu) {
    return std::find(local.begin(), local.end(), cpu) != local.end();
  });
  return on_node ? node : -1;
}

int buffer_device(void const* data, ::cuda::stream_ref stream)
{
  cudaPointerAttributes attributes{};
  CUCASCADE_CUDA_TRY(cudaPointerGetAttributes(&attributes, data));
  bool const explicit_stream = stream.get() != nullptr && stream.get() != cudaStreamPerThread &&
                               stream.get() != cudaStreamLegacy;
  if (!explicit_stream && attributes.type == cudaMemoryTypeDevice) return attributes.device;
  int device{};
  if (explicit_stream) {
    CUCASCADE_CUDA_TRY(cudaStreamGetDevice(stream.get(), &device));
    if (attributes.type == cudaMemoryTypeDevice && attributes.device != device) {
      throw std::invalid_argument("I/O buffer and stream belong to different GPUs");
    }
  } else {
    CUCASCADE_CUDA_TRY(cudaGetDevice(&device));
  }
  return device;
}

reactor_affinity affinity_for_device(int device)
{
  if (device >= 0) {
    for (auto const& gpu : memory::process_topology().gpus) {
      if (static_cast<int>(gpu.id) == device) return {device, gpu.numa_node};
    }
  }
  return {device, -1};
}

std::vector<reactor_affinity> plan_reactor_affinities(std::size_t reactors_per_gpu,
                                                      std::span<int const> devices)
{
  if (reactors_per_gpu == 0) throw std::invalid_argument("reactors per GPU must be positive");
  for (auto it = devices.begin(); it != devices.end(); ++it) {
    if (*it < 0 || std::find(devices.begin(), it, *it) != it)
      throw std::invalid_argument("reactor GPU ordinals must be distinct and nonnegative");
  }
  int visible{};
  if (devices.empty() && (cudaGetDeviceCount(&visible) != cudaSuccess || visible == 0)) {
    std::ignore = cudaGetLastError();
    return std::vector<reactor_affinity>(reactors_per_gpu);
  }
  auto const n_devices = devices.empty() ? static_cast<std::size_t>(visible) : devices.size();
  std::vector<reactor_affinity> plan;
  if (reactors_per_gpu > plan.max_size() / n_devices)
    throw std::length_error("reactor pool is too large");
  auto const total = n_devices * reactors_per_gpu;
  plan.reserve(total);
  for (std::size_t i = 0; i < total; ++i) {
    plan.push_back(i >= n_devices
                     ? plan[i % n_devices]
                     : affinity_for_device(devices.empty() ? static_cast<int>(i) : devices[i]));
  }
  return plan;
}
}  // namespace cucascade::io
