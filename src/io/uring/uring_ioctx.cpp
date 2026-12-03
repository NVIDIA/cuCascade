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

#include <cucascade/io/uring/uring_ioctx.hpp>
#include <cucascade/io/uring/uring_reactor.hpp>
#include <cucascade/memory/net_topology.hpp>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cucascade::io::uring {

// Lets the context be destroyed on one of its reactors' workers (see ~templated_ioctx).
static_assert(reactor_reports_worker_thread<uring_reactor>);

namespace {

std::vector<std::unique_ptr<uring_reactor>> make_flat_reactors(
  std::size_t count, std::shared_ptr<uring_reactor::reactor_context> const& ctx)
{
  if (!ctx) throw std::invalid_argument("uring_ioctx: null reactor context");
  auto const plan = plan_reactor_affinities(count);
  std::vector<std::unique_ptr<uring_reactor>> reactors;
  for (auto const where : plan) {
    auto const index = reactors.size();
    reactor_placement placement{where.device,
                                memory::cpus_of_numa_node(where.numa_node),
                                where.numa_node,
                                worker_features(ctx->cfg().workers, index)};
    reactors.push_back(std::make_unique<uring_reactor>(
      ctx, "reactor-" + std::to_string(index), std::move(placement)));
  }
  return reactors;
}

std::vector<std::unique_ptr<uring_reactor>> make_device_reactors(
  std::vector<uring_ioctx::device_group> const& groups, std::size_t reactors_per_gpu)
{
  if (groups.empty()) throw std::invalid_argument("uring_ioctx: no device groups");
  std::vector<int> devices;
  devices.reserve(groups.size());
  for (auto const& group : groups) {
    if (!group.ctx) throw std::invalid_argument("uring_ioctx: null group context");
    devices.push_back(group.device);
  }
  auto const plan = plan_reactor_affinities(reactors_per_gpu, devices);
  std::vector<std::unique_ptr<uring_reactor>> reactors;
  reactors.reserve(plan.size());
  for (std::size_t i = 0; i < plan.size(); ++i) {
    auto const& group = groups[i % groups.size()];
    auto const where  = plan[i];
    auto const name =
      "ur-g" + std::to_string(where.device) + "-r" + std::to_string(i / groups.size());
    reactor_placement placement{
      where.device, group.cpus, where.numa_node, worker_features(group.ctx->cfg().workers, i)};
    reactors.push_back(std::make_unique<uring_reactor>(group.ctx, name, std::move(placement)));
    if (reactors.back()->staging_block_size() != reactors.front()->staging_block_size())
      throw std::invalid_argument("uring_ioctx: device groups differ in staging block size");
  }
  return reactors;
}

}  // namespace

uring_ioctx::uring_ioctx(std::size_t count, std::shared_ptr<uring_reactor::reactor_context> ctx)
  : templated_ioctx<uring_reactor>(make_flat_reactors(count, ctx))
{
}

uring_ioctx::uring_ioctx(std::vector<device_group> const& groups, std::size_t reactors_per_gpu)
  : templated_ioctx<uring_reactor>(make_device_reactors(groups, reactors_per_gpu))
{
}

std::vector<uring_reactor::gauges> uring_ioctx::reactor_gauges() noexcept
{
  std::vector<uring_reactor::gauges> out;
  try {
    out.reserve(_reactors.size());
    for (auto& reactor : _reactors) {
      out.push_back(reactor->take_gauges());
    }
  } catch (...) {
    out.clear();
  }
  return out;
}

}  // namespace cucascade::io::uring
