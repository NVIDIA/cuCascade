/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/numa_region_pinned_host_allocator.hpp>
#include <cucascade/memory/topology_discovery.hpp>
#include <cucascade/utils/overloaded.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <variant>

namespace cucascade {
namespace memory {

//===----------------------------------------------------------------------===//
// Reservation Strategy Implementations
//===----------------------------------------------------------------------===//

std::span<memory_space*> reservation_request_strategy::get_all_memory_resource(
  memory_reservation_manager& manager)
{
  return manager.get_mutable_all_memory_spaces();
}

std::span<memory_space*> reservation_request_strategy::get_all_memory_resource(
  memory_reservation_manager& manager, Tier tier)
{
  return manager.get_mutable_memory_spaces_for_tier(tier);
}

memory_space* reservation_request_strategy::get_memory_resource(memory_reservation_manager& manager,
                                                                memory_space_id source_id)
{
  return manager.get_mutable_memory_space(source_id.tier, source_id.device_id);
}

std::vector<memory_space*> reservation_request_strategy::get_memory_resource(
  memory_reservation_manager& manager, std::span<memory_space_id> source_ids)
{
  return manager.get_mutable_memory_space(source_ids);
}

std::vector<memory_space*> any_memory_space_in_tier_with_preference::get_candidates(
  memory_reservation_manager& manager) const
{
  auto cs = this->get_all_memory_resource(manager, tier);
  std::vector<memory_space*> candidates{cs.begin(), cs.end()};
  if (preferred_device_id.has_value()) {
    std::stable_partition(candidates.begin(),
                          candidates.end(),
                          [device_id = static_cast<int>(preferred_device_id.value())](
                            const auto* ms) { return ms->get_device_id() == device_id; });
  }
  return candidates;
}

std::vector<memory_space*> any_memory_space_in_tier::get_candidates(
  memory_reservation_manager& manager) const
{
  auto cs = this->get_all_memory_resource(manager, tier);
  return {cs.begin(), cs.end()};
}

std::vector<memory_space*> any_memory_space_in_tiers::get_candidates(
  memory_reservation_manager& manager) const
{
  std::vector<memory_space*> candidates;
  for (Tier t : tiers) {
    for (auto candidate : this->get_all_memory_resource(manager, t)) {
      candidates.emplace_back(candidate);
    }
  }
  return candidates;
}

std::vector<memory_space*> specific_memory_space::get_candidates(
  memory_reservation_manager& manager) const
{
  auto* ms = this->get_memory_resource(manager, target_id);
  if (ms) { return {ms}; }
  return {};
}

std::vector<memory_space*> any_memory_space_to_downgrade::get_candidates(
  [[maybe_unused]] memory_reservation_manager& manager) const
{
  return {};
}

std::vector<memory_space*> any_memory_space_to_upgrade::get_candidates(
  [[maybe_unused]] memory_reservation_manager& manager) const
{
  return {};
}

//===----------------------------------------------------------------------===//
// memory_reservation_manager Implementation
//===----------------------------------------------------------------------===//

memory_reservation_manager::memory_reservation_manager(std::vector<memory_space_config> configs)
{
  if (configs.empty()) {
    throw std::invalid_argument("At least one memory_space configuration must be provided");
  }

  std::unordered_map<int, int> preferred_host_ids;
  std::size_t gpu_count          = 0;
  bool missing_preferred_host_id = false;

  // Create memory_space instances
  for (const auto& config : configs) {
    std::visit(utils::overloaded{
                 [&](const gpu_memory_space_config& gpu_config) {
                   ++gpu_count;
                   if (gpu_config.preferred_host_id.has_value()) {
                     preferred_host_ids[gpu_config.device_id] = *gpu_config.preferred_host_id;
                   } else {
                     missing_preferred_host_id = true;
                   }
                   _memory_spaces.emplace_back(std::make_unique<memory_space>(gpu_config));
                 },
                 [&](const host_memory_space_config& host_config) {
                   _memory_spaces.emplace_back(std::make_unique<memory_space>(host_config));
                 },
                 [&](const disk_memory_space_config& disk_config) {
                   _memory_spaces.emplace_back(std::make_unique<memory_space>(disk_config));
                 },
                 [](const std::monostate&) {
                   throw std::invalid_argument("Unknown memory_space configuration type");
                 }},
               config);
  }

  // Build lookup tables
  build_lookup_tables();

  // Resolve GPU -> HOST affinity once when there is a choice among HOST spaces.
  if (get_mutable_memory_spaces_for_tier(Tier::HOST).size() > 1) {
    for (auto const& [gpu_id, host_id] : preferred_host_ids) {
      if (memory_space* local = get_mutable_memory_space(Tier::HOST, host_id)) {
        _gpu_to_host_space[gpu_id] = local;
      }
    }
    if (gpu_count == 0 || missing_preferred_host_id) {
      topology_discovery discovery;
      if (discovery.discover()) {
        for (auto const& gpu : discovery.get_topology().gpus) {
          int const gpu_id = static_cast<int>(gpu.id);
          if (preferred_host_ids.contains(gpu_id)) { continue; }
          if (memory_space* local = get_mutable_memory_space(Tier::HOST, gpu.numa_node)) {
            _gpu_to_host_space[gpu_id] = local;
          }
        }
      }
    }
  }
}

memory_reservation_manager::~memory_reservation_manager()
{
  shutdown();
  // A DISK space's io context may stage through one of this manager's HOST
  // pools (a uring context from make_uring_ioctx_factory(*this) does): drop the
  // DISK spaces, and with them their references to such contexts, before the
  // HOST spaces go.
  for (auto& space : _memory_spaces) {
    if (space->get_tier() == Tier::DISK) { space.reset(); }
  }
}

std::unique_ptr<reservation> memory_reservation_manager::request_reservation(
  const reservation_request_strategy& request, size_t size)
{
  // All blocking happens in memory_space::make_reservation, which
  // select_memory_space_and_make_reservation calls for every candidate. Getting no reservation
  // therefore means there is no candidate or every candidate shut down.
  if (auto res = select_memory_space_and_make_reservation(request, size); res.has_value()) {
    return std::move(res.value());
  }
  return nullptr;
}

const memory_space* memory_reservation_manager::get_memory_space(Tier tier, int32_t device_id) const
{
  memory_space_id id(tier, device_id);
  auto it = _memory_space_lookup.find(id);
  return (it != _memory_space_lookup.end()) ? it->second : nullptr;
}

memory_space* memory_reservation_manager::get_memory_space(Tier tier, int32_t device_id)
{
  return get_mutable_memory_space(tier, device_id);
}

const memory_space* memory_reservation_manager::get_host_memory_space_near_gpu(
  int gpu_device_id) const noexcept
{
  if (auto it = _gpu_to_host_space.find(gpu_device_id); it != _gpu_to_host_space.end()) {
    return it->second;
  }
  std::span<const memory_space*> const hosts = get_memory_spaces_for_tier(Tier::HOST);
  return hosts.empty() ? nullptr : hosts.front();
}

memory_space* memory_reservation_manager::get_host_memory_space_near_gpu(int gpu_device_id) noexcept
{
  if (auto it = _gpu_to_host_space.find(gpu_device_id); it != _gpu_to_host_space.end()) {
    return it->second;
  }
  std::span<memory_space*> const hosts = get_mutable_memory_spaces_for_tier(Tier::HOST);
  return hosts.empty() ? nullptr : hosts.front();
}

std::span<const memory_space*> memory_reservation_manager::get_memory_spaces_for_tier(
  Tier tier) const
{
  auto it = _const_tier_to_memory_spaces.find(tier);
  if (it != _const_tier_to_memory_spaces.end()) {
    return const_cast<std::vector<const memory_space*>&>(it->second);
  }
  return {};
}

std::span<const memory_space*> memory_reservation_manager::get_all_memory_spaces() const noexcept
{
  return const_cast<std::vector<const memory_space*>&>(_const_memory_space_views);
}

memory_space* memory_reservation_manager::get_mutable_memory_space(Tier tier, int32_t device_id)
{
  memory_space_id id(tier, device_id);
  auto it = _memory_space_lookup.find(id);
  return (it != _memory_space_lookup.end()) ? it->second : nullptr;
}

std::vector<memory_space*> memory_reservation_manager::get_mutable_memory_space(
  std::span<memory_space_id> ids)
{
  std::vector<memory_space*> spaces;
  for (const auto& id : ids) {
    auto* ms = get_mutable_memory_space(id.tier, id.device_id);
    if (ms) { spaces.push_back(ms); }
  }
  return spaces;
}

std::span<memory_space*> memory_reservation_manager::get_mutable_memory_spaces_for_tier(Tier tier)
{
  auto it = _tier_to_memory_spaces.find(tier);
  if (it != _tier_to_memory_spaces.end()) { return it->second; }
  return {};
}

std::span<memory_space*> memory_reservation_manager::get_mutable_all_memory_spaces() noexcept
{
  return _memory_space_views;
}

size_t memory_reservation_manager::get_available_memory_for_tier(Tier tier) const
{
  size_t total_available = 0;
  auto spaces            = get_memory_spaces_for_tier(tier);

  for (const auto* space : spaces) {
    total_available += space->get_available_memory();
  }

  return total_available;
}

size_t memory_reservation_manager::get_total_reserved_memory_for_tier(Tier tier) const
{
  size_t total_reserved = 0;
  auto spaces           = get_memory_spaces_for_tier(tier);

  for (const auto* space : spaces) {
    total_reserved += space->get_total_reserved_memory();
  }

  return total_reserved;
}

size_t memory_reservation_manager::get_active_reservation_count_for_tier(Tier tier) const
{
  size_t total_count = 0;
  auto spaces        = get_memory_spaces_for_tier(tier);

  for (const auto* space : spaces) {
    total_count += space->get_active_reservation_count();
  }

  return total_count;
}

size_t memory_reservation_manager::get_total_available_memory() const
{
  size_t total = 0;
  for (const auto& space : _memory_spaces) {
    total += space->get_available_memory();
  }
  return total;
}

size_t memory_reservation_manager::get_total_reserved_memory() const
{
  size_t total = 0;
  for (const auto& space : _memory_spaces) {
    total += space->get_total_reserved_memory();
  }
  return total;
}

size_t memory_reservation_manager::get_active_reservation_count() const
{
  size_t total = 0;
  for (const auto& space : _memory_spaces) {
    total += space->get_active_reservation_count();
  }
  return total;
}

std::optional<std::unique_ptr<reservation>>
memory_reservation_manager::select_memory_space_and_make_reservation(
  const reservation_request_strategy& request, size_t size)
{
  using ReserveFnPtr = std::unique_ptr<reservation> (memory_space::*)(size_t);

  auto try_candidates = [](std::span<memory_space*> candidates,
                           ReserveFnPtr res_fn,
                           size_t size) -> std::optional<std::unique_ptr<reservation>> {
    for (memory_space* space : candidates) {
      if (space) {
        if (auto res = std::invoke(res_fn, space, size)) { return res; }
      }
    }
    return std::nullopt;
  };

  bool has_strong_ordering = request.has_strong_ordering();
  auto candidates          = request.get_candidates(*this);
  if (has_strong_ordering) {
    return try_candidates(candidates, &memory_space::make_reservation, size);
  } else {
    if (auto res = try_candidates(candidates, &memory_space::make_reservation_or_null, size)) {
      return res;
    }
    return try_candidates(candidates, &memory_space::make_reservation, size);
  }
}

void memory_reservation_manager::build_lookup_tables()
{
  _memory_space_lookup.clear();
  _tier_to_memory_spaces.clear();
  _const_tier_to_memory_spaces.clear();
  _memory_space_views.clear();
  _const_memory_space_views.clear();

  for (const auto& space : _memory_spaces) {
    memory_space* space_ptr = space.get();
    _memory_space_views.push_back(space_ptr);
    _const_memory_space_views.push_back(space_ptr);

    // Build direct lookup table
    _memory_space_lookup[space_ptr->get_id()] = space_ptr;

    // Build tier-to-spaces mapping
    _tier_to_memory_spaces[space_ptr->get_tier()].push_back(space_ptr);
    _const_tier_to_memory_spaces[space_ptr->get_tier()].push_back(space_ptr);
  }
}

void memory_reservation_manager::shutdown()
{
  for (const auto& space : _memory_spaces) {
    space->shutdown();
  }
}

}  // namespace memory
}  // namespace cucascade
