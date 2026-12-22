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

#include <cucascade/io/file/staging.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace cucascade::io::file {

staging_size default_staging_policy(staging_request const& request) noexcept
{
  if (request.capabilities == io_capabilities::HOST) { return {}; }  // read where it is wanted
  constexpr std::size_t file_cap   = 64UL << 20;
  constexpr std::size_t object_cap = 256UL << 20;
  auto const left = request.byte_size - std::min(request.byte_size, request.cached_bytes);
  return {std::min(left, request.kind == store_kind::s3 ? object_cap : file_cap)};
}

staging_reservation::~staging_reservation() { release(); }

staging_reservation::staging_reservation(staging_reservation&& other) noexcept
  : _manager(std::exchange(other._manager, nullptr)),
    _node(other._node),
    _bytes(std::exchange(other._bytes, 0))
{
}

staging_reservation& staging_reservation::operator=(staging_reservation&& other) noexcept
{
  if (this != &other) {
    release();
    _manager = std::exchange(other._manager, nullptr);
    _node    = other._node;
    _bytes   = std::exchange(other._bytes, 0);
  }
  return *this;
}

void staging_reservation::release() noexcept
{
  if (_manager != nullptr && _bytes != 0) { _manager->give_back(_node, _bytes); }
  _manager = nullptr;
  _bytes   = 0;
}

staging_arena_manager::staging_arena_manager(std::span<node const> nodes)
{
  _nodes.reserve(nodes.size());
  for (auto const& n : nodes) {
    for (auto const& known : _nodes) {
      if (known.numa == n.numa) {
        throw std::invalid_argument("staging_arena_manager: a NUMA node listed twice");
      }
    }
    _nodes.push_back({n.numa, n.host_bytes, 0});
  }
}

void staging_arena_manager::set_policy(store_kind kind, staging_policy policy)
{
  std::lock_guard const lock{_lock};
  _policies[static_cast<std::size_t>(kind)] = std::move(policy);
}

std::size_t staging_arena_manager::index_of(int numa) const
{
  for (std::size_t i = 0; i < _nodes.size(); ++i) {
    if (_nodes[i].numa == numa) { return i; }
  }
  throw std::out_of_range("staging_arena_manager: no such NUMA node");
}

staging_reservation staging_arena_manager::reserve(staging_request const& request,
                                                   int numa,
                                                   bool may_wait,
                                                   std::stop_token stop)
{
  auto const index = index_of(numa);  // the nodes never change: no lock
  staging_policy policy;
  {
    std::lock_guard const lock{_lock};
    policy = _policies[static_cast<std::size_t>(request.kind)];
  }
  // The policy is the caller's code: not under the lock.
  auto const wanted = policy ? policy(request) : default_staging_policy(request);

  std::unique_lock lock{_lock};
  auto& node       = _nodes[index];
  auto const bytes = std::min(wanted.host_bytes, node.capacity);
  auto granted     = std::min(bytes, node.capacity - node.reserved);
  if (may_wait && granted < bytes) {
    auto const fits = [&] { return node.capacity - node.reserved >= bytes; };
    if (!_freed.wait(lock, stop, fits)) { return {}; }
    granted = bytes;
  }
  if (granted == 0) { return {}; }
  node.reserved += granted;
  return {this, index, granted};
}

std::size_t staging_arena_manager::reserved(int numa) const
{
  auto const index = index_of(numa);
  std::lock_guard const lock{_lock};
  return _nodes[index].reserved;
}

void staging_arena_manager::give_back(std::size_t node, std::size_t bytes) noexcept
{
  {
    std::lock_guard const lock{_lock};
    _nodes[node].reserved -= bytes;
  }
  _freed.notify_all();
}

}  // namespace cucascade::io::file
