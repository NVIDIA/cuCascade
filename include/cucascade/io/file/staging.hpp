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

#include <cucascade/io/file/hints.hpp>

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <stop_token>
#include <vector>

/**
 * @file staging.hpp
 * @brief How much staging a job gets: a policy that sizes it and a manager that accounts for it.
 *
 * Staging is the pinned host memory a device planner reads into before it copies to the device
 * (and copies into before it writes).  The blocks themselves stay with each planner's arena;
 * the manager only keeps the sum of what jobs were promised on a NUMA node within what the node
 * has for them, and the planner holds each job to its promise.
 */

namespace cucascade::io::file {

/// What a job is about to do, for the policy that sizes its staging.
struct staging_request {
  store_kind kind{store_kind::local};
  std::uint64_t fs_type{0};  ///< `statfs` `f_type` of the job's files, 0 when unknown
  io_intent intent{io_intent::IN};
  io_capabilities capabilities{io_capabilities::DEVICE};
  std::size_t byte_size{0};     ///< bytes the job moves
  std::size_t n_request{0};     ///< in how many ranges
  std::size_t cached_bytes{0};  ///< of which the cache already holds
};

struct staging_size {
  std::size_t host_bytes{0};  ///< pinned host memory
};

/// Sizes the staging of a job.  Called on the thread that asks for the ticket.
using staging_policy = std::function<staging_size(staging_request const&)>;

/// The policy of a store kind until another is set: the bytes the job still has to move, up to
/// 64 MiB (256 MiB for an object store, whose requests are in flight side by side); nothing for
/// a job that moves host memory only.
[[nodiscard]] staging_size default_staging_policy(staging_request const& request) noexcept;

class staging_arena_manager;

/// A job's share of a node's staging.  Gives it back when destroyed.
class staging_reservation {
 public:
  staging_reservation() noexcept = default;
  ~staging_reservation();
  staging_reservation(staging_reservation&& other) noexcept;
  staging_reservation& operator=(staging_reservation&& other) noexcept;

  [[nodiscard]] std::size_t host_bytes() const noexcept { return _bytes; }

 private:
  friend class staging_arena_manager;
  staging_reservation(staging_arena_manager* manager, std::size_t node, std::size_t bytes) noexcept
    : _manager(manager), _node(node), _bytes(bytes)
  {
  }
  void release() noexcept;

  staging_arena_manager* _manager{nullptr};
  std::size_t _node{0};
  std::size_t _bytes{0};
};

class staging_arena_manager {
 public:
  /// The staging of one NUMA node that jobs may be promised.
  struct node {
    int numa{0};
    std::size_t host_bytes{0};
  };

  /// @throws std::invalid_argument for two nodes of one id
  explicit staging_arena_manager(std::span<node const> nodes);

  staging_arena_manager(staging_arena_manager const&)            = delete;
  staging_arena_manager& operator=(staging_arena_manager const&) = delete;

  /// Size the jobs of @p kind with @p policy from now on.  Any thread.
  void set_policy(store_kind kind, staging_policy policy);

  /**
   * @brief Promise the job of @p request staging on node @p numa.  Any thread.
   *
   * The policy says how much the job wants (never more than the node has).  With @p may_wait
   * the call returns once that much is free, or with nothing when @p stop is requested first.
   * Without, it returns at once with what is free of it, possibly nothing: the job then runs
   * on the least its planner gives any request.
   *
   * The manager outlives the reservation.
   *
   * @throws std::out_of_range for a node the manager was not made with
   */
  [[nodiscard]] staging_reservation reserve(staging_request const& request,
                                            int numa,
                                            bool may_wait,
                                            std::stop_token stop = {});

  /// Bytes promised on node @p numa now.  Any thread.
  [[nodiscard]] std::size_t reserved(int numa) const;

 private:
  friend class staging_reservation;
  struct ledger {
    int numa{0};
    std::size_t capacity{0};
    std::size_t reserved{0};
  };

  [[nodiscard]] std::size_t index_of(int numa) const;
  void give_back(std::size_t node, std::size_t bytes) noexcept;

  mutable std::mutex _lock;
  std::condition_variable_any _freed;
  std::vector<ledger> _nodes;                 ///< under `_lock`
  std::array<staging_policy, 3> _policies{};  ///< by store_kind, under `_lock`; empty: default
};

}  // namespace cucascade::io::file
