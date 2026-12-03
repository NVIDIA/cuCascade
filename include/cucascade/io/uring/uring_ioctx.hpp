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

#include <cucascade/io/templated_ioctx.hpp>
#include <cucascade/io/uring/uring_reactor.hpp>

#include <cstddef>
#include <memory>
#include <vector>

namespace cucascade::io::uring {

// ---------------------------------------------------------------------------
// uring_ioctx
// ---------------------------------------------------------------------------

/**
 * @brief io_uring-backed ioctx. Thin specialisation of
 *        @c templated_ioctx<uring_reactor>.
 */
class uring_ioctx : public templated_ioctx<uring_reactor> {
 public:
  /// Build @p n_reactors workers per visible GPU, sharing the context's staging resource.
  /// A host without GPUs gets a single group of @p n_reactors workers.
  uring_ioctx(size_t n_reactors, std::shared_ptr<uring_reactor::reactor_context> ctx);

  /// The reactors of one GPU in a per-GPU pool.
  struct device_group {
    int device{-1};  ///< CUDA device id
    /// CPUs of the GPU's NUMA node: the workers are pinned to those of them they
    /// inherit; none, or empty, leaves them unpinned.
    std::vector<int> cpus;
    /// Config and the staging resource of the GPU's NUMA node (must outlive this
    /// ioctx).  Every group's resource must have the same block size.
    std::shared_ptr<uring_reactor::reactor_context> ctx;
  };

  /// Build @p reactors_per_gpu workers per group. Each worker serves reads and writes
  /// for its GPU and uses the group's CPU placement and staging resource.
  /// @throws std::invalid_argument for empty groups, zero workers, invalid or repeated
  /// GPU ordinals, missing contexts or inconsistent staging block sizes.
  explicit uring_ioctx(std::vector<device_group> const& groups, std::size_t reactors_per_gpu = 1);

  [[nodiscard]] io_context_type type() const noexcept override { return io_context_type::uring; }

  /// One gauge snapshot per reactor, in reactor order.  Each call restarts the
  /// reactors' max-inflight and queue-delay windows.  Nothing samples them in
  /// the background; callers that want them poll this.
  [[nodiscard]] std::vector<uring_reactor::gauges> reactor_gauges() noexcept;
};

}  // namespace cucascade::io::uring
