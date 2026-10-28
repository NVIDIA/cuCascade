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

#pragma once

#include <cucascade/memory/common.hpp>

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <variant>

namespace cucascade {
namespace io {
class ioctx;
}  // namespace io

namespace memory {

static constexpr std::size_t default_block_size = 1 << 20;  ///< Default block size (1MB)
static constexpr std::size_t default_pool_size  = 128;      ///< Default number of blocks in pool
static constexpr std::size_t default_initial_number_pools =
  4;  ///< Default number of pools to pre-allocate
/// Threads that pin the initial host pools when the upstream is the default
/// numa_region_pinned_host_memory_resource. Concurrent page faulting stops scaling at about 16.
static constexpr std::size_t default_host_initial_pool_threads = 16;

struct gpu_memory_space_config {
  int device_id{-1};
  double reservation_limit_fraction{0.9};
  double downgrade_trigger_fraction{0.75};
  double downgrade_stop_fraction{0.65};
  std::size_t memory_capacity{0};
  bool per_stream_reservation{true};
  DeviceMemoryResourceFactoryFn mr_factory_fn{nullptr};

  [[nodiscard]] Tier tier() const { return Tier::GPU; }

  [[nodiscard]] std::size_t reservation_limit() const
  {
    return static_cast<std::size_t>(static_cast<double>(memory_capacity) *
                                    reservation_limit_fraction);
  }

  [[nodiscard]] std::size_t downgrade_trigger_threshold() const
  {
    return static_cast<std::size_t>(static_cast<double>(memory_capacity) *
                                    downgrade_trigger_fraction);
  }

  [[nodiscard]] std::size_t downgrade_stop_threshold() const
  {
    return static_cast<std::size_t>(static_cast<double>(memory_capacity) * downgrade_stop_fraction);
  }
};

struct host_memory_space_config {
  int numa_id{-1};
  double reservation_limit_fraction{0.9};
  double downgrade_trigger_fraction{0.75};
  double downgrade_stop_fraction{0.65};
  std::size_t memory_capacity{0};
  std::size_t block_size           = default_block_size;
  std::size_t pool_size            = default_pool_size;
  std::size_t initial_number_pools = default_initial_number_pools;
  /// Threads that allocate the initial pools. Above 1, the upstream resource (from
  /// @c mr_factory_fn, or the default one) is called concurrently, so it must be thread-safe.
  std::size_t initial_pool_threads = 1;
  bool make_portable               = false;

  DeviceMemoryResourceFactoryFn mr_factory_fn{nullptr};

  [[nodiscard]] Tier tier() const { return Tier::HOST; }

  [[nodiscard]] std::size_t reservation_limit() const
  {
    return static_cast<std::size_t>(static_cast<double>(memory_capacity) *
                                    reservation_limit_fraction);
  }

  [[nodiscard]] std::size_t downgrade_trigger_threshold() const
  {
    return static_cast<std::size_t>(static_cast<double>(memory_capacity) *
                                    downgrade_trigger_fraction);
  }

  [[nodiscard]] std::size_t downgrade_stop_threshold() const
  {
    return static_cast<std::size_t>(static_cast<double>(memory_capacity) * downgrade_stop_fraction);
  }
};

struct disk_memory_space_config {
  int disk_id{-1};
  std::size_t memory_capacity{0};
  std::string mount_paths;
  /// I/O context that reads and writes this space's files (uring or cuFile). It must be
  /// started and support writes. Null: the DISK converters of the cucascade-cudf layer adopt a
  /// process-shared default context on first use (see resolve_disk_io_context() in
  /// cucascade/cudf/disk_io_context.hpp).
  std::shared_ptr<io::ioctx> io_context{};
  /// Whether a space without an @ref io_context may adopt the shared cuFile (GPUDirect Storage)
  /// context. It does so only when @ref mount_paths is on a filesystem cuFile serves through GDS;
  /// otherwise, and always when this is false, it adopts the shared uring context.
  bool allow_gds{true};

  [[nodiscard]] Tier tier() const { return Tier::DISK; }

  [[nodiscard]] std::size_t reservation_limit() const { return memory_capacity; }

  [[nodiscard]] std::size_t downgrade_trigger_threshold() const { return memory_capacity; }

  [[nodiscard]] std::size_t downgrade_stop_threshold() const
  {
    return static_cast<std::size_t>(static_cast<double>(memory_capacity) * 0.99);
  }
};

/// Default capacity of a REMOTE memory space: "effectively unbounded" (1 PiB) while keeping the
/// threshold arithmetic far from overflow.
inline constexpr std::size_t unbounded_remote_capacity = std::size_t{1} << 50;

/**
 * @brief Check and normalize the URI prefix of a REMOTE memory space.
 *
 * Accepted form: `s3://bucket[/prefix]`. The scheme is matched case-insensitively and returned
 * lower-case; trailing '/' are removed. Rejected (std::invalid_argument): an empty string, any
 * other scheme, an empty bucket, a bucket carrying userinfo ('@') or a port (':'), a query
 * ('?') or fragment ('#'), whitespace or control characters anywhere, and empty path segments
 * ("//" inside the prefix). No I/O: the bucket is not contacted.
 *
 * @param uri_prefix The configured prefix.
 * @return The normalized prefix, e.g. "s3://bucket/spill" for "S3://bucket/spill/".
 * @throws std::invalid_argument if @p uri_prefix is malformed.
 */
[[nodiscard]] std::string validate_remote_uri_prefix(std::string_view uri_prefix);

/**
 * Configuration of a REMOTE-tier memory space: spilled batches become objects under
 * `uri_prefix` in an object store (see docs/io/remote-tier-design.md).
 *
 * Like DISK, the capacity bounds the bytes of the reservations in flight (spills being written),
 * not the bytes stored; REMOTE is the last tier, so nothing downgrades out of it.
 */
struct remote_memory_space_config {
  int remote_id{0};
  std::size_t memory_capacity{unbounded_remote_capacity};
  /// Where the space's objects live: `s3://bucket[/prefix]` (see validate_remote_uri_prefix()).
  std::string uri_prefix;
  /// I/O context that writes, reads and deletes this space's objects (a started, write-capable
  /// REST context; see cucascade/cudf/remote_io_context.hpp). May be set later with
  /// memory_space::set_io_context(). There is no default: without one the REMOTE converters
  /// throw std::logic_error.
  std::shared_ptr<io::ioctx> io_context{};

  [[nodiscard]] Tier tier() const { return Tier::REMOTE; }

  [[nodiscard]] std::size_t reservation_limit() const { return memory_capacity; }

  [[nodiscard]] std::size_t downgrade_trigger_threshold() const { return memory_capacity; }

  [[nodiscard]] std::size_t downgrade_stop_threshold() const
  {
    return static_cast<std::size_t>(static_cast<double>(memory_capacity) * 0.99);
  }
};

/**
 * Configuration for a single memory_space.
 * Contains all parameters needed to create a memory_space instance.
 */
using memory_space_config = std::variant<std::monostate,
                                         gpu_memory_space_config,
                                         host_memory_space_config,
                                         disk_memory_space_config,
                                         remote_memory_space_config>;

}  // namespace memory
}  // namespace cucascade
