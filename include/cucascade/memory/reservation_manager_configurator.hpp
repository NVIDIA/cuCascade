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
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/topology_discovery.hpp>

#include <list>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <variant>
#include <vector>

namespace cucascade {
namespace memory {

//===----------------------------------------------------------------------===//
// memory_reservation_manager
//===----------------------------------------------------------------------===//

/**
 * @class reservation_manager_config_builder
 * @brief Builder class for configuring memory reservation manager settings.
 *
 * This class provides a fluent interface to configure GPU and CPU memory reservation
 * parameters, including device selection, memory limits, reservation ratios, and
 * memory resource factories. It supports both explicit device IDs and automatic
 * configuration based on system topology.
 *
 * Usage example:
 * @code
 * reservation_manager_config_builder builder;
 * builder.set_number_of_gpus(2)
 *        .set_gpu_usage_limit(2UL << 30)
 *        .set_reservation_limit_ratio_per_gpu(0.8)
 *        .use_numa_id_as_host_id()
 *        .set_per_numa_region_capacity(8UL << 30)
 *        .set_gpu_memory_resource_factory(custom_gpu_factory)
 *        .set_cpu_memory_resource_factory(custom_cpu_factory);
 * auto configs = builder.build(system_topology);
 * @endcode
 *
 * @note Either GPU IDs or number of GPUs must be set. Similarly, either explicit memory
 * limits or ratios can be specified for GPUs and NUMA nodes.
 */

class reservation_manager_configurator {
 public:
  using builder_reference = reservation_manager_configurator;

  /// === --- gpu settings --- ===
  /// @brief set number of gpus
  /// @param n_gpus Number of GPUs to configure.
  builder_reference& set_number_of_gpus(std::size_t n_gpus);

  /// @brief set gpu ids
  /// @param gpu_ids Vector of GPU ids to use.
  builder_reference& set_gpu_ids(const std::vector<int>& gpu_ids);

  // either set space capacity or set a ratio of gpu total capacity
  /// @brief set gpu usage limit in bytes (i.e. capacity)
  /// @param bytes Memory usage limit in bytes.
  builder_reference& set_gpu_usage_limit(std::size_t bytes);

  /// @brief set gpu usage limit as a fraction of total GPU capacity
  /// @param fraction Fraction of total GPU capacity to use.
  builder_reference& set_usage_limit_ratio_per_gpu(double fraction);

  /// \brief set reservation limit ratio per GPU
  /// @param fraction Fraction of GPU memory capacity to reserve.
  builder_reference& set_reservation_limit_per_gpu(size_t bytes);

  /// \brief set reservation limit ratio per GPU
  /// @param fraction Fraction of GPU memory capacity to reserve.
  builder_reference& set_reservation_fraction_per_gpu(double fraction);

  /// \brief set reservation limit ratio per GPU
  /// @param fraction Fraction of GPU memory capacity to reserve.
  builder_reference& set_downgrade_fractions_per_gpu(double start, double end);

  builder_reference& track_reservation_per_stream(bool enable);

  /// \brief set the function that takes in the device id and create gpu memory resource
  /// @param mr_fn Function to create GPU memory resource.
  builder_reference& set_gpu_memory_resource_factory(DeviceMemoryResourceFactoryFn mr_fn);

  // --- cpu / numa region settings ---
  //
  // A host memory space covers a single NUMA region, not the whole host, so the per-space
  // settings are named after the region they size. Only `set_total_host_capacity()` is
  // host-wide: it is divided across the spaces.

  /// @brief identify each host space by the id of the GPU it backs
  /// @note One host space is created per GPU. The space is still bound to that GPU's NUMA
  ///       node for allocation; only the space id differs. Meant for testing.
  builder_reference& use_gpu_id_as_host_id();

  /// @brief identify each host space by its NUMA node id (default)
  /// @note One host space is created per NUMA node, shared by every GPU on that node.
  builder_reference& use_numa_id_as_host_id();

  /// @brief set the memory capacity shared by all host spaces
  /// @param bytes Total host memory capacity in bytes, split evenly across the host spaces.
  builder_reference& set_total_host_capacity(std::size_t bytes);

  /// @brief set the capacity of each NUMA region space
  /// @param bytes Memory capacity per NUMA region in bytes.
  builder_reference& set_per_numa_region_capacity(std::size_t bytes);

  /// @brief set the capacity of each NUMA region space as a fraction of that region's capacity
  /// @param fraction Fraction of the NUMA region memory capacity to use, in (0.0, 1.0].
  /// @note Requires NUMA capacities in the topology passed to `build()`; `build()` throws
  ///       if the capacity of a NUMA region backing a space is unknown, or if that region is
  ///       device memory rather than host memory.
  /// @note The fraction applies per space. With `use_gpu_id_as_host_id()` and several GPUs
  ///       on the same NUMA node, each space gets that fraction of the shared region.
  builder_reference& set_usage_limit_ratio_per_numa_region(double fraction);

  /// \brief set the downgrade trigger and stop fractions per NUMA region
  /// @param start Fraction of region capacity at which downgrading starts.
  /// @param end Fraction of region capacity at which downgrading stops.
  builder_reference& set_downgrade_fractions_per_numa_region(double start, double end);

  /// \brief set absolute reservation limit per NUMA region
  /// @param bytes Reservable bytes per NUMA region.
  builder_reference& set_reservation_limit_per_numa_region(size_t bytes);

  /// \brief set ratio of space capacity used for reservation per NUMA region
  /// @param fraction Fraction of NUMA region memory capacity to reserve.
  builder_reference& set_reservation_fraction_per_numa_region(double fraction);

  /// \brief set the function that takes in the numa node id and create cpu memory resource
  /// @param mr_fn Function to create CPU memory resource.
  builder_reference& set_host_memory_resource_factory(DeviceMemoryResourceFactoryFn mr_fn);

  /// \brief override whether default host pinned memory allocations are portable across GPUs.
  builder_reference& set_host_portability(bool make_portable);

  builder_reference& set_host_pool_features(std::size_t chunk_size,
                                            std::size_t block_size,
                                            std::size_t initial_block_count);

  // --- disk settings ---

  /// \brief add a DISK memory space backed by files under a mount point
  /// @param uuid Disk memory space id.
  /// @param capacity Capacity of the disk memory space in bytes.
  /// @param mounting_point Directory the space's files are created in.
  /// @param io_context io context serving the space's files (must be started and support
  ///        writes); null adopts a process-shared default on first use.
  /// @param allow_gds Whether that default may be the cuFile (GPUDirect Storage) context, which
  ///        is adopted only when the mounting point supports GDS; false always adopts uring.
  builder_reference& set_disk_mounting_point(int uuid,
                                             std::size_t capacity,
                                             std::string mounting_point,
                                             std::shared_ptr<io::ioctx> io_context = nullptr,
                                             bool allow_gds                        = true);

  // --- remote settings ---

  /// \brief add a REMOTE memory space backed by objects under an object-store prefix
  /// @param remote_id REMOTE memory space id.
  /// @param uri_prefix Where the space's objects live, `s3://bucket[/prefix]`; validated and
  ///        normalized with validate_remote_uri_prefix().
  /// @param capacity Bound on the bytes of spills in flight (not on the bytes stored).
  /// @param io_context io context serving the space's objects (a started, write-capable REST
  ///        context, see make_remote_io_context()); null: set it later with
  ///        memory_space::set_io_context() (until then the REMOTE converters throw).
  /// @throws std::invalid_argument if @p uri_prefix is malformed.
  builder_reference& add_remote_space(int remote_id,
                                      std::string uri_prefix,
                                      std::size_t capacity = unbounded_remote_capacity,
                                      std::shared_ptr<io::ioctx> io_context = nullptr);

  /// \brief build the memory space configurations based on the provided system topology
  /// @param topology System topology information.
  /// @return Vector of memory space configurations.
  std::vector<memory_space_config> build(const system_topology_info& topology) const;

  /// \brief build the memory space configurations without topology information
  /// @return Vector of memory space configurations.
  std::vector<memory_space_config> build() const;

 private:
  struct gpu_info {
    int space_id{-1};
    int hw_id{-1};
    size_t gpu_capacity{0};
    int numa_id{-1};
  };

  struct numa_region_info {
    int space_id{-1};
    int numa_id{-1};
    std::optional<std::size_t> numa_capacity{};  ///< Nullopt when the region capacity is unknown.
    bool is_device_memory{false};                ///< True when the region is GPU/device memory.
  };

  std::vector<gpu_info> extract_gpu_ids(const system_topology_info& topology) const;

  std::vector<numa_region_info> extract_numa_region_ids(const std::vector<gpu_info>& gpus,
                                                        const system_topology_info& topology) const;

  struct fraction_or_size {
    fraction_or_size(double fraction) : _fraction_or_size_value(fraction) {}
    fraction_or_size(std::size_t size) : _fraction_or_size_value(size) {}

    [[nodiscard]] double get_fraction(std::size_t total_size) const
    {
      if (std::holds_alternative<double>(_fraction_or_size_value)) {
        return std::get<double>(_fraction_or_size_value);
      } else {
        assert(std::get<size_t>(_fraction_or_size_value) <= total_size);
        auto size = std::get<std::size_t>(_fraction_or_size_value);
        return static_cast<double>(size) / static_cast<double>(total_size);
      }
    }

    [[nodiscard]] bool holds_fraction() const
    {
      return std::holds_alternative<double>(_fraction_or_size_value);
    }

    [[nodiscard]] std::size_t get_size() const
    {
      return std::get<std::size_t>(_fraction_or_size_value);
    }

    [[nodiscard]] std::size_t get_capacity(std::size_t total_size) const
    {
      if (std::holds_alternative<double>(_fraction_or_size_value)) {
        double fraction = std::get<double>(_fraction_or_size_value);
        return static_cast<std::size_t>(static_cast<double>(total_size) * fraction);
      } else {
        assert(std::get<size_t>(_fraction_or_size_value) <= total_size && total_size > 0);
        return std::get<std::size_t>(_fraction_or_size_value);
      }
    }

    std::variant<double, std::size_t> _fraction_or_size_value;
  };

  std::variant<std::size_t, std::vector<int>> _gpu_ids_or_num_gpus{size_t{1}};
  bool _per_stream_gpu_reservation{true};
  fraction_or_size _gpu_capacity{static_cast<std::size_t>(1UL << 30)};  // uses 1GB of gpu memory
  fraction_or_size _gpu_reservation{0.85};                              // uses 85% of capacity
  std::pair<double, double> downgrade_fractions_per_gpu_{0.85, 0.65};
  mutable DeviceMemoryResourceFactoryFn _gpu_mr_fn = make_default_gpu_memory_resource;

  fraction_or_size _numa_region_capacity{static_cast<std::size_t>(4UL << 30)};  // 4GB
  bool _is_capacity_per_space{true};
  struct bind_host_id_to_gpu_id {};
  struct bind_host_id_to_numa_id {};
  std::variant<bind_host_id_to_numa_id, bind_host_id_to_gpu_id> _host_id_policy{};
  std::optional<std::size_t> chunk_size;
  std::optional<std::size_t> block_size;
  std::optional<std::size_t> initial_block_count;
  std::pair<double, double> downgrade_fractions_per_numa_region_{0.85, 0.65};
  fraction_or_size _cpu_reservation{0.85};  // 75% limit per NUMA node by default
  mutable DeviceMemoryResourceFactoryFn _cpu_mr_fn{};
  std::optional<bool> _host_memory_portability;

  std::vector<disk_memory_space_config> _disk_mounting_points{};
  std::vector<remote_memory_space_config> _remote_spaces{};
};

}  // namespace memory
}  // namespace cucascade
