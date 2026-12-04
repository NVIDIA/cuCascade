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

/**
 * Test Tags:
 * [memory_space] - Basic memory space functionality tests
 * [blocking_reservation] - Blocking reservation tests
 * [threading] - Multi-threaded tests
 * [gpu] - GPU-specific tests requiring CUDA
 * [.multi-device] - Tests requiring multiple GPU devices (hidden by default)
 *
 * Running tests:
 * - Default (includes single GPU): ./test_executable
 * - Include multi-device tests: ./test_executable "[.multi-device]"
 * - Exclude multi-device tests: ./test_executable "~[.multi-device]"
 * - Run all tests: ./test_executable "[memory_space]"
 */

#include "utils/detached_task.hpp"
#include "utils/hardware_requirements.hpp"
#include "utils/test_memory_resources.hpp"

#include <cucascade/memory/common.hpp>
#include <cucascade/memory/config.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>
#include <cucascade/memory/topology_discovery.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <catch2/catch_all.hpp>

#include <cstddef>
#include <cstdlib>
#include <future>
#include <initializer_list>
#include <memory>
#include <vector>

using namespace cucascade::memory;

// Expected memory capacities
const size_t expected_gpu_capacity  = 2ull << 30;  // 2GB
const size_t expected_host_capacity = 4ull << 30;  // 4GB
const double limit_ratio            = 0.75;

std::unique_ptr<memory_reservation_manager> createSingleDeviceMemoryManager()
{
  reservation_manager_configurator builder;
  builder.set_gpu_usage_limit(expected_gpu_capacity);  // 2 GB
  builder.set_gpu_memory_resource_factory(cucascade::test::make_shared_current_device_resource);
  builder.set_reservation_fraction_per_gpu(limit_ratio);
  builder.set_per_numa_region_capacity(expected_host_capacity);  //  4 GB
  builder.use_gpu_id_as_host_id();
  builder.set_reservation_fraction_per_numa_region(limit_ratio);

  auto space_configs = builder.build();
  return std::make_unique<memory_reservation_manager>(std::move(space_configs));
}

std::unique_ptr<memory_reservation_manager> createDualGpuMemoryManager()
{
  reservation_manager_configurator builder;
  builder.set_gpu_usage_limit(expected_gpu_capacity);  // 2 GB
  builder.set_gpu_memory_resource_factory(cucascade::test::make_shared_current_device_resource);
  builder.set_reservation_fraction_per_gpu(limit_ratio);
  builder.set_per_numa_region_capacity(expected_host_capacity);  //  4 GB
  builder.set_number_of_gpus(2);
  builder.use_gpu_id_as_host_id();
  builder.set_reservation_fraction_per_numa_region(limit_ratio);

  auto space_configs = builder.build();
  return std::make_unique<memory_reservation_manager>(std::move(space_configs));
}

TEST_CASE("Single-Device Memory Space Access", "[memory_space]")
{
  auto manager = createSingleDeviceMemoryManager();

  // Test single GPU memory space
  auto gpu_device_0 = manager->get_memory_space(Tier::GPU, 0);

  REQUIRE(gpu_device_0 != nullptr);
  REQUIRE(gpu_device_0->get_tier() == Tier::GPU);
  REQUIRE(gpu_device_0->get_device_id() == 0);
  REQUIRE(gpu_device_0->get_max_memory() == expected_gpu_capacity * limit_ratio);
  REQUIRE(gpu_device_0->get_available_memory() == expected_gpu_capacity);

  // Test single HOST memory space (NUMA node)
  auto host_numa_0 = manager->get_memory_space(Tier::HOST, 0);

  REQUIRE(host_numa_0 != nullptr);
  REQUIRE(host_numa_0->get_tier() == Tier::HOST);
  REQUIRE(host_numa_0->get_device_id() == 0);
  REQUIRE(host_numa_0->get_max_memory() == expected_host_capacity * limit_ratio);
  REQUIRE(host_numa_0->get_available_memory() == expected_host_capacity);

  // Test non-existent devices (only device 0 exists for each tier)
  REQUIRE(manager->get_memory_space(Tier::GPU, 1) == nullptr);
  REQUIRE(manager->get_memory_space(Tier::HOST, 1) == nullptr);

  // Verify all memory spaces are different objects
  REQUIRE(gpu_device_0 != host_numa_0);
}

TEST_CASE("get_host_memory_space_near_gpu selects the paired HOST space or falls back to the first",
          "[memory_space]")
{
  constexpr std::size_t capacity   = 1UL << 20;
  constexpr std::size_t block_size = 1UL << 16;
  auto make_manager                = [&](std::initializer_list<int> host_numa_ids,
                          std::optional<int> preferred_host_id = std::nullopt) {
    std::vector<memory_space_config> configs;
    configs.emplace_back(
      gpu_memory_space_config{.device_id       = 0,
                                             .memory_capacity = 64UL << 20,
                                             .mr_factory_fn = cucascade::test::make_shared_current_device_resource,
                                             .preferred_host_id = preferred_host_id});
    for (int numa_id : host_numa_ids) {
      configs.emplace_back(
        cucascade::test::malloc_host_space_config(numa_id, capacity, block_size, 4));
    }
    return std::make_unique<memory_reservation_manager>(std::move(configs));
  };

  int gpu_node = -1;
  {
    topology_discovery discovery;
    if (discovery.discover() && !discovery.get_topology().gpus.empty()) {
      gpu_node = discovery.get_topology().gpus.front().numa_node;
    }
  }

  SECTION("no HOST space")
  {
    auto manager = make_manager({});
    CHECK(manager->get_host_memory_space_near_gpu(0) == nullptr);
  }
  SECTION("HOST spaces on other NUMA nodes only: the first one configured")
  {
    auto manager = make_manager({gpu_node + 7, gpu_node + 3});
    CHECK(manager->get_host_memory_space_near_gpu(0) ==
          manager->get_memory_space(Tier::HOST, gpu_node + 7));
  }
  SECTION("a HOST space on the GPU's discovered NUMA node, configured last")
  {
    if (gpu_node < 0) { SKIP("the NUMA node of GPU 0 is unknown"); }
    auto manager = make_manager({gpu_node + 7, gpu_node});
    CHECK(manager->get_host_memory_space_near_gpu(0) ==
          manager->get_memory_space(Tier::HOST, gpu_node));
  }
  SECTION("preferred_host_id pairs each GPU with its configured HOST space across regions")
  {
    std::vector<memory_space_config> configs;
    configs.emplace_back(
      gpu_memory_space_config{.device_id       = 0,
                              .memory_capacity = 64UL << 20,
                              .mr_factory_fn = cucascade::test::make_shared_current_device_resource,
                              .preferred_host_id = 20});
    configs.emplace_back(
      gpu_memory_space_config{.device_id       = 1,
                              .memory_capacity = 64UL << 20,
                              .mr_factory_fn = cucascade::test::make_shared_current_device_resource,
                              .preferred_host_id = 10});
    configs.emplace_back(cucascade::test::malloc_host_space_config(10, capacity, block_size, 4));
    configs.emplace_back(cucascade::test::malloc_host_space_config(20, capacity, block_size, 4));

    memory_reservation_manager manager{std::move(configs)};
    CHECK(manager.get_host_memory_space_near_gpu(0) == manager.get_memory_space(Tier::HOST, 20));
    CHECK(manager.get_host_memory_space_near_gpu(1) == manager.get_memory_space(Tier::HOST, 10));
    const memory_reservation_manager& const_manager = manager;
    CHECK(const_manager.get_host_memory_space_near_gpu(0) ==
          const_manager.get_memory_space(Tier::HOST, 20));
  }
  SECTION("configurator pairs GPUs with HOST spaces under both host ID policies")
  {
    topology_discovery discovery;
    if (!discovery.discover() || discovery.get_topology().gpus.empty()) {
      SKIP("requires at least one GPU in topology");
    }
    auto const host_mr_factory =
      [](int, std::size_t) -> cuda::mr::any_resource<cuda::mr::device_accessible> {
      return cucascade::test::malloc_host_space_config(0, capacity, block_size, 4)
        .mr_factory_fn(0, capacity);
    };

    // Single-GPU synthetic NUMA check: runs even on single-GPU CI machines.
    {
      system_topology_info topology = discovery.get_topology();
      int const dev0                = static_cast<int>(topology.gpus.front().id);
      topology.gpus.resize(1);
      topology.num_gpus          = 1;
      topology.gpus[0].numa_node = 42;
      topology.numa_nodes        = {numa_topology_info{.id               = 42,
                                                       .memory_capacity  = 64ULL << 30,
                                                       .free_memory      = 32ULL << 30,
                                                       .has_cpus         = true,
                                                       .is_device_memory = false}};
      topology.num_numa_nodes    = 1;

      reservation_manager_configurator builder;
      builder.set_gpu_ids({dev0})
        .set_gpu_usage_limit(64UL << 20)
        .set_gpu_memory_resource_factory(cucascade::test::make_shared_current_device_resource)
        .use_numa_id_as_host_id()
        .set_per_numa_region_capacity(capacity)
        .set_host_pool_features(block_size, 4, 1)
        .set_host_memory_resource_factory(host_mr_factory);

      std::vector<memory_space_config> configs;
      // Place an unrelated HOST space first so fallback hosts.front() would pick the wrong one.
      configs.push_back(cucascade::test::malloc_host_space_config(7, capacity, block_size, 4));
      for (auto& cfg : builder.build(topology)) {
        configs.push_back(std::move(cfg));
      }
      memory_reservation_manager manager{std::move(configs)};
      CHECK(manager.get_host_memory_space_near_gpu(dev0) ==
            manager.get_memory_space(Tier::HOST, 42));
    }

    if (discovery.get_topology().gpus.size() >= 2) {
      system_topology_info topology = discovery.get_topology();
      topology.gpus.resize(2);
      topology.num_gpus          = 2;
      topology.gpus[0].numa_node = 0;
      topology.gpus[1].numa_node = 0;  // Both GPUs on NUMA 0, yet distinct HOST space IDs
      reservation_manager_configurator builder;
      builder.set_gpu_ids({0, 1})
        .set_gpu_usage_limit(64UL << 20)
        .set_gpu_memory_resource_factory(cucascade::test::make_shared_current_device_resource)
        .use_gpu_id_as_host_id()
        .set_per_numa_region_capacity(capacity)
        .set_host_pool_features(block_size, 4, 1)
        .set_host_memory_resource_factory(host_mr_factory);
      memory_reservation_manager manager{builder.build(topology)};
      CHECK(manager.get_host_memory_space_near_gpu(0) == manager.get_memory_space(Tier::HOST, 0));
      CHECK(manager.get_host_memory_space_near_gpu(1) == manager.get_memory_space(Tier::HOST, 1));
    }
  }
  SECTION("a GPU that does not exist: the first HOST space")
  {
    auto manager = make_manager({5, 2});
    CHECK(manager->get_host_memory_space_near_gpu(1 << 20) ==
          manager->get_memory_space(Tier::HOST, 5));
  }
}

TEST_CASE("Downgrade decisions measure the bytes in use from the capacity", "[memory_space]")
{
  constexpr std::size_t block_size = 1UL << 20;
  constexpr std::size_t capacity   = 100 * block_size;
  auto config = cucascade::test::malloc_host_space_config(0, capacity, block_size, 4);
  // The library defaults, with the reservation limit below the capacity.
  config.reservation_limit_fraction = 0.9;
  config.downgrade_trigger_fraction = 0.75;
  config.downgrade_stop_fraction    = 0.65;
  memory_space space{config};
  REQUIRE(space.get_available_memory() == capacity);
  CHECK_FALSE(space.should_downgrade_memory());
  CHECK(space.should_stop_downgrading_memory());
  CHECK(space.get_amount_to_downgrade() == 0);

  // 80% in use: past the 75% trigger, and 80% - 65% of the capacity to move.
  auto res = space.make_reservation_or_null(80 * block_size);
  REQUIRE(res != nullptr);
  REQUIRE(space.get_available_memory() == capacity - 80 * block_size);
  CHECK(space.should_downgrade_memory());
  CHECK_FALSE(space.should_stop_downgrading_memory());
  CHECK(space.get_amount_to_downgrade() == 80 * block_size - config.downgrade_stop_threshold());

  // 70% in use: below the trigger but above the 65% stop, so downgrading goes on.
  res.reset();
  res = space.make_reservation_or_null(70 * block_size);
  REQUIRE(res != nullptr);
  CHECK_FALSE(space.should_downgrade_memory());
  CHECK_FALSE(space.should_stop_downgrading_memory());
  CHECK(space.get_amount_to_downgrade() == 70 * block_size - config.downgrade_stop_threshold());

  // 60% in use: below the stop.
  res.reset();
  res = space.make_reservation_or_null(60 * block_size);
  REQUIRE(res != nullptr);
  CHECK_FALSE(space.should_downgrade_memory());
  CHECK(space.should_stop_downgrading_memory());
  CHECK(space.get_amount_to_downgrade() == 0);
}

TEST_CASE("Device-Specific Memory Reservations", "[memory_space]")
{
  auto manager = createSingleDeviceMemoryManager();

  // Memory size constants
  const size_t gpu_allocation_size  = 200ull * 1024 * 1024;   // 200MB
  const size_t host_allocation_size = 500ull * 1024 * 1024;   // 500MB
  const size_t disk_allocation_size = 1000ull * 1024 * 1024;  // 1GB

  auto gpu_device_0 = manager->get_memory_space(Tier::GPU, 0);
  auto host_numa_0  = manager->get_memory_space(Tier::HOST, 0);

  {
    // Test reservation on GPU device
    auto gpu_reservation =
      manager->request_reservation(specific_memory_space(Tier::GPU, 0), gpu_allocation_size);
    REQUIRE(gpu_reservation != nullptr);
    REQUIRE(gpu_reservation->tier() == Tier::GPU);
    REQUIRE(gpu_reservation->device_id() == 0);
    REQUIRE(gpu_reservation->size() == gpu_allocation_size);

    // Check memory accounting on GPU device
    REQUIRE(gpu_device_0->get_total_reserved_memory() == gpu_allocation_size);
    REQUIRE(gpu_device_0->get_active_reservation_count() == 1);
    REQUIRE(gpu_device_0->get_available_memory() == expected_gpu_capacity - gpu_allocation_size);

    // // Check that other devices are unaffected
    REQUIRE(host_numa_0->get_total_reserved_memory() == 0);
    REQUIRE(host_numa_0->get_active_reservation_count() == 0);

    // // Test reservation on HOST NUMA node
    auto host_reservation =
      manager->request_reservation(any_memory_space_in_tier(Tier::HOST), host_allocation_size);
    REQUIRE(host_reservation != nullptr);
    REQUIRE(host_reservation->tier() == Tier::HOST);
    REQUIRE(host_reservation->device_id() == 0);
    REQUIRE(host_reservation->size() == host_allocation_size);

    // // Check HOST memory accounting
    REQUIRE(host_numa_0->get_total_reserved_memory() == host_allocation_size);
    REQUIRE(host_numa_0->get_active_reservation_count() == 1);
    REQUIRE(host_numa_0->get_available_memory() == expected_host_capacity - host_allocation_size);
  }

  // Verify cleanup
  REQUIRE(gpu_device_0->get_total_reserved_memory() == 0);
  REQUIRE(gpu_device_0->get_active_reservation_count() == 0);
  REQUIRE(gpu_device_0->get_available_memory() == expected_gpu_capacity);

  REQUIRE(host_numa_0->get_total_reserved_memory() == 0);
  REQUIRE(host_numa_0->get_active_reservation_count() == 0);
  REQUIRE(host_numa_0->get_available_memory() == expected_host_capacity);
}

TEST_CASE("Reservation Strategies with Single Device", "[memory_space]")
{
  auto manager = createSingleDeviceMemoryManager();

  // Test allocation sizes
  const size_t small_allocation  = 25ull * 1024 * 1024;   // 25MB
  const size_t medium_allocation = 50ull * 1024 * 1024;   // 50MB
  const size_t large_allocation  = 100ull * 1024 * 1024;  // 100MB

  // Test requesting reservation in any GPU
  auto gpu_any_reservation =
    manager->request_reservation(any_memory_space_in_tier(Tier::GPU), medium_allocation);
  REQUIRE(gpu_any_reservation != nullptr);
  REQUIRE(gpu_any_reservation->tier() == Tier::GPU);
  REQUIRE(gpu_any_reservation->size() == medium_allocation);

  // Should pick the single GPU device (device 0)
  REQUIRE(gpu_any_reservation->device_id() == 0);

  // Test requesting reservation across multiple tiers (simulates "anywhere")
  std::vector<Tier> any_tier_preferences = {Tier::GPU, Tier::HOST, Tier::DISK};
  auto anywhere_reservation =
    manager->request_reservation(any_memory_space_in_tiers(any_tier_preferences), small_allocation);
  REQUIRE(anywhere_reservation != nullptr);
  REQUIRE(anywhere_reservation->size() == small_allocation);

  // Should pick any available memory space
  Tier selected_tier = anywhere_reservation->tier();
  REQUIRE(
    (selected_tier == Tier::GPU || selected_tier == Tier::HOST || selected_tier == Tier::DISK));

  // Test specific memory space in tiers list with HOST preference
  std::vector<Tier> tier_preferences = {Tier::HOST, Tier::GPU, Tier::DISK};
  auto preference_reservation =
    manager->request_reservation(any_memory_space_in_tiers(tier_preferences), large_allocation);
  REQUIRE(preference_reservation != nullptr);
  REQUIRE(preference_reservation->size() == large_allocation);

  // Should prefer HOST first
  REQUIRE(preference_reservation->tier() == Tier::HOST);
}

SCENARIO("multi-reservation memory_resource mismatch", "[memory_space]")
{
  auto manager = createSingleDeviceMemoryManager();

  const size_t res_size         = 1ull * 1024 * 1024;  // 1MB
  const size_t small_alloc_size = res_size / 2;        // 512KB
  const size_t large_alloc_size = res_size * 2;        // 2MB

  GIVEN("Two reservations of 1MB each on different on different streams")
  {
    auto res1 = manager->request_reservation(specific_memory_space{Tier::GPU, 0}, res_size);
    auto res2 = manager->request_reservation(specific_memory_space{Tier::GPU, 0}, res_size);

    auto* mr = res1->get_memory_resource_of<Tier::GPU>();
    rmm::cuda_stream stream1, stream2;

    mr->attach_reservation_to_tracker(stream1, std::move(res1));
    mr->attach_reservation_to_tracker(stream2, std::move(res2));

    WHEN("releasing allocation from a different memory resource")
    {
      auto upstrem_leftover = mr->get_available_memory();
      REQUIRE(mr->get_available_memory(stream1) == upstrem_leftover + res_size);
      REQUIRE(mr->get_available_memory(stream2) == upstrem_leftover + res_size);
      auto* buff1 = mr->allocate(stream1, small_alloc_size, alignof(std::max_align_t));
      REQUIRE(mr->get_allocated_bytes(stream1) == small_alloc_size);
      REQUIRE(mr->get_available_memory(stream1) ==
              mr->get_available_memory() + res_size - small_alloc_size);

      auto* buff2 = mr->allocate(stream2, large_alloc_size, alignof(std::max_align_t));
      REQUIRE(mr->get_allocated_bytes(stream2) == large_alloc_size);
      REQUIRE(mr->get_available_memory(stream2) == mr->get_available_memory());
      THEN(
        "allocations from another memory resource is absorbed by other stream as extra reservation")
      {
        mr->deallocate(stream1, buff2, large_alloc_size, alignof(std::max_align_t));
        CHECK(mr->get_available_memory_print(stream1) ==
              mr->get_available_memory() + large_alloc_size + res_size - small_alloc_size);

        mr->deallocate(stream2, buff1, small_alloc_size, alignof(std::max_align_t));
        CHECK(mr->get_available_memory_print(stream2) == mr->get_available_memory());
      }
    }
  }
}

SCENARIO("Peak Tracking On Streams with Reservation", "[memory_space][tracking]")
{
  auto manager                  = createSingleDeviceMemoryManager();
  const size_t reservation_size = 2048;
  const size_t chunk_size       = 1024;

  GIVEN("A reservation of specific size[= 2048] on GPU")
  {
    auto res = manager->request_reservation(specific_memory_space{Tier::GPU, 0}, reservation_size);
    REQUIRE(res->size() == reservation_size);
    REQUIRE(res->tier() == Tier::GPU);
    auto* mr = res->get_memory_resource_of<Tier::GPU>();
    REQUIRE(mr != nullptr);

    rmm::cuda_stream other_streams;
    rmm::cuda_stream reserved_stream;

    std::vector<rmm::device_buffer> ptrs;
    mr->attach_reservation_to_tracker(reserved_stream, std::move(res));

    THEN("reservation is reflected in peak allocated bytes in upstream")
    {
      REQUIRE(mr->get_peak_total_allocated_bytes() == reservation_size);
      REQUIRE(mr->get_peak_allocated_bytes(reserved_stream) == 0);
      REQUIRE(mr->get_peak_allocated_bytes(other_streams) == 0);
    }

    WHEN("allocation within reservation on reserved stream, upstream peak doesn't change")
    {
      ptrs.emplace_back(
        chunk_size, reserved_stream, rmm::device_async_resource_ref{*mr});  // within reservation

      THEN("upstream peak allocated bytes remain the same, only stream peak changes")
      {
        REQUIRE(mr->get_peak_total_allocated_bytes() == reservation_size);
        REQUIRE(mr->get_peak_allocated_bytes(reserved_stream) == chunk_size);
        REQUIRE(mr->get_peak_allocated_bytes(other_streams) == 0);
      }
    }

    WHEN("allocation exceeds reservation on reserved stream, upstream tracks overflow")
    {
      ptrs.emplace_back(
        chunk_size, reserved_stream, rmm::device_async_resource_ref{*mr});  // within reservation
      ptrs.emplace_back(
        chunk_size, reserved_stream, rmm::device_async_resource_ref{*mr});  // fills reservation
      ptrs.emplace_back(
        chunk_size, reserved_stream, rmm::device_async_resource_ref{*mr});  // exceeds reservation

      THEN("peak allocated bytes are tracked correctly")
      {
        // 3 x chunk_size on stream, but only chunk_size overflows beyond the reservation
        auto total_allocated_bytes = mr->get_total_allocated_bytes();
        REQUIRE(total_allocated_bytes == reservation_size + chunk_size);
        REQUIRE(mr->get_peak_total_allocated_bytes() == total_allocated_bytes);
        REQUIRE(mr->get_peak_allocated_bytes(reserved_stream) == 3 * chunk_size);
        REQUIRE(mr->get_peak_allocated_bytes(other_streams) == 0);
      }

      WHEN("allocations are freed")
      {
        std::size_t peak_stream_bytes = mr->get_peak_allocated_bytes(reserved_stream);

        REQUIRE(mr->get_total_allocated_bytes() == reservation_size + chunk_size);
        REQUIRE(mr->get_allocated_bytes(reserved_stream) == 3 * chunk_size);
        mr->reset_stream_reservation(reserved_stream);
        REQUIRE(mr->get_total_allocated_bytes() == reservation_size + chunk_size);
        ptrs.clear();
        REQUIRE(mr->get_total_allocated_bytes() == 0);

        THEN("peak allocated bytes are tracked correctly")
        {
          REQUIRE(mr->get_peak_total_allocated_bytes() == peak_stream_bytes);
          REQUIRE(mr->get_peak_allocated_bytes(reserved_stream) ==
                  0);                                     // doesn't have a tracker attached
          REQUIRE(mr->get_total_allocated_bytes() == 0);  // doesn't have a tracker attached
        }
      }
    }
  }
}

SCENARIO("Reservation Concepts on Single Gpu Manager", "[memory_space]")
{
  auto manager                  = createSingleDeviceMemoryManager();
  const size_t reservation_size = 1024;

  GIVEN("A single gpu manager")
  {
    WHEN("a reservation is made with overflow policy to ignore")
    {
      auto res =
        manager->request_reservation(specific_memory_space{Tier::GPU, 0}, reservation_size);
      REQUIRE(res->size() == reservation_size);
      REQUIRE(res->tier() == Tier::GPU);
      auto* mr = res->get_memory_resource_as<reservation_aware_resource_adaptor>();
      REQUIRE(mr != nullptr);

      rmm::cuda_stream reserved_stream;
      rmm::cuda_stream other_streams;
      mr->attach_reservation_to_tracker(reserved_stream, std::move(res));

      THEN("upstream and others see it as allocated/unavailable")
      {
        REQUIRE(mr->get_total_allocated_bytes() == 1024);
        REQUIRE(mr->get_available_memory(other_streams) ==
                expected_gpu_capacity - reservation_size);
        REQUIRE(mr->get_allocated_bytes(other_streams) == 0);
      }

      THEN("only reserved stream has access to it")
      {
        REQUIRE(mr->get_available_memory(reserved_stream) == expected_gpu_capacity);
        REQUIRE(mr->get_allocated_bytes(reserved_stream) == 0);
      }

      THEN("allocation within the reservations are seen by upstream/other stream")
      {
        std::size_t allocation_size = 512;
        void* ptr = mr->allocate(reserved_stream, allocation_size, alignof(std::max_align_t));
        REQUIRE(mr->get_total_allocated_bytes() == reservation_size);
        REQUIRE(mr->get_available_memory(other_streams) ==
                expected_gpu_capacity - reservation_size);
        REQUIRE(mr->get_allocated_bytes(other_streams) == 0);
        REQUIRE(mr->get_available_memory(reserved_stream) ==
                expected_gpu_capacity - allocation_size);
        REQUIRE(mr->get_allocated_bytes(reserved_stream) == allocation_size);
        mr->deallocate(reserved_stream, ptr, allocation_size, alignof(std::max_align_t));
      }

      THEN("allocation beyond the reservations are made from the upstream")
      {
        std::size_t allocation_size = reservation_size * 2;
        void* ptr = mr->allocate(reserved_stream, allocation_size, alignof(std::max_align_t));
        REQUIRE(mr->get_total_allocated_bytes() == allocation_size);
        REQUIRE(mr->get_available_memory(other_streams) == expected_gpu_capacity - allocation_size);
        REQUIRE(mr->get_allocated_bytes(other_streams) == 0);
        REQUIRE(mr->get_available_memory(reserved_stream) ==
                expected_gpu_capacity - allocation_size);
        REQUIRE(mr->get_allocated_bytes(reserved_stream) == allocation_size);
        mr->deallocate(reserved_stream, ptr, allocation_size, alignof(std::max_align_t));
      }
    }
  }
}

SCENARIO("Reservation Overflow Policy", "[memory_space][.overflow_policy]")
{
  auto manager                  = createSingleDeviceMemoryManager();
  const size_t reservation_size = 1024;

  GIVEN("A single gpu manager")
  {
    WHEN("allocation beyond reservation with ignore policy")
    {
      auto res =
        manager->request_reservation(specific_memory_space{Tier::GPU, 0}, reservation_size);
      REQUIRE(res->tier() == Tier::GPU);
      REQUIRE(res->size() == reservation_size);
      auto* mr = res->get_memory_resource_of<Tier::GPU>();
      REQUIRE(mr != nullptr);

      rmm::cuda_stream stream;
      mr->attach_reservation_to_tracker(
        stream, std::move(res), std::make_unique<ignore_reservation_limit_policy>());

      THEN("total reservation doesn't change")
      {
        auto* buffer = mr->allocate(stream, reservation_size * 2, alignof(std::max_align_t));
        REQUIRE(mr->get_total_reserved_bytes() == reservation_size);
        REQUIRE(mr->get_total_allocated_bytes() == reservation_size * 2);
        mr->deallocate(stream, buffer, reservation_size * 2, alignof(std::max_align_t));
      }
    }

    WHEN("allocation beyond reservation with fail policy")
    {
      auto res =
        manager->request_reservation(specific_memory_space{Tier::GPU, 0}, reservation_size);
      REQUIRE(res->tier() == Tier::GPU);
      REQUIRE(res->size() == reservation_size);

      auto* mr = res->get_memory_resource_as<reservation_aware_resource_adaptor>();
      REQUIRE(mr != nullptr);

      rmm::cuda_stream stream;
      mr->attach_reservation_to_tracker(
        stream, std::move(res), std::make_unique<fail_reservation_limit_policy>());

      THEN("oom on allocation")
      {
        REQUIRE_THROWS_AS(mr->allocate(stream, reservation_size * 2, alignof(std::max_align_t)),
                          rmm::bad_alloc);
      }
    }

    WHEN("allocation beyond reservation with increase policy")
    {
      auto res =
        manager->request_reservation(specific_memory_space{Tier::GPU, 0}, reservation_size);
      REQUIRE(res->tier() == Tier::GPU);
      REQUIRE(res->size() == reservation_size);

      auto* mr = res->get_memory_resource_of<Tier::GPU>();
      REQUIRE(mr != nullptr);

      rmm::cuda_stream stream;
      mr->attach_reservation_to_tracker(
        stream, std::move(res), std::make_unique<increase_reservation_limit_policy>(2.0));

      THEN("increased reservation on allocation")
      {
        auto* buffer = mr->allocate(stream, reservation_size * 2, alignof(std::max_align_t));
        REQUIRE(mr->get_total_reserved_bytes() >= reservation_size * 2);
        REQUIRE(mr->get_total_allocated_bytes() >= reservation_size * 2);
        mr->deallocate(stream, buffer, reservation_size * 2, alignof(std::max_align_t));
      }
    }
  }
}

SCENARIO("Reservation On Multi Gpu System", "[memory_space][.multi-device]")
{
  int device_count = 0;
  REQUIRE(cudaGetDeviceCount(&device_count) == cudaSuccess);
  if (device_count < 2) { CUCASCADE_SKIP_MISSING_HARDWARE("requires at least two CUDA devices"); }

  auto manager = createDualGpuMemoryManager();

  auto gpu_device_0 = manager->get_memory_space(Tier::GPU, 0);
  auto gpu_device_1 = manager->get_memory_space(Tier::GPU, 1);
  auto host_numa_0  = manager->get_memory_space(Tier::HOST, 0);

  // Test that we can get default allocators from each device
  auto gpu_0_allocator  = gpu_device_0->get_default_allocator();
  auto gpu_1_allocator  = gpu_device_1->get_default_allocator();
  auto host_0_allocator = host_numa_0->get_default_allocator();

  // Test that allocators are valid (basic smoke test)
  (void)gpu_0_allocator;
  (void)gpu_1_allocator;
  (void)host_0_allocator;

  GIVEN("Dual gpu manager")
  {
    auto* gpu_space = manager->get_memory_space(Tier::GPU, 0);
    auto* mr        = gpu_space->get_memory_resource_as<reservation_aware_resource_adaptor>();
    REQUIRE(mr != nullptr);

    WHEN("a reservation doesn't fit on gpu 0 but fits on gpu 1")
    {
      size_t large_reservation = expected_gpu_capacity * limit_ratio - 1024;
      auto res =
        manager->request_reservation(specific_memory_space{Tier::GPU, 0}, large_reservation);
      REQUIRE(res->size() == large_reservation);
      REQUIRE(res->tier() == Tier::GPU);
      REQUIRE(res->device_id() == 0);

      THEN("reservation made on gpu 1")
      {
        auto other_res =
          manager->request_reservation(any_memory_space_in_tier{Tier::GPU}, large_reservation);
        REQUIRE(other_res->size() == large_reservation);
        REQUIRE(other_res->tier() == Tier::GPU);
        REQUIRE(other_res->device_id() == 1);
      }
    }
  }
}

SCENARIO("Host Reservation", "[memory_space][host_reservation]")
{
  auto manager                 = createSingleDeviceMemoryManager();
  std::size_t reservation_size = 2UL << 20;
  std::size_t small_allocation = 1UL << 20;
  std::size_t large_allocation = 4UL << 20;

  GIVEN("making a host reservation")
  {
    auto reservation =
      manager->request_reservation(any_memory_space_in_tier{Tier::HOST}, reservation_size);
    REQUIRE(reservation->size() == reservation_size);
    REQUIRE(reservation->tier() == Tier::HOST);
    auto* mr = reservation->get_memory_resource_of<Tier::HOST>();
    REQUIRE(mr != nullptr);
    REQUIRE(mr->get_total_allocated_bytes() == reservation_size);

    WHEN("allocation made larger than reservation")
    {
      auto free_memory_before = mr->get_available_memory();
      auto blocks             = mr->allocate_multiple_blocks(large_allocation, reservation.get());

      THEN("upstream and others see it as allocated/unavailable")
      {
        REQUIRE(mr->get_available_memory() < free_memory_before);
        REQUIRE(mr->get_total_reserved_bytes() == reservation_size);
        REQUIRE(mr->get_total_allocated_bytes() == large_allocation);
      }

      blocks.reset(nullptr);

      THEN("after deallocation, reservation is still held, extra is freed")
      {
        REQUIRE(mr->get_available_memory() == free_memory_before);
        REQUIRE(mr->get_total_reserved_bytes() == reservation_size);
        REQUIRE(mr->get_total_allocated_bytes() == reservation_size);
      }
    }

    WHEN("allocation made fits inside reservation")
    {
      rmm::cuda_stream stream;
      auto free_memory_before = mr->get_available_memory();
      auto blocks             = mr->allocate_multiple_blocks(small_allocation, reservation.get());

      THEN("upstream and others see doesn't change")
      {
        REQUIRE(mr->get_available_memory() == free_memory_before);
        REQUIRE(mr->get_total_reserved_bytes() == reservation_size);
        REQUIRE(mr->get_total_allocated_bytes() == reservation_size);
      }

      blocks.reset(nullptr);

      THEN("after deallocation, reservation is still held")
      {
        REQUIRE(mr->get_available_memory() == free_memory_before);
        REQUIRE(mr->get_total_reserved_bytes() == reservation_size);
        REQUIRE(mr->get_total_allocated_bytes() == reservation_size);
      }
    }

    WHEN("reservation is freed before allocation")
    {
      rmm::cuda_stream stream;
      auto free_memory_before = mr->get_available_memory();
      auto blocks             = mr->allocate_multiple_blocks(small_allocation, reservation.get());
      reservation.reset();

      THEN("upstream shrink the reservation to fit")
      {
        REQUIRE(mr->get_total_reserved_bytes() == 0);
        REQUIRE(mr->get_total_allocated_bytes() == small_allocation);
      }

      blocks.reset(nullptr);

      THEN("after deallocation, reservation is still held")
      {
        REQUIRE(mr->get_total_reserved_bytes() == 0);
        REQUIRE(mr->get_total_allocated_bytes() == 0);
      }
    }
  }
}

//===----------------------------------------------------------------------===//
// Blocking reservations
//===----------------------------------------------------------------------===//

namespace {

using cucascade::test::becomes_ready;
using cucascade::test::run_detached;
using cucascade::test::stays_blocked;

constexpr std::size_t wait_block_size = 1UL << 20;
constexpr std::size_t wait_capacity   = 8 * wait_block_size;

host_memory_space_config make_wait_host_config()
{
  return cucascade::test::malloc_host_space_config(0, wait_capacity, wait_block_size, 4);
}

std::shared_ptr<memory_reservation_manager> make_host_only_manager()
{
  std::vector<memory_space_config> configs;
  configs.emplace_back(make_wait_host_config());
  return std::make_shared<memory_reservation_manager>(std::move(configs));
}

/**
 * A reservation made on a detached thread, with shared ownership of the manager or memory space
 * it came from, so that it is released before its memory space is destroyed even if the test
 * gives up on the thread.
 */
struct held_reservation {
  std::shared_ptr<void> owner;
  std::unique_ptr<reservation> res;  // Declared after owner so that it is destroyed first.
};

template <typename Strategy>
std::future<held_reservation> request_detached(std::shared_ptr<memory_reservation_manager> manager,
                                               Strategy strategy,
                                               std::size_t size)
{
  return run_detached([manager = std::move(manager), strategy = std::move(strategy), size] {
    return held_reservation{manager, manager->request_reservation(strategy, size)};
  });
}

std::future<held_reservation> make_reservation_detached(std::shared_ptr<memory_space> space,
                                                        std::size_t size)
{
  return run_detached([space = std::move(space), size] {
    return held_reservation{space, space->make_reservation(size)};
  });
}

}  // namespace

TEST_CASE("request_reservation returns nullptr when no memory space is a candidate",
          "[memory_space][blocking_reservation]")
{
  auto manager = make_host_only_manager();
  memory_space_id const host_id{Tier::HOST, 0};
  std::future<held_reservation> result;

  SECTION("downgrade")
  {
    result = request_detached(
      manager, any_memory_space_to_downgrade{host_id, Tier::DISK}, wait_block_size);
  }
  SECTION("upgrade")
  {
    result =
      request_detached(manager, any_memory_space_to_upgrade{host_id, Tier::GPU}, wait_block_size);
  }
  SECTION("unknown specific memory space")
  {
    result = request_detached(manager, specific_memory_space{Tier::HOST, 1}, wait_block_size);
  }
  SECTION("tier without memory spaces")
  {
    result = request_detached(manager, any_memory_space_in_tier{Tier::DISK}, wait_block_size);
  }
  SECTION("preferred tier without memory spaces")
  {
    result = request_detached(manager,
                              any_memory_space_in_tier_with_preference{Tier::GPU, std::size_t{0}},
                              wait_block_size);
  }
  SECTION("tiers without memory spaces")
  {
    result = request_detached(manager,
                              any_memory_space_in_tiers{std::vector<Tier>{Tier::GPU, Tier::DISK}},
                              wait_block_size);
  }

  REQUIRE(becomes_ready(result));
  CHECK(result.get().res == nullptr);
}

TEST_CASE("request_reservation grants a reservation that fits immediately",
          "[memory_space][blocking_reservation]")
{
  auto manager = make_host_only_manager();

  auto specific = request_detached(manager, specific_memory_space{Tier::HOST, 0}, wait_block_size);
  REQUIRE(becomes_ready(specific));
  auto specific_res = specific.get().res;
  REQUIRE(specific_res != nullptr);
  CHECK(specific_res->tier() == Tier::HOST);
  CHECK(specific_res->size() == wait_block_size);

  auto any = request_detached(manager, any_memory_space_in_tier{Tier::HOST}, 2 * wait_block_size);
  REQUIRE(becomes_ready(any));
  auto any_res = any.get().res;
  REQUIRE(any_res != nullptr);
  CHECK(any_res->tier() == Tier::HOST);
  CHECK(any_res->size() == 2 * wait_block_size);

  CHECK(manager->get_memory_space(Tier::HOST, 0)->get_available_memory() ==
        wait_capacity - 3 * wait_block_size);
}

TEST_CASE("manager shutdown wakes every blocked request_reservation",
          "[memory_space][blocking_reservation][threading]")
{
  constexpr int num_waiters = 4;
  auto manager              = make_host_only_manager();
  auto full = manager->get_memory_space(Tier::HOST, 0)->make_reservation_or_null(wait_capacity);
  REQUIRE(full != nullptr);

  std::vector<std::future<held_reservation>> results;
  for (int i = 0; i < num_waiters; ++i) {
    if (i % 2 == 0) {
      results.push_back(
        request_detached(manager, specific_memory_space{Tier::HOST, 0}, wait_block_size));
    } else {
      results.push_back(
        request_detached(manager, any_memory_space_in_tier{Tier::HOST}, wait_block_size));
    }
  }
  for (auto& result : results) {
    CHECK(stays_blocked(result));
  }

  manager->shutdown();
  for (auto& result : results) {
    REQUIRE(becomes_ready(result));
    CHECK(result.get().res == nullptr);
  }
}

TEST_CASE("make_reservation wakes a blocked caller that fits behind one that does not",
          "[memory_space][blocking_reservation][threading]")
{
  auto space = std::make_shared<memory_space>(make_wait_host_config());
  // Held throughout so that waiters are woken by releases rather than by having no
  // outstanding reservation to wait for.
  auto anchor = space->make_reservation_or_null(wait_block_size);
  auto rest   = space->make_reservation_or_null(wait_capacity - 2 * wait_block_size);
  auto small  = space->make_reservation_or_null(wait_block_size);
  REQUIRE(anchor != nullptr);
  REQUIRE(rest != nullptr);
  REQUIRE(small != nullptr);

  auto large = make_reservation_detached(space, wait_capacity);
  CHECK(stays_blocked(large));
  auto fits = make_reservation_detached(space, wait_block_size);
  CHECK(stays_blocked(fits));

  // Frees enough for the second caller only.
  small.reset();
  REQUIRE(becomes_ready(fits));
  auto fits_res = fits.get().res;
  REQUIRE(fits_res != nullptr);
  CHECK(fits_res->size() == wait_block_size);
  CHECK(stays_blocked(large));

  fits_res.reset();
  rest.reset();
  anchor.reset();
  REQUIRE(becomes_ready(large));
  auto large_res = large.get().res;
  REQUIRE(large_res != nullptr);
  CHECK(large_res->size() == wait_capacity);
}

TEST_CASE("request_reservation grants available memory to a caller that already holds some",
          "[memory_space][blocking_reservation][threading]")
{
  auto manager = make_host_only_manager();
  specific_memory_space const host{Tier::HOST, 0};

  // A holds one block while B blocks waiting for all of them.
  auto a_first = request_detached(manager, host, wait_block_size);
  REQUIRE(becomes_ready(a_first));
  auto a_first_res = a_first.get().res;
  REQUIRE(a_first_res != nullptr);
  auto b = request_detached(manager, host, wait_capacity);
  CHECK(stays_blocked(b));

  // A asks for one more block while seven are free: it must not wait for B.
  auto a_second = request_detached(manager, host, wait_block_size);
  REQUIRE(becomes_ready(a_second));
  auto a_second_res = a_second.get().res;
  REQUIRE(a_second_res != nullptr);
  CHECK(a_second_res->size() == wait_block_size);
  CHECK(stays_blocked(b));

  a_first_res.reset();
  a_second_res.reset();
  REQUIRE(becomes_ready(b));
  auto b_res = b.get().res;
  REQUIRE(b_res != nullptr);
  CHECK(b_res->size() == wait_capacity);
}

TEST_CASE("make_reservation_upto rounds host reservations up to a whole block", "[memory_space]")
{
  memory_space space{make_wait_host_config()};

  auto res = space.make_reservation_upto(1);
  REQUIRE(res != nullptr);
  CHECK(res->size() == wait_block_size);
  CHECK(space.get_available_memory() == wait_capacity - wait_block_size);
}
