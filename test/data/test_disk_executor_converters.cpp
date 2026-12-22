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

// The DISK converters of a space that was given an io_executor: their I/O is jobs of the
// executor, and the space never gets an io context.

#include "utils/cudf_test_utils.hpp"
#include "utils/disk_test_utils.hpp"
#include "utils/mock_test_utils.hpp"

#include <cucascade/cudf/builtin_converters.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/data/representation_converter.hpp>
#include <cucascade/io/file/driver_sets.hpp>
#include <cucascade/io/file/io_executor.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/numa_region_pinned_host_allocator.hpp>

#include <cudf/column/column.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>

#include <rmm/cuda_stream.hpp>

#include <catch2/catch_all.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

using namespace cucascade;

namespace {

constexpr std::size_t block = 1UL << 20;  // of the staging

/// Two columns of numbers that differ in every row: 12 MiB, so a spill is many chunks.
[[nodiscard]] std::unique_ptr<cudf::table> numbers(rmm::cuda_stream_view stream)
{
  constexpr cudf::size_type rows = 1 << 20;
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(
    cudf::sequence(rows, cudf::numeric_scalar<std::int64_t>(7, true, stream), stream));
  columns.push_back(
    cudf::sequence(rows, cudf::numeric_scalar<std::int32_t>(-3, true, stream), stream));
  return std::make_unique<cudf::table>(std::move(columns));
}

}  // namespace

TEST_CASE("the DISK converters of a space with an io_executor spill and restore through it",
          "[disk][executor]")
{
  if (!test::io_uring_usable()) { SKIP("io_uring is not usable in this process"); }
  memory::numa_region_pinned_host_memory_resource upstream{0};
  memory::fixed_size_host_memory_resource staging{
    0, upstream, 32 * block, 32 * block, block, 16, 1};
  io::file::io_executor_options options;
  options.nodes = {{0, &staging, 8 * block}};
  options.gpus  = {{0, 0}};
  io::file::io_executor io{std::move(options)};

  auto gpu_space  = test::make_mock_memory_space(memory::Tier::GPU, 0);
  auto host_space = test::make_mock_memory_space(memory::Tier::HOST, 0);
  auto disk_space = test::make_disk_space(disk_io_backend::automatic, 7);
  REQUIRE(disk_space != nullptr);
  disk_space->set_io_executor(&io);

  representation_converter_registry registry;
  register_builtin_converters(registry);
  rmm::cuda_stream stream;
  auto original = std::make_unique<gpu_table_representation>(
    numbers(stream), *gpu_space, ::cuda::stream_ref{stream});

  SECTION("device memory: GPU -> disk -> GPU")
  {
    auto on_disk = registry.convert<disk_data_representation>(*original, disk_space.get(), stream);
    auto const path = on_disk->get_disk_table().file_path;
    CHECK(std::filesystem::exists(path));
    auto restored = registry.convert<gpu_table_representation>(*on_disk, gpu_space.get(), stream);
    test::expect_cudf_tables_equal_on_stream(
      original->get_table_view(), restored->get_table_view(), stream);
    on_disk.reset();
    CHECK_FALSE(std::filesystem::exists(path));
  }

  SECTION("device memory of a space that asked for cuFile: GPU -> disk -> GPU")
  {
    disk_space->set_io_executor(&io, 0, /*gds=*/true);
    auto probe =
      io.acquire_ticket(io::file::io_capabilities::DEVICE,
                        io::file::io_intent::IN_OUT,
                        io::file::io_priority::SPILLING,
                        1,
                        1,
                        io::file::placement{.gpu = 0, .kind = io::file::store_kind::gds});
    REQUIRE(probe.gds != nullptr);
    // Without libcufile the set falls back to io_uring, and the spill still works.
    auto const cufile = probe.gds->ready() && probe.gds->ready_to_write();
    auto on_disk  = registry.convert<disk_data_representation>(*original, disk_space.get(), stream);
    auto restored = registry.convert<gpu_table_representation>(*on_disk, gpu_space.get(), stream);
    test::expect_cudf_tables_equal_on_stream(
      original->get_table_view(), restored->get_table_view(), stream);
    // Only io_uring's device transfers take blocks of the host staging.
    if (cufile) { CHECK(staging.get_free_blocks() == staging.get_total_blocks()); }
  }

  SECTION("host memory: GPU -> host -> disk -> host -> GPU")
  {
    auto on_host  = registry.convert<host_data_representation>(*original, host_space.get(), stream);
    auto on_disk  = registry.convert<disk_data_representation>(*on_host, disk_space.get(), stream);
    auto back     = registry.convert<host_data_representation>(*on_disk, host_space.get(), stream);
    auto restored = registry.convert<gpu_table_representation>(*back, gpu_space.get(), stream);
    test::expect_cudf_tables_equal_on_stream(
      original->get_table_view(), restored->get_table_view(), stream);
  }

  CHECK(disk_space->get_io_context() == nullptr);  // the executor did all of it
  CHECK(io.staging().reserved(0) == 0);
}
