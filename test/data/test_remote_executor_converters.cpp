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

// The REMOTE converters of a space that was given an io_executor, against the loopback S3
// server: their I/O is jobs of the executor, and the space never gets an io context.

#include "io/driver/rest_test_utils.hpp"
#include "utils/cudf_test_utils.hpp"
#include "utils/mock_test_utils.hpp"
#include "utils/remote_test_utils.hpp"

#include <cucascade/cudf/builtin_converters.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/remote_data_representation.hpp>
#include <cucascade/data/representation_converter.hpp>
#include <cucascade/io/file/io_executor.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/numa_region_pinned_host_allocator.hpp>

#include <cudf/column/column.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>

#include <rmm/cuda_stream.hpp>

#include <catch2/catch_all.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cucascade;

namespace {

constexpr std::size_t block = 1UL << 20;  // of the staging

/// Two columns of numbers that differ in every row: 12 MiB, so an object is three parts.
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

TEST_CASE("the REMOTE converters of a space with an io_executor spill and restore through it",
          "[remote][executor]")
{
  auto server = test::make_remote_store();
  memory::numa_region_pinned_host_memory_resource upstream{0};
  memory::fixed_size_host_memory_resource staging{
    0, upstream, 64 * block, 64 * block, block, 16, 1};
  io::file::io_executor_options options;
  options.nodes                                 = {{0, &staging, 8 * block}};
  options.gpus                                  = {{0, 0}};
  options.object_store                          = test::driver::options_for(*server, 4);
  options.object_store.config.write_split_bytes = test::remote_part_bytes;
  std::optional<io::file::io_executor> io{std::in_place, std::move(options)};

  auto gpu_space    = test::make_mock_memory_space(memory::Tier::GPU, 0);
  auto host_space   = test::make_mock_memory_space(memory::Tier::HOST, 0);
  auto remote_space = test::make_remote_space(nullptr);
  remote_space->set_io_executor(&*io);

  representation_converter_registry registry;
  register_builtin_converters(registry);
  rmm::cuda_stream stream;
  auto original = std::make_unique<gpu_table_representation>(
    numbers(stream), *gpu_space, ::cuda::stream_ref{stream});

  SECTION("device memory: GPU -> remote -> GPU")
  {
    auto remote =
      registry.convert<remote_data_representation>(*original, remote_space.get(), stream);
    CHECK(remote->get_object_uri().rfind(std::string{test::remote_test_prefix} + "/", 0) == 0);
    CHECK(server->stored_keys().size() == 1);
    CHECK(server->upload_part_count() == 3);
    auto restored = registry.convert<gpu_table_representation>(*remote, gpu_space.get(), stream);
    test::expect_cudf_tables_equal_on_stream(
      original->get_table_view(), restored->get_table_view(), stream);
    CHECK(server->head_count() == 0);  // read by the identity its commit gave

    // The object goes with its representation, and a drain waits for that.
    remote.reset();
    CHECK(io->remover()->drain(std::chrono::seconds{10}));
    CHECK(server->stored_keys().empty());
    CHECK(server->delete_object_count() == 1);
  }

  SECTION("host memory: GPU -> host -> remote -> host -> GPU")
  {
    auto on_host = registry.convert<host_data_representation>(*original, host_space.get(), stream);
    auto remote =
      registry.convert<remote_data_representation>(*on_host, remote_space.get(), stream);
    auto back     = registry.convert<host_data_representation>(*remote, host_space.get(), stream);
    auto restored = registry.convert<gpu_table_representation>(*back, gpu_space.get(), stream);
    test::expect_cudf_tables_equal_on_stream(
      original->get_table_view(), restored->get_table_view(), stream);
    remote.reset();
    CHECK(test::eventually([&] { return server->stored_keys().empty(); }));
  }

  SECTION("a representation that outlives the executor leaves its object to the bucket")
  {
    auto remote =
      registry.convert<remote_data_representation>(*original, remote_space.get(), stream);
    remote_space->set_io_executor(nullptr);
    io.reset();
    remote.reset();
    CHECK(server->stored_keys().size() == 1);
    CHECK(server->delete_object_count() == 0);
  }

  CHECK(remote_space->get_io_context() == nullptr);  // the executor did all of it
  if (io) { CHECK(io->staging().reserved(0) == 0); }
}
