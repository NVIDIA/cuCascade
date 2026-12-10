/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// libcudf 26.10 (the stable envs): <cudf/ast/expressions.hpp>, reached through
// <cudf/io/parquet.hpp>, uses std::variant without including <variant>. It must
// come first, which include regrouping would undo.
// clang-format off
#include <variant>
// clang-format on

#include "utils/cudf_test_utils.hpp"
#include "utils/hardware_requirements.hpp"

#include <cudf_test/column_wrapper.hpp>

#include <cucascade/memory/numa_pinned_host_tcache_resource.hpp>
#include <cucascade/memory/pinned_host_mempool_resource.hpp>
#include <cucascade/memory/pinned_host_tcache_resource.hpp>
#include <cucascade/memory/thread_numa.hpp>

#include <cudf/concatenate.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/types.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

using cucascade::memory::numa_pinned_host_tcache_config;
using cucascade::memory::numa_pinned_host_tcache_resource;
using cucascade::memory::numa_thread_policy;
using cucascade::memory::pinned_host_mempool_config;
using cucascade::memory::pinned_host_mempool_resource;

namespace {

/// Copyable view of the (non-copyable) wrapper, which `resource_ref` needs; the
/// resource must outlive it. Mirrors Sirius's host_device_resource_view.
class numa_view {
 public:
  explicit numa_view(numa_pinned_host_tcache_resource& mr) noexcept : _mr(&mr) {}
  void* allocate(::cuda::stream_ref stream,
                 std::size_t bytes,
                 std::size_t alignment = alignof(std::max_align_t))
  {
    return _mr->allocate(stream, bytes, alignment);
  }
  void deallocate(::cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = alignof(std::max_align_t)) noexcept
  {
    _mr->deallocate(stream, ptr, bytes, alignment);
  }
  void* allocate_sync(std::size_t bytes, std::size_t alignment = alignof(std::max_align_t))
  {
    return _mr->allocate_sync(bytes, alignment);
  }
  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = alignof(std::max_align_t)) noexcept
  {
    _mr->deallocate_sync(ptr, bytes, alignment);
  }
  friend bool operator==(numa_view const& a, numa_view const& b) noexcept { return a._mr == b._mr; }
  friend void get_property(numa_view const&, ::cuda::mr::device_accessible) noexcept {}
  friend void get_property(numa_view const&, ::cuda::mr::host_accessible) noexcept {}

 private:
  numa_pinned_host_tcache_resource* _mr;
};

/// Test resolver: threads alternate between the two (virtual) nodes, so
/// cuDF's own threads allocate and free on different nodes.
std::atomic<int> g_base_node{0};
std::atomic<int> g_next_thread{0};
int alternating_node() noexcept
{
  thread_local int const mine = g_next_thread.fetch_add(1) % 2;
  return g_base_node.load() + mine;
}

/// Installs a pinned resource and threshold for cuDF; restores the previous ones.
class scoped_cudf_pinned_resource {
 public:
  scoped_cudf_pinned_resource(rmm::host_device_async_resource_ref ref, std::size_t threshold)
    : _threshold(cudf::get_allocate_host_as_pinned_threshold()),
      _previous(cudf::set_pinned_memory_resource(ref))
  {
    cudf::set_allocate_host_as_pinned_threshold(threshold);
  }
  ~scoped_cudf_pinned_resource()
  {
    cudf::set_allocate_host_as_pinned_threshold(_threshold);
    cudf::set_pinned_memory_resource(_previous);
  }
  scoped_cudf_pinned_resource(scoped_cudf_pinned_resource const&)            = delete;
  scoped_cudf_pinned_resource& operator=(scoped_cudf_pinned_resource const&) = delete;

 private:
  std::size_t _threshold;
  rmm::host_device_async_resource_ref _previous;
};

}  // namespace

TEST_CASE("numa_pinned_host_tcache_resource backs cuDF's pinned memory",
          "[numa_pinned_host_tcache][cudf]")
{
  if (!pinned_host_mempool_resource::is_supported()) {
    CUCASCADE_SKIP_MISSING_HARDWARE("host-NUMA CUDA memory pools are not supported");
  }
  pinned_host_mempool_config upstream_cfg;
  int const node                 = std::max(cucascade::memory::refresh_thread_numa_node(), 0);
  upstream_cfg.numa_nodes        = {node};
  upstream_cfg.initial_pool_size = std::size_t{64} << 20;
  pinned_host_mempool_resource upstream(upstream_cfg);
  // Two nodes (the second served from the same pool) and per-call dispatch:
  // cuDF's internal threads free on whichever node they run.
  numa_pinned_host_tcache_config cfg;
  cfg.numa_nodes    = {node, node + 1};
  g_base_node       = node;
  cfg.node_resolver = &alternating_node;  // threads spread over both nodes
  cfg.policy = GENERATE(numa_thread_policy::pinned_threads, numa_thread_policy::migrating_threads);
  numa_pinned_host_tcache_resource mr(upstream, cfg);

  numa_view view{mr};
  rmm::host_device_async_resource_ref const ref{view};
  auto const before = mr.stats().total;
  {
    // Everything cuDF allocates below is freed before the resource is restored.
    scoped_cudf_pinned_resource install(ref, std::size_t{1} << 20);
    rmm::cuda_stream stream;
    ::cuda::stream_ref const sv{stream.value()};

    SECTION("pinned host vectors")
    {
      std::vector<std::int32_t> values(5000);
      std::iota(values.begin(), values.end(), 7);
      auto device = rmm::device_uvector<std::int32_t>(values.size(), sv);
      CUCASCADE_CUDA_TRY(cudaMemcpyAsync(device.data(),
                                         values.data(),
                                         values.size() * sizeof(std::int32_t),
                                         cudaMemcpyHostToDevice,
                                         stream.value()));
      for (int round = 0; round < 50; ++round) {
        auto host = cudf::detail::make_pinned_vector<std::int32_t>(
          cudf::device_span<std::int32_t const>(device.data(), device.size()), sv);
        REQUIRE(std::equal(host.begin(), host.end(), values.begin()));
        auto small = cudf::detail::make_pinned_vector<std::uint8_t>(17, sv);
        REQUIRE(small.size() == 17);
      }
      stream.synchronize();
    }

    SECTION("concatenate")
    {
      cudf::test::fixed_width_column_wrapper<std::int64_t> a({1, 2, 3, 4}, {1, 0, 1, 1});
      cudf::test::fixed_width_column_wrapper<std::int64_t> b({5, 6}, {1, 1});
      cudf::test::strings_column_wrapper sa({"x", "yy", "zzz", ""});
      cudf::test::strings_column_wrapper sb({"pinned", "tcache"});
      cudf::table_view const ta({a, sa});
      cudf::table_view const tb({b, sb});
      // Many pieces: concatenate stages per-piece metadata in pinned host vectors.
      std::vector<cudf::table_view> pieces;
      for (int i = 0; i < 64; ++i) {
        pieces.push_back(i % 2 == 0 ? ta : tb);
      }
      auto const result = cudf::concatenate(pieces, sv);
      stream.synchronize();
      REQUIRE(result->num_rows() == 32 * 6);
      std::vector<cudf::table_view> expected_pieces(pieces.begin(), pieces.end());
      auto const again = cudf::concatenate(expected_pieces, sv);
      REQUIRE(cucascade::test::cudf_tables_have_equal_contents_on_stream(
        result->view(), again->view(), sv));
    }

    SECTION("parquet round trip with statistics")
    {
      std::vector<std::int32_t> ints(20000);
      std::iota(ints.begin(), ints.end(), -5000);
      std::vector<std::string> strings;
      for (std::size_t i = 0; i < ints.size(); ++i) {
        strings.push_back("row-" + std::to_string(i % 977));
      }
      cudf::test::fixed_width_column_wrapper<std::int32_t> col_i(ints.begin(), ints.end());
      cudf::test::strings_column_wrapper col_s(strings.begin(), strings.end());
      cudf::table_view const table({col_i, col_s});

      std::vector<char> buffer;
      auto const write_opts =
        cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, table)
          .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN)
          .row_group_size_rows(5000)
          .build();
      cudf::io::write_parquet(write_opts, sv);
      REQUIRE_FALSE(buffer.empty());

      auto const read_opts =
        cudf::io::parquet_reader_options::builder(
          cudf::io::source_info{cudf::host_span<char const>{buffer.data(), buffer.size()}})
          .build();
      auto const read = cudf::io::read_parquet(read_opts, sv);
      stream.synchronize();
      REQUIRE(read.tbl->num_rows() == static_cast<cudf::size_type>(ints.size()));
      REQUIRE(
        cucascade::test::cudf_tables_have_equal_contents_on_stream(read.tbl->view(), table, sv));
    }
    stream.synchronize();
  }
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  auto const after = mr.stats().total;
  // cuDF allocated through the resource, and gave everything back.
  CHECK(after.refills > before.refills);
  std::uint64_t live = 0;
  for (auto const& c : after.classes) {
    live += c.live_blocks;
  }
  CHECK(live == 0);
  CHECK(after.large_live_bytes == 0);
  CHECK(after.quarantined_blocks == 0);
}
