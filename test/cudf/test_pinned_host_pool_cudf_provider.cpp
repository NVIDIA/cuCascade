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

// TODO(cudf 26.10): cudf 26.10's `cudf/ast/expressions.hpp`, included by `cudf/io/parquet.hpp`,
// uses std::variant without including <variant>, so it must be included before any cudf header.
// Remove once cudf 26.10 is no longer supported.
// clang-format off
#include <variant>
// clang-format on

#include "utils/cudf_test_utils.hpp"

#include <cucascade/cuda/stream.hpp>
#include <cucascade/memory/pinned_host_pool_memory_resource.hpp>

#include <cudf/column/column.hpp>
#include <cudf/filling.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/types.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/pinned_memory.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>

#include <catch2/catch_all.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace {

using cucascade::memory::pinned_host_pool_memory_resource;

/**
 * @brief Forwards every request to an upstream pinned resource and records the largest requested
 *        size in a counter the caller owns.
 *
 * cudf keeps a non-owning reference to the installed resource, so the recorder, its upstream, and
 * the counter must outlive the installation.
 */
class largest_request_recorder {
 public:
  largest_request_recorder(rmm::host_device_async_resource_ref upstream,
                           std::atomic<std::size_t>& largest_request) noexcept
    : _upstream(upstream), _largest_request(&largest_request)
  {
  }

  void* allocate(::cuda::stream_ref stream,
                 std::size_t bytes,
                 std::size_t alignment = alignof(std::max_align_t))
  {
    record(bytes);
    return _upstream.allocate(stream, bytes, alignment);
  }

  void deallocate(::cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = alignof(std::max_align_t)) noexcept
  {
    _upstream.deallocate(stream, ptr, bytes, alignment);
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment = alignof(std::max_align_t))
  {
    record(bytes);
    return _upstream.allocate_sync(bytes, alignment);
  }

  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = alignof(std::max_align_t)) noexcept
  {
    _upstream.deallocate_sync(ptr, bytes, alignment);
  }

  bool operator==(largest_request_recorder const& other) const noexcept
  {
    return _upstream == other._upstream && _largest_request == other._largest_request;
  }

  friend void get_property(largest_request_recorder const&, ::cuda::mr::device_accessible) noexcept
  {
  }
  friend void get_property(largest_request_recorder const&, ::cuda::mr::host_accessible) noexcept {}

 private:
  void record(std::size_t bytes) noexcept
  {
    auto seen = _largest_request->load(std::memory_order_relaxed);
    while (bytes > seen &&
           !_largest_request->compare_exchange_weak(seen, bytes, std::memory_order_relaxed)) {}
  }

  rmm::host_device_async_resource_ref _upstream;
  std::atomic<std::size_t>* _largest_request;
};

// The guards below restore cudf's global pinned settings on destruction. A throw from cudf while
// restoring terminates the test run (preferred to cudf holding a reference to a destroyed
// resource).

/** @brief Sets cudf's pinned threshold and restores the previous threshold on destruction. */
class scoped_cudf_pinned_threshold {
 public:
  explicit scoped_cudf_pinned_threshold(std::size_t threshold)
    : _previous(cudf::get_allocate_host_as_pinned_threshold())
  {
    cudf::set_allocate_host_as_pinned_threshold(threshold);
  }

  scoped_cudf_pinned_threshold(scoped_cudf_pinned_threshold const&)            = delete;
  scoped_cudf_pinned_threshold& operator=(scoped_cudf_pinned_threshold const&) = delete;
  scoped_cudf_pinned_threshold(scoped_cudf_pinned_threshold&&)                 = delete;
  scoped_cudf_pinned_threshold& operator=(scoped_cudf_pinned_threshold&&)      = delete;

  ~scoped_cudf_pinned_threshold() { cudf::set_allocate_host_as_pinned_threshold(_previous); }

 private:
  std::size_t _previous;
};

/**
 * @brief Installs a resource as cudf's pinned provider and restores the previous provider on
 *        destruction.
 */
class scoped_cudf_pinned_provider {
 public:
  explicit scoped_cudf_pinned_provider(rmm::host_device_async_resource_ref provider)
    : _previous(cudf::set_pinned_memory_resource(provider))
  {
  }

  scoped_cudf_pinned_provider(scoped_cudf_pinned_provider const&)            = delete;
  scoped_cudf_pinned_provider& operator=(scoped_cudf_pinned_provider const&) = delete;
  scoped_cudf_pinned_provider(scoped_cudf_pinned_provider&&)                 = delete;
  scoped_cudf_pinned_provider& operator=(scoped_cudf_pinned_provider&&)      = delete;

  ~scoped_cudf_pinned_provider() { cudf::set_pinned_memory_resource(_previous); }

 private:
  rmm::host_device_async_resource_ref _previous;
};

}  // namespace

TEST_CASE("cudf serves pinned requests above 8 KiB from the pinned host pool",
          "[pinned_host_pool][cudf]")
{
  // Maximum slab size of the legacy small_pinned_host_memory_resource (and the pinned threshold
  // documented for it); cudf's unconditional pinned paths still request buffers above it.
  constexpr std::size_t legacy_slab_limit = std::size_t{8} << 10;
  constexpr int test_numa_node            = 0;
  constexpr std::size_t pool_limit        = std::size_t{64} << 20;
  constexpr cudf::size_type num_rows      = 1 << 18;
  constexpr cudf::size_type rows_per_page = 1 << 8;
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  REQUIRE(pool.reserved_bytes() == 0);

  std::atomic<std::size_t> largest_request{0};
  largest_request_recorder recorder{pool, largest_request};
  auto const stream = cudf::get_default_stream();
  {
    scoped_cudf_pinned_threshold const threshold{legacy_slab_limit};
    scoped_cudf_pinned_provider const installed{recorder};

    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(
      cudf::sequence(num_rows, cudf::numeric_scalar<std::int64_t>{0, true, stream}));
    cudf::table const expected{std::move(columns)};

    // cudf's largest pinned requests here are per-page metadata arrays, and pages are bounded below
    // by the page fragment size (default 5000 rows), so shrinking both pushes the metadata request
    // well above 8 KiB.
    std::vector<char> buffer;
    auto const write_options =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{&buffer}, expected.view())
        .max_page_size_rows(rows_per_page)
        .max_page_fragment_size(rows_per_page)
        .build();
    cudf::io::write_parquet(write_options);
    REQUIRE_FALSE(buffer.empty());

    auto const read_options =
      cudf::io::parquet_reader_options::builder(
        cudf::io::source_info{cudf::host_span<char const>{buffer.data(), buffer.size()}})
        .build();
    auto const actual = cudf::io::read_parquet(read_options);
    cucascade::test::expect_cudf_tables_equal_on_stream(
      expected.view(), actual.tbl->view(), stream);
    CHECK(pool.reserved_bytes() > 0);
  }
  stream.sync();

  CHECK(largest_request.load() > legacy_slab_limit);
  CHECK(pool.allocated_bytes() == 0);
}
