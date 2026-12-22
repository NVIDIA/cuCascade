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

#include "cudf/row_range_detail.hpp"
#include "row_range_test_utils.hpp"
#include "utils/cuda_test_utils.hpp"
#include "utils/hardware_requirements.hpp"
#include "utils/mock_test_utils.hpp"

#include <cudf_test/column_wrapper.hpp>

#include <cucascade/cudf/builtin_row_range_readers.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>

#include <cudf/copying.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

using namespace cucascade;
using namespace cucascade::test::row_range;

TEST_CASE("read_rows_gpu reads a sliced source table", "[row_range_reader_gpu]")
{
  const bool wide         = GENERATE(false, true);
  const std::size_t begin = GENERATE(10u, 80u);
  CAPTURE(wide, begin);
  constexpr std::size_t slice_begin  = 50;
  constexpr std::size_t slice_rows   = 100;
  constexpr std::size_t limit        = 60;
  const auto k                       = std::min(limit, slice_rows - begin);
  const auto absolute                = slice_begin + begin;
  auto cols                          = mixed_columns(200, wide);
  std::shared_ptr<cudf::table> owner = make_table(cols, 200);
  const auto sliced                  = cudf::slice(owner->view(), {50, 150}).front();
  REQUIRE(sliced.column(col_string).offset() == slice_begin);
  const auto bytes = owner->alloc_size();
  test_source src{slice_rows,
                  std::move(cols),
                  std::make_unique<gpu_table_representation>(
                    sliced, std::move(owner), bytes, gpu_space(), shared_stream())};
  const std::vector<std::size_t> columns{col_string, col_float64, col_int32};
  auto slots        = make_slots(src, columns, absolute, k, 3);
  const auto result = read_rows(src, columns, slots, begin, limit);
  REQUIRE(result.rows_written == k);
  REQUIRE(result.source_exhausted == (begin + k == slice_rows));
  REQUIRE(result.data_bytes_written.size() == columns.size());
  for (std::size_t i = 0; i < columns.size(); ++i) {
    const auto& col = src.columns[columns[i]];
    REQUIRE(result.data_bytes_written[i] == col.data_bytes(absolute, k));
    check_slot(col, slots[i], absolute, k, 3);
  }
}

TEST_CASE("read_rows_gpu combines STRING parent and offsets child slices", "[row_range_reader_gpu]")
{
  host_column str;
  str.type         = cudf::type_id::STRING;
  str.wide_offsets = GENERATE(false, true);
  str.offsets      = {0, 1, 3, 6};
  str.data         = {'a', 'b', 'c', 'd', 'e', 'f'};
  CAPTURE(str.wide_offsets);

  // Skip eight empty strings via the offsets child and one more via the parent.
  // Eight keeps even an erroneous byte displacement aligned for either offset width.
  auto padded = str;
  padded.offsets.insert(padded.offsets.begin(), 9, 0);
  std::shared_ptr<cudf::table> owner = make_table({padded}, 12);
  const auto col                     = owner->view().column(0);
  const auto child                   = cudf::slice(col.child(0), {8, 13}, shared_stream()).front();
  REQUIRE(child.offset() == 8);
  const cudf::column_view view{col.type(), 3, col.head(), nullptr, 0, 1, {child}};
  test_source src{
    3,
    {str},
    std::make_unique<gpu_table_representation>(
      cudf::table_view{{view}}, owner, owner->alloc_size(), gpu_space(), shared_stream())};
  const auto slots  = make_slots(src, {0}, 0, 2);
  const auto result = read_rows(src, {0}, slots, 0, 2);
  check_read(src, {0}, slots, result, 0, 2);
}

TEST_CASE("read_rows_gpu refuses LIST columns before writing", "[row_range_reader_gpu]")
{
  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(cudf::test::fixed_width_column_wrapper<std::int32_t>{1, 2, 3}.release());
  cols.push_back(cudf::test::lists_column_wrapper<std::int32_t>{{1, 2}, {3}, {4, 5, 6}}.release());
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  gpu_table_representation gpu(
    std::make_unique<cudf::table>(std::move(cols)), gpu_space(), shared_stream());
  auto fixed                  = make_fixed_column(cudf::type_id::INT32, 4, 3, false, 1);
  const std::int32_t values[] = {1, 2, 3};
  std::memcpy(fixed.data.data(), values, sizeof(values));
  auto out         = make_roomy_slot(fixed, 0, 3, 0, 0, 4, false);
  auto list        = make_slot(fixed, {.data_bytes = 64, .mask_words = 2});
  list.dst.type_id = static_cast<std::int32_t>(cudf::type_id::LIST);
  const auto read  = [&](const std::vector<std::size_t>& columns,
                        std::vector<column_destination> dst) {
    return detail::read_rows_gpu(gpu, {columns, 0, 3}, dst, shared_stream(), nullptr, nullptr);
  };
  REQUIRE_THROWS_AS(read({1}, {list.dst}), row_range_unsupported_error);
  REQUIRE_THROWS_AS(read({0, 1}, {out.dst, list.dst}), row_range_unsupported_error);
  check_slot(fixed, out, 0, 0);
  REQUIRE_THROWS_AS(read({0}, {}), std::invalid_argument);
  REQUIRE(read({0}, {out.dst}).rows_written == 3);
  check_slot(fixed, out, 0, 3);
}

TEST_CASE("read_rows_gpu reads only the offsets it needs", "[row_range_reader_gpu]")
{
  constexpr std::size_t rows = 20000;
  const bool wide            = GENERATE(false, true);
  const auto src  = make_source_from(Tier::GPU, {make_string_column(rows, false, 8, wide)}, rows);
  const auto& str = src.columns.front();
  // Probe inside the first chunk, past it with a nonzero start, and through all the chunks.
  struct probe {
    std::size_t begin;
    std::size_t fit;
    bool second_slot;
  };
  const auto p = GENERATE(probe{0, 11, false},
                          probe{100, 5001, false},
                          probe{0, rows, false},
                          probe{0, 1, true},
                          probe{0, 3001, true});
  CAPTURE(wide, p.begin, p.fit, p.second_slot);
  std::size_t capacity = str.data.size();
  if (p.fit != rows) {
    REQUIRE(str.chars_bytes(p.begin + p.fit, 1) > 0);
    capacity = str.chars_bytes(p.begin, p.fit + 1) - 1;
  }
  // A repeated column with a tighter second slot bounds the first one too.
  std::vector<std::size_t> columns(p.second_slot ? 2 : 1, 0);
  auto slots                           = make_slots(src, columns, 0, rows, 0, 0, 4, false);
  slots.back().dst.data.capacity_bytes = capacity;
  const auto result = read_rows(src, columns, slots, p.begin, std::size_t{1} << 40);
  check_read(src, columns, slots, result, p.begin, p.fit);
}

TEST_CASE("read_rows_gpu refuses a source on another device than the stream",
          "[row_range_reader_gpu]")
{
  // A DISK space reports device 1 without requiring a second GPU. A null writer stream
  // leaves the writer unknown so the constructor accepts the space.
  auto other      = test::make_mock_memory_space(Tier::DISK, 1);
  const auto cols = mixed_columns(16);
  gpu_table_representation gpu(
    make_table(cols, 16), *other, ::cuda::stream_ref{cudaStream_t{nullptr}});
  REQUIRE(gpu.get_device_id() == 1);
  const std::size_t columns[] = {col_int32};
  auto out                    = make_roomy_slot(cols[col_int32], 0, 16);
  std::vector<column_destination> dst{out.dst};
  REQUIRE_THROWS_AS(
    detail::read_rows_gpu(gpu, {columns, 0, 16}, dst, shared_stream(), nullptr, nullptr),
    row_range_unsupported_error);
  check_slot(cols[col_int32], out, 0, 0);
}

TEST_CASE("read_rows_gpu refuses a stream that is capturing a graph", "[row_range_reader_gpu]")
{
  const auto src = make_source(Tier::GPU, 100);
  const std::vector<std::size_t> columns{col_int32_plain};
  auto slots  = make_slots(src, columns, 0, 100);
  auto dst    = destinations(slots);
  auto stream = shared_stream();
  stream.sync();
  const auto read = [&] {
    return detail::read_rows_gpu(*src.rep, {columns, 0, 100}, dst, stream, nullptr, nullptr);
  };
  {
    test::stream_capture capture{stream.get()};
    REQUIRE_THROWS_AS(read(), std::invalid_argument);
  }
  check_slot(src.columns[col_int32_plain], slots.front(), 0, 0);
  check_read(src, columns, slots, read(), 0, 100);
}

TEST_CASE("a GPU batch is read through the registry while another device is current",
          "[row_range_reader_gpu][.multi-device]")
{
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2) {
    CUCASCADE_SKIP_MISSING_HARDWARE("requires at least two CUDA devices");
  }

  constexpr std::size_t rows = 500;
  auto src                   = make_source(Tier::GPU, rows);
  auto batch                 = data_batch::make(1, std::move(src.rep));
  row_range_reader_registry registry;
  register_builtin_row_range_readers(registry);
  const std::vector<std::size_t> columns{col_int32, col_string};
  auto slots = make_slots(src, columns, 0, rows);
  auto dst   = destinations(slots);
  row_range_request request{columns, 0, rows};
  auto stream = shared_stream();
  row_range_result result;
  {
    rmm::cuda_set_device_raii const on_device_1{rmm::cuda_device_id{1}};
    auto read_lock   = batch->to_read_only();
    result           = read_rows_into(registry, read_lock, request, dst, stream);
    int device_after = -1;
    REQUIRE(cudaGetDevice(&device_after) == cudaSuccess);
    REQUIRE(device_after == 1);
  }
  check_read(src, columns, slots, result, 0, rows);
}
