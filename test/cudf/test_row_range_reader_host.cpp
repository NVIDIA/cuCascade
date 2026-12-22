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

#include <cucascade/cudf/builtin_row_range_readers.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/cudf/host_table.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>

#include <catch2/catch_all.hpp>

#include <chrono>
#include <cstring>
#include <stdexcept>
#include <utility>

using namespace cucascade;
using namespace cucascade::test::row_range;

namespace {

test_source host_source()
{
  constexpr std::size_t rows        = 1000;
  auto cols                         = mixed_columns(rows);
  cols[col_string_all].wide_offsets = true;
  cols[col_int8]                    = make_fixed_column(cudf::type_id::INT8, 1, rows, true, 11);
  cols[col_float64]                 = make_fixed_column(cudf::type_id::FLOAT64, 8, rows, false, 55);
  return make_source_from(Tier::HOST, std::move(cols), rows);
}

const auto& host_table_of(const test_source& src)
{
  return *dynamic_cast<const host_data_representation&>(*src.rep).get_host_table();
}

}  // namespace

TEST_CASE("host row-range reader: source layout", "[row_range_reader_host]")
{
  const auto src    = host_source();
  const auto& table = host_table_of(src);
  REQUIRE(table.allocation->block_size() == block_size);
  REQUIRE(table.columns.size() == src.columns.size());
  REQUIRE(table.columns[col_int8].has_null_mask);
  REQUIRE(table.columns[col_int8].null_count > 0);
  REQUIRE(table.columns[col_string].null_count > 0);
  REQUIRE(table.columns[col_string].children.at(0).type_id ==
          static_cast<std::int32_t>(cudf::type_id::INT32));
  REQUIRE(table.columns[col_string_all].children.at(0).type_id ==
          static_cast<std::int32_t>(cudf::type_id::INT64));
}

TEST_CASE("host row-range reader: ranges cross pinned-block boundaries", "[row_range_reader_host]")
{
  const auto src = host_source();
  const auto c   = GENERATE(col_int8, col_int64_nulls, col_decimal, col_string, col_string_all);
  CAPTURE(c);
  const auto& col             = src.columns[c];
  constexpr std::size_t begin = 17;
  constexpr std::size_t rows  = 300;
  REQUIRE(col.data_bytes(begin, rows) > block_size);
  if (col.is_string()) { REQUIRE(col.chars_bytes(begin, rows) > 2 * block_size); }
  auto slots        = make_slots(src, {c}, begin, rows);
  const auto result = read_rows(src, {c}, slots, begin, rows);
  check_read(src, {c}, slots, result, begin, rows);
}

TEST_CASE("host row-range reader: temporaries from a scratch reservation",
          "[row_range_reader_host]")
{
  const auto src   = host_source();
  auto reservation = gpu_space().make_reservation(std::size_t{1} << 20);
  const std::vector<std::size_t> columns{col_int8, col_string, col_string_all};
  std::vector<slot> slots;
  slots.push_back(make_roomy_slot(src.columns[col_int8], 600, 333, 7));
  slots.push_back(make_roomy_slot(src.columns[col_string], 600, 333, 7, 3, 8));
  slots.push_back(make_roomy_slot(src.columns[col_string_all], 600, 333, 7, 3, 4));
  auto dst          = destinations(slots);
  const auto result = detail::read_rows_host(
    *src.rep, {columns, 600, 333}, dst, shared_stream(), reservation.get(), nullptr);
  check_read(src, columns, slots, result, 600, 333);
}

TEST_CASE("host row-range reader refuses a GPU representation", "[row_range_reader_host]")
{
  const auto gpu = make_source(Tier::GPU, 10);
  const std::vector<std::size_t> columns{col_int32};
  auto slots = make_slots(gpu, columns, 0, 10);
  auto dst   = destinations(slots);
  REQUIRE_THROWS_AS(
    detail::read_rows_host(*gpu.rep, {columns, 0, 10}, dst, shared_stream(), nullptr, nullptr),
    std::invalid_argument);
}

TEST_CASE("host row-range reader: source freed and its blocks reused before the copies run",
          "[row_range_reader_host]")
{
  auto src    = host_source();
  auto stream = shared_stream();
  const std::weak_ptr blocks{host_table_of(src).allocation};
  const auto source_bytes = blocks.lock()->size_bytes();
  auto host               = std::move(src.rep);

  // Copy-only columns (fixed-width, no mask slot) and columns whose read launches kernels: null
  // bits read from a source mask, null bits set for a source without one, and STRING offsets
  // rebased from 4- and 8-byte source offsets.
  struct column_case {
    std::size_t column;
    bool with_mask;
    std::uint8_t offset_width;
  };
  const column_case cases[] = {{col_int32_plain, false, 4},
                               {col_float64, false, 4},
                               {col_decimal, false, 4},
                               {col_int64_nulls, true, 4},
                               {col_string, true, 4},
                               {col_string_all, true, 8}};
  std::vector<std::size_t> columns;
  for (const auto& c : cases) {
    columns.push_back(c.column);
  }
  const std::size_t row_begin = 100;
  const std::size_t rows      = 800;
  auto make_dsts              = [&] {
    std::vector<slot> dsts;
    for (const auto& c : cases) {
      dsts.push_back(
        make_roomy_slot(src.columns[c.column], row_begin, rows, 0, 0, c.offset_width, c.with_mask));
    }
    return dsts;
  };
  auto read_into = [&](std::vector<slot>& dsts) {
    auto dests = destinations(dsts);
    row_range_request request;
    request.columns   = columns;
    request.row_begin = row_begin;
    request.max_rows  = rows;
    return detail::read_rows_host(*host, request, dests, stream, nullptr, nullptr);
  };

  // Warm-up: the first launch of a kernel loads its CUDA module, which synchronizes the context
  // and would wait forever on a parked stream. Launch every kernel the gated read uses once.
  {
    auto warm_up = make_dsts();
    REQUIRE(read_into(warm_up).rows_written == rows);
    stream.sync();
  }

  auto dsts = make_dsts();
  stream.sync();

  {
    // Nothing enqueued on the stream from here on runs until the gate opens.
    test::stream_gate gate{stream.get()};
    gate.arm();

    // The gate releases itself on timeout if the read blocks on this stream.
    REQUIRE(gate.wait_entered(std::chrono::seconds{10}));
    REQUIRE(read_into(dsts).rows_written == rows);

    // The reader is done and the caller drops the source. The reader was called directly, so no
    // batch holds a reader event for the read: the pending copies must keep the blocks.
    host.reset();
    REQUIRE_FALSE(blocks.expired());

    // Take what the pool hands out next and overwrite it. Had the source's blocks been returned,
    // these would be the same blocks and the pending copies would read this garbage.
    auto* host_mr = host_space().get_memory_resource_as<memory::fixed_size_host_memory_resource>();
    REQUIRE(host_mr != nullptr);
    auto garbage = host_mr->allocate_multiple_blocks(source_bytes);
    for (std::size_t b = 0; b < garbage->size(); ++b) {
      std::memset(garbage->at(b).data(), 0x5A, garbage->block_size());
    }

    gate.release();
    REQUIRE_FALSE(gate.timed_out());
    stream.sync();
  }

  // The blocks were released once the stream had run the copies.
  REQUIRE(blocks.expired());
  for (std::size_t i = 0; i < dsts.size(); ++i) {
    check_slot(src.columns[cases[i].column], dsts[i], row_begin, rows, 0, 0);
  }
}

TEST_CASE("host row-range reader: a later writer waits for a read made through read_rows_into",
          "[row_range_reader_host]")
{
  auto src                   = host_source();
  const auto& col            = src.columns[col_int32_plain];
  auto stream                = shared_stream();
  constexpr std::size_t rows = 800;
  auto batch                 = data_batch::make(1, std::move(src.rep));

  row_range_reader_registry readers;
  register_builtin_row_range_readers(readers);

  // A fixed-width column without a mask slot: the read is H2D copies only, so it launches no
  // kernel whose first use would wait for the parked stream.
  auto d = make_roomy_slot(col, 0, rows, 0, 0, 4, false);
  std::vector<column_destination> dests{d.dst};
  const std::size_t columns[] = {col_int32_plain};
  row_range_request request;
  request.columns  = columns;
  request.max_rows = rows;
  stream.sync();

  {
    // Nothing enqueued on the stream from here on runs until the gate opens.
    test::stream_gate gate{stream.get()};
    gate.arm();

    REQUIRE(gate.wait_entered(std::chrono::seconds{10}));
    {
      auto read_lock = batch->to_read_only();
      REQUIRE(read_rows_into(readers, read_lock, request, dests, stream).rows_written == rows);
    }

    // The read lock is released and the copies are still parked: a writer must not get in.
    REQUIRE_FALSE(batch->try_to_mutable().has_value());

    gate.release();
    REQUIRE_FALSE(gate.timed_out());
    // to_mutable() waits for the copies, so what this writer does cannot reach them.
    auto writer = batch->to_mutable();
    auto* host  = dynamic_cast<host_data_representation*>(writer.get_data());
    REQUIRE(host != nullptr);
    const auto& blocks = host->get_host_table()->allocation;
    for (std::size_t b = 0; b < blocks->size(); ++b) {
      std::memset(blocks->at(b).data(), 0x5A, blocks->block_size());
    }
  }

  // The destination holds what the batch held when it was read.
  check_slot(col, d, 0, rows, 0, 0);
}

TEST_CASE("host row-range reader: a stream that is capturing a graph is refused",
          "[row_range_reader_host]")
{
  auto src                   = host_source();
  const auto& col            = src.columns[col_int32_plain];
  auto stream                = shared_stream();
  constexpr std::size_t rows = 800;
  const std::weak_ptr blocks{host_table_of(src).allocation};
  auto host = std::move(src.rep);

  // A fixed-width column without a mask slot: the read is copies out of the pinned blocks plus
  // the host callback that releases them. Captured, that callback would run once per launch of
  // the graph.
  auto d = make_roomy_slot(col, 0, rows, 0, 0, 4, false);
  std::vector<column_destination> dests{d.dst};
  const std::size_t columns[] = {col_int32_plain};
  row_range_request request;
  request.columns  = columns;
  request.max_rows = rows;
  stream.sync();

  SECTION("by the reader")
  {
    {
      cucascade::test::stream_capture capture{stream.get()};
      REQUIRE_THROWS_AS(detail::read_rows_host(*host, request, dests, stream, nullptr, nullptr),
                        std::invalid_argument);
    }
    check_slot(col, d, 0, 0, 0, 0);

    // The same read is served once the stream runs what is enqueued on it.
    const auto result = detail::read_rows_host(*host, request, dests, stream, nullptr, nullptr);
    REQUIRE(result.rows_written == rows);
    check_slot(col, d, 0, rows, 0, 0);

    // The refused read left no reference to the blocks behind: they go back with the source.
    host.reset();
    REQUIRE(blocks.expired());
  }

  SECTION("through read_rows_into")
  {
    row_range_reader_registry readers;
    register_builtin_row_range_readers(readers);
    auto batch = data_batch::make(1, std::move(host));
    {
      cucascade::test::stream_capture capture{stream.get()};
      auto read_lock = batch->to_read_only();
      REQUIRE_THROWS_AS(read_rows_into(readers, read_lock, request, dests, stream),
                        std::invalid_argument);
    }
    check_slot(col, d, 0, 0, 0, 0);
    // No reader event is pending on the batch: a writer gets in without waiting.
    REQUIRE(batch->try_to_mutable().has_value());

    {
      auto read_lock = batch->to_read_only();
      REQUIRE(read_rows_into(readers, read_lock, request, dests, stream).rows_written == rows);
    }
    check_slot(col, d, 0, rows, 0, 0);

    batch.reset();
    REQUIRE(blocks.expired());
  }
}
