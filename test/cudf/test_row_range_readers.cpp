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

#include "row_range_test_utils.hpp"
#include "utils/cudf_test_utils.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/table/table_view.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

using namespace cucascade;
using namespace cucascade::test::row_range;

namespace {

// Check the source and destination of each read against the host data independently of
// cuCascade's fit calculation. The bytes and bits around the written window must survive.
void read_and_check(const test_source& src,
                    const std::vector<std::size_t>& columns,
                    const std::vector<slot>& slots,
                    std::size_t begin,
                    std::size_t limit,
                    std::size_t expected)
{
  const auto result = read_rows(src, columns, slots, begin, limit);
  check_read(src, columns, slots, result, begin, expected);
}

void check_windows(Tier tier)
{
  constexpr std::size_t rows = 1024;
  const std::size_t window   = GENERATE(31u, 137u, 1024u);
  const bool wide            = GENERATE(false, true);
  CAPTURE(window, wide);
  const auto src     = make_source(tier, rows, wide);
  const auto columns = all_columns(src);
  auto slots         = make_slots(src, columns, 0, rows);
  // Append into both destination widths in the same read.
  slots[col_string_all] = make_roomy_slot(src.columns[col_string_all], 0, rows, 0, 0, 8);

  for (std::size_t begin = 0; begin < rows; begin += window) {
    CAPTURE(begin);
    const auto result = read_rows(src, columns, slots, begin, window);
    const auto count  = std::min(window, rows - begin);
    REQUIRE(result.rows_written == count);
    REQUIRE(result.source_exhausted == (begin + count == rows));
    REQUIRE(result.data_bytes_written.size() == columns.size());
    for (auto c : columns) {
      const auto& col = src.columns[c];
      REQUIRE(result.data_bytes_written[c] == col.data_bytes(begin, count));
      slots[c].dst.dst_row_offset += count;
      if (col.is_string()) { slots[c].dst.dst_byte_offset += result.data_bytes_written[c]; }
    }
  }

  // Verify the concatenation byte for byte and as a cuDF table.
  auto original = make_table(src.columns, rows);
  std::vector<cudf::column_view> views;
  for (auto c : columns) {
    const auto& col = src.columns[c];
    const auto& out = slots[c];
    check_slot(col, out, 0, rows);
    std::vector<cudf::column_view> children;
    if (col.is_string()) {
      const auto type = out.dst.offset_width == 4 ? cudf::type_id::INT32 : cudf::type_id::INT64;
      children.emplace_back(cudf::data_type{type}, rows + 1, out.offsets.data(), nullptr, 0);
    }
    const auto* mask =
      col.mask.empty() ? nullptr : static_cast<const cudf::bitmask_type*>(out.mask.data());
    views.emplace_back(original->view().column(static_cast<cudf::size_type>(c)).type(),
                       rows,
                       out.data.data(),
                       mask,
                       col.null_count,
                       0,
                       children);
  }
  test::expect_cudf_tables_equal_on_stream(
    original->view(), cudf::table_view{views}, shared_stream());
}

void check_budgets(Tier tier)
{
  const bool wide = GENERATE(false, true);
  CAPTURE(wide);
  const auto src  = make_source(tier, 1000, wide);
  const auto& str = src.columns[col_string];
  const std::vector<std::size_t> columns{col_int64, col_string, col_int16};
  constexpr std::size_t begin = 11;
  constexpr std::size_t limit = 300;
  auto slots                  = make_slots(src, columns, begin, limit, 5, 7);
  SECTION("one byte short of the next string limits every column")
  {
    REQUIRE(str.chars_bytes(begin + 20, 1) > 0);
    slots[1].dst.data.capacity_bytes = 7 + str.chars_bytes(begin, 21) - 1;
    read_and_check(src, columns, slots, begin, limit, 20);
  }
  SECTION("chars budget with a nonzero append position")
  {
    slots[1]                         = make_roomy_slot(str, begin, limit, 5, 37, 8);
    slots[1].dst.data.capacity_bytes = 400;
    std::size_t fit                  = 0;
    while (fit < limit && 37 + str.chars_bytes(begin, fit + 1) <= 400) {
      ++fit;
    }
    REQUIRE(fit > 0);
    REQUIRE(fit < limit);
    read_and_check(src, columns, slots, begin, limit, fit);
  }
  SECTION("not even one row fits")
  {
    REQUIRE(str.chars_bytes(1, 1) >= 2);
    slots[1].dst.data.capacity_bytes = 7 + str.chars_bytes(1, 1) - 1;
    read_and_check(src, columns, slots, 1, limit, 0);
  }
  SECTION("a partial offset cannot hold another row")
  {
    const auto width                    = GENERATE(std::uint8_t{4}, std::uint8_t{8});
    slots[1]                            = make_roomy_slot(str, begin, limit, 5, 7, width);
    slots[1].dst.offsets.capacity_bytes = (5 + 9 + 1) * width + (width - 1U);
    read_and_check(src, columns, slots, begin, limit, 9);
  }
  SECTION("a partial fixed-width value cannot hold another row")
  {
    slots[2].dst.data.capacity_bytes = (5 + 41) * 2 + 1;
    read_and_check(src, columns, slots, begin, limit, 41);
  }
  SECTION("the last fixed-width rows exactly exhaust the source")
  {
    slots[0].dst.data.capacity_bytes = (5 + 10) * 8 + 7;
    read_and_check(src, columns, slots, 990, limit, 10);
  }
  SECTION("one null-mask word with five bits already occupied")
  {
    const auto c                          = GENERATE(1u, 2u);
    slots[c].dst.null_mask.capacity_bytes = 4;
    read_and_check(src, columns, slots, begin, limit, 27);
  }
}

void check_masks(Tier tier)
{
  const auto src = make_source(tier, 1000);
  SECTION("unaligned writes preserve every surrounding bit")
  {
    const std::vector<std::size_t> columns{
      col_int32, col_string, col_int8, col_string_all, col_all_valid, col_int32_plain};
    const auto check = [&](std::size_t begin, std::size_t rows, std::size_t dst) {
      CAPTURE(begin, rows, dst);
      auto slots = make_slots(src, columns, begin, rows, dst);
      read_and_check(src, columns, slots, begin, rows, rows);
    };
    for (auto begin : {0u, 3u, 64u}) {
      for (auto dst : {0u, 5u, 33u}) {
        check(begin, 1, dst);
        check(begin, 70, dst);
      }
    }
    check(37, 77, 13);
    check(5, 3, 9);
    check(31, 2, 31);  // cross a word boundary on both sides
    check(64, 64, 1);
    check(33, 100, 0);
  }
  SECTION("all-valid sources need no mask slot, even with a source mask")
  {
    const std::vector<std::size_t> columns{col_int64, col_all_valid, col_string_all};
    auto slots = make_slots(src, columns, 41, 99, 0, 0, 4, false);
    read_and_check(src, columns, slots, 41, 99, 99);
  }
  SECTION("a nullable column with nulls needs a mask slot")
  {
    const auto c = GENERATE(col_int32, col_int64_nulls, col_string);
    REQUIRE(src.columns[c].null_count > 0);
    auto slots = make_slots(src, {c}, 41, 99, 0, 0, 4, false);
    REQUIRE_THROWS_AS(read_rows(src, {c}, slots, 41, 99), row_range_unsupported_error);
    check_slot(src.columns[c], slots.front(), 41, 0);
  }
}

void check_requests(Tier tier)
{
  constexpr std::size_t rows = 100;
  const auto src             = make_source(tier, rows);
  const std::vector<std::size_t> columns{col_int32, col_string};
  auto slots = make_slots(src, columns, 0, rows);
  SECTION("exhaustion, a zero row limit and a partial last window")
  {
    read_and_check(src, columns, slots, rows, 10, 0);
    read_and_check(src, columns, slots, 5, 0, 0);
    read_and_check(src, columns, slots, rows - 7, 10, 7);
  }
  SECTION("fixed-width columns alone")
  {
    const std::vector<std::size_t> fixed{col_int8, col_int16, col_int32, col_int64, col_bool8};
    read_and_check(src, fixed, make_slots(src, fixed, 0, rows), 0, rows + 50, rows);
  }
  SECTION("invalid row, column, count or type")
  {
    REQUIRE_THROWS_AS(read_rows(src, columns, slots, rows + 1, 10), std::out_of_range);
    REQUIRE_THROWS_AS(read_rows(src, {col_int32, src.columns.size()}, slots, 0, 10),
                      std::out_of_range);
    REQUIRE_THROWS_AS(read_rows(src, {col_int32}, slots, 0, 10), std::invalid_argument);
    slots[0].dst.type_id = static_cast<std::int32_t>(cudf::type_id::INT64);
    REQUIRE_THROWS_AS(read_rows(src, columns, slots, 0, 10), std::invalid_argument);
  }
  SECTION("a missing STRING chars buffer with positive capacity is rejected before any write")
  {
    slots[1].dst.data.data = nullptr;
    REQUIRE(slots[1].dst.data.capacity_bytes > 0);
    REQUIRE_THROWS_AS(read_rows(src, columns, slots, 0, 10), std::invalid_argument);
    check_slot(src.columns[col_int32], slots[0], 0, 0);
    check_slot(src.columns[col_string], slots[1], 0, 0);
  }
}

void check_empty_types(Tier tier)
{
  SECTION("a table with no rows is exhausted")
  {
    const auto src = make_source_from(
      tier,
      {make_fixed_column(cudf::type_id::INT32, 4, 0, false, 1), make_string_column(0, false, 2)},
      0);
    read_and_check(src, {0, 1}, make_slots(src, {0, 1}, 0, 0), 0, 10, 0);
  }
  SECTION("an EMPTY column is unsupported, alone or after a supported column")
  {
    const auto src = make_source_from(
      tier, {make_fixed_column(cudf::type_id::INT32, 4, 4, false, 1), host_column{}}, 4);
    std::vector<slot> slots;
    slots.push_back(make_slot(src.columns[1], {.data_bytes = 64, .mask_words = 2}));
    REQUIRE_THROWS_AS(read_rows(src, {1}, slots, 0, 4), row_range_unsupported_error);
    slots.insert(slots.begin(), make_roomy_slot(src.columns[0], 0, 4));
    REQUIRE_THROWS_AS(read_rows(src, {0, 1}, slots, 0, 4), row_range_unsupported_error);
    check_slot(src.columns[0], slots.front(), 0, 0);
    slots.pop_back();
    read_and_check(src, {0}, slots, 0, 4, 4);
  }
}

host_column childless_strings(std::size_t rows)
{
  host_column str;
  str.type       = cudf::type_id::STRING;
  str.no_offsets = true;
  str.offsets.assign(rows + 1, 0);
  str.mask.assign((rows + 31) / 32, 0U);
  str.null_count = static_cast<cudf::size_type>(rows);
  return str;
}

void check_strings(Tier tier)
{
  SECTION("rebasing at a nonzero row and byte offset converts either width")
  {
    const bool wide  = GENERATE(false, true);
    const auto width = GENERATE(std::uint8_t{4}, std::uint8_t{8});
    CAPTURE(wide, width);
    const auto src = make_source(tier, 1000, wide);
    const std::vector<std::size_t> columns{col_string, col_string_all, col_int32};
    auto slots = make_slots(src, columns, 101, 333, 17, 29, width);
    read_and_check(src, columns, slots, 101, 333, 333);
  }
  SECTION("empty strings still fit when the chars slot is full")
  {
    const auto src = make_source(tier, 100);
    const std::vector<std::size_t> columns{col_string, col_string_all};
    auto slots = make_slots(src, columns, 5, 1, 3, 13, 8);
    for (auto& s : slots) {
      s.dst.data.capacity_bytes = 13;
    }
    read_and_check(src, columns, slots, 5, 1, 1);
  }
  SECTION("all-empty strings fit a zero-byte chars slot")
  {
    host_column str;
    str.type = cudf::type_id::STRING;
    str.offsets.assign(41, 0);
    const auto src = make_source_from(tier, {str}, 40);
    std::vector<slot> slots;
    slots.push_back(make_slot(str, {.offsets_bytes = 43 * 4, .dst_row_offset = 2}));
    read_and_check(src, {0}, slots, 5, 100, 35);
  }
  SECTION("an all-null STRING without an offsets child writes flat offsets")
  {
    const auto width = GENERATE(std::uint8_t{4}, std::uint8_t{8});
    const auto src   = make_source_from(
      tier,
      {make_fixed_column(cudf::type_id::INT32, 4, 100, true, 7), childless_strings(100)},
      100);
    read_and_check(src, {0, 1}, make_slots(src, {0, 1}, 37, 50, 3, 9, width), 37, 50, 50);
    read_and_check(src, {1}, make_slots(src, {1}, 80, 20, 2, 6, width), 80, 1000, 20);
  }
}

void check_overflow(Tier tier)
{
  constexpr std::size_t rows = 64;
  constexpr auto max         = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
  const auto width           = GENERATE(std::uint8_t{4}, std::uint8_t{8});
  const auto source_width    = GENERATE(0u, 4u, 8u);
  CAPTURE(width, source_width);
  const bool no_chars = source_width == 0;
  const auto str =
    no_chars ? childless_strings(rows) : make_string_column(rows, false, 99, source_width == 8);
  const auto src =
    make_source_from(tier, {make_fixed_column(cudf::type_id::INT32, 4, rows, false, 1), str}, rows);
  const std::size_t base = no_chars ? max + 1 : max - 10;
  REQUIRE(base + str.data.size() > max);

  // Back the chars slot with real memory even on the error path. Inspect just the appended
  // bytes so testing INT32_MAX never requires a two-GiB copy to the host.
  auto slots              = make_slots(src, {0, 1}, 0, rows, 0, 0, width);
  auto& out               = slots.back();
  out.data                = rmm::device_buffer(base + str.data.size() + 1, shared_stream());
  out.dst.data            = {out.data.data(), out.data.size()};
  out.dst.dst_byte_offset = base;
  // Include one guard byte on each side, even when the read writes no chars.
  auto* tail = static_cast<std::uint8_t*>(out.data.data()) + base - 1;
  std::vector<std::uint8_t> expected(str.data.size() + 2, default_fill);
  REQUIRE(cudaMemsetAsync(tail, default_fill, expected.size(), shared_stream().get()) ==
          cudaSuccess);
  if (width == 4) {
    REQUIRE_THROWS_AS(read_rows(src, {0, 1}, slots, 0, rows), std::overflow_error);
    check_slot(src.columns[0], slots[0], 0, 0);
    REQUIRE(to_host(out.offsets) == std::vector<std::uint8_t>(out.offsets.size(), default_fill));
    REQUIRE(to_host(out.mask) == std::vector<std::uint8_t>(out.mask.size(), default_fill));
  } else {
    const auto result = read_rows(src, {0, 1}, slots, 0, rows);
    REQUIRE(result.rows_written == rows);
    REQUIRE(result.source_exhausted);
    REQUIRE(result.data_bytes_written == std::vector<std::size_t>{rows * 4, str.data.size()});
    check_slot(src.columns[0], slots[0], 0, rows);
    const auto raw = to_host(out.offsets);
    for (std::size_t i = 0; i <= rows; ++i) {
      std::int64_t offset;
      std::memcpy(&offset, raw.data() + i * width, sizeof(offset));
      REQUIRE(offset == static_cast<std::int64_t>(base) + str.offsets[i]);
    }
    std::copy(str.data.begin(), str.data.end(), expected.begin() + 1);
  }
  std::vector<std::uint8_t> written(expected.size());
  REQUIRE(cudaMemcpy(written.data(), tail, written.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
  REQUIRE(written == expected);
}

// Keep each tier independently selectable, including on machines without a disk backend.
void check_reader_contract(Tier tier)
{
  SECTION("successive windows reconstruct a mixed table") { check_windows(tier); }
  SECTION("the tightest destination limits the whole window") { check_budgets(tier); }
  SECTION("validity bits") { check_masks(tier); }
  SECTION("request bounds and validation") { check_requests(tier); }
  SECTION("empty inputs and unsupported types") { check_empty_types(tier); }
  SECTION("string offsets and empty strings") { check_strings(tier); }
  SECTION("offset overflow is detected before any write") { check_overflow(tier); }
}

}  // namespace

TEST_CASE("GPU row-range reader contract", "[row_range_reader_gpu]")
{
  check_reader_contract(Tier::GPU);
}

TEST_CASE("HOST row-range reader contract", "[row_range_reader_host]")
{
  check_reader_contract(Tier::HOST);
}

TEST_CASE("DISK row-range reader contract", "[row_range_reader_disk]")
{
  check_reader_contract(Tier::DISK);
}
