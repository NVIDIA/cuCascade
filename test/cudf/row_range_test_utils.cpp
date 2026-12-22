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

#include "utils/column_buffer.hpp"
#include "utils/cudf_test_utils.hpp"
#include "utils/disk_test_utils.hpp"
#include "utils/mock_test_utils.hpp"

#include <cucascade/cudf/builtin_converters.hpp>
#include <cucascade/cudf/builtin_row_range_readers.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/data/representation_converter.hpp>
#include <cucascade/error.hpp>
#include <cucascade/memory/config.hpp>
#include <cucascade/memory/disk_table.hpp>
#include <cucascade/memory/numa_region_pinned_host_allocator.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>

#include <rmm/cuda_stream.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <cstring>
#include <numeric>
#include <utility>

namespace cucascade::test::row_range {

::cuda::stream_ref shared_stream()
{
  static rmm::cuda_stream s;
  return s;
}

memory::memory_space& gpu_space()
{
  static auto space = make_mock_memory_space(Tier::GPU);
  return *space;
}

memory::memory_space& disk_space()
{
  static auto space = make_disk_space(disk_io_backend::automatic);
  return *space;
}

memory::memory_space& host_space()
{
  static auto s = [] {
    memory::host_memory_space_config config;
    config.numa_id              = 0;
    config.memory_capacity      = 64 * 1024 * 1024;
    config.block_size           = block_size;
    config.pool_size            = 4096;
    config.initial_number_pools = 0;
    config.mr_factory_fn        = [](int, std::size_t) {
      return ::cuda::mr::any_resource<::cuda::mr::device_accessible>{
        memory::numa_region_pinned_host_memory_resource{-1}};
    };
    return std::make_shared<memory::memory_space>(config);
  }();
  return *s;
}

namespace {
std::uint32_t mix(std::size_t a, std::size_t b, std::uint32_t seed)
{
  auto x = static_cast<std::uint32_t>(a * 31U + b * 17U + seed);
  x *= 2654435761U;
  x ^= x >> 15;
  x *= 2246822519U;
  x ^= x >> 13;
  return x;
}

void add_mask(host_column& col, std::size_t num_rows, std::uint32_t seed)
{
  col.mask.assign((num_rows + 31) / 32, 0U);
  col.null_count = 0;
  for (std::size_t row = 0; row < num_rows; ++row) {
    // About one row in four is null, in an irregular pattern.
    if ((mix(row, 3, seed) & 3U) != 0) {
      col.mask[row / 32] |= (1U << (row % 32));
    } else {
      ++col.null_count;
    }
  }
}

}  // namespace

host_column make_fixed_column(
  cudf::type_id type, std::size_t width, std::size_t num_rows, bool nullable, std::uint32_t seed)
{
  host_column col;
  col.type  = type;
  col.width = width;
  col.data.resize(num_rows * width);
  for (std::size_t row = 0; row < num_rows; ++row) {
    for (std::size_t b = 0; b < width; ++b) {
      auto value = static_cast<std::uint8_t>(mix(row, b, seed) >> 24);
      if (type == cudf::type_id::BOOL8) { value = static_cast<std::uint8_t>(value & 1U); }
      col.data[row * width + b] = value;
    }
  }
  if (nullable) { add_mask(col, num_rows, seed); }
  return col;
}

host_column make_string_column(
  std::size_t num_rows, bool nullable, std::uint32_t seed, bool wide_offsets, bool long_strings)
{
  host_column col;
  col.type         = cudf::type_id::STRING;
  col.wide_offsets = wide_offsets;
  col.offsets.reserve(num_rows + 1);
  col.offsets.push_back(0);
  for (std::size_t row = 0; row < num_rows; ++row) {
    // Long strings exercise several offset probes. Short ones include empty rows.
    const std::size_t length =
      long_strings ? 90 + mix(row, 1, seed) % 21 : ((row % 5 == 0) ? 0 : (row * 7 + seed) % 13);
    for (std::size_t c = 0; c < length; ++c) {
      col.data.push_back(static_cast<std::uint8_t>('a' + (col.data.size() + seed) % 26));
    }
    col.offsets.push_back(static_cast<std::int32_t>(col.data.size()));
  }
  if (nullable) { add_mask(col, num_rows, seed); }
  return col;
}

namespace {

/// Column data uploaded from the host, in the buffer type the installed cuDF owns it with.
cudf_compat::data_buffer to_column_data(const void* host, std::size_t bytes)
{
  auto buffer = test::copy_column_data(host, bytes, shared_stream());
  shared_stream().sync();
  return buffer;
}

std::unique_ptr<cudf::column> to_cudf_column(const host_column& col, std::size_t num_rows)
{
  const auto stream = shared_stream();
  const auto rows   = static_cast<cudf::size_type>(num_rows);
  auto mask = col.mask.empty() ? cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream)
                               : test::make_null_mask_from_host(rows, col.mask, stream);
  if (col.type == cudf::type_id::EMPTY || col.no_offsets) {
    return std::make_unique<cudf::column>(
      cudf::data_type{col.type}, rows, to_column_data(nullptr, 0), std::move(mask), rows);
  }
  if (col.is_string()) {
    // cudf picks INT32 offsets for a column this small; a wide column gets the same values as
    // INT64, which is what a large-strings column spills.
    std::vector<std::int64_t> wide;
    if (col.wide_offsets) { wide.assign(col.offsets.begin(), col.offsets.end()); }
    auto offsets = std::make_unique<cudf::column>(
      cudf::data_type{col.wide_offsets ? cudf::type_id::INT64 : cudf::type_id::INT32},
      rows + 1,
      col.wide_offsets
        ? to_column_data(wide.data(), wide.size() * sizeof(std::int64_t))
        : to_column_data(col.offsets.data(), col.offsets.size() * sizeof(std::int32_t)),
      cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
      0);
    return cudf::make_strings_column(
      rows,
      std::move(offsets),
      cudf_compat::into_chars_buffer(to_column_data(col.data.data(), col.data.size())),
      col.null_count,
      std::move(mask));
  }
  const auto type = col.type == cudf::type_id::DECIMAL64 ? cudf::data_type{col.type, -2}
                                                         : cudf::data_type{col.type};
  return std::make_unique<cudf::column>(
    type, rows, to_column_data(col.data.data(), col.data.size()), std::move(mask), col.null_count);
}

rmm::device_buffer device_filled(std::size_t bytes)
{
  const auto stream = shared_stream();
  rmm::device_buffer buffer(bytes, stream);
  if (bytes != 0) {
    CUCASCADE_CUDA_TRY(cudaMemsetAsync(buffer.data(), default_fill, bytes, stream.get()));
  }
  return buffer;
}

}  // namespace

std::unique_ptr<cudf::table> make_table(const std::vector<host_column>& columns, std::size_t rows)
{
  std::vector<std::unique_ptr<cudf::column>> result;
  for (const auto& col : columns) {
    result.push_back(to_cudf_column(col, rows));
  }
  shared_stream().sync();
  return std::make_unique<cudf::table>(std::move(result));
}

test_source make_source_from(Tier tier, std::vector<host_column> columns, std::size_t rows)
{
  const auto stream = shared_stream();
  auto gpu =
    std::make_unique<gpu_table_representation>(make_table(columns, rows), gpu_space(), stream);
  test_source src{rows, std::move(columns), nullptr};
  if (tier == Tier::GPU) {
    src.rep = std::move(gpu);
    return src;
  }

  representation_converter_registry converters;
  register_builtin_converters(converters);
  if (tier == Tier::HOST) {
    src.rep = converters.convert<host_data_representation>(*gpu, &host_space(), stream);
    stream.sync();
  } else {
    auto disk = converters.convert<disk_data_representation>(*gpu, &disk_space(), stream);
    stream.sync();
    // Verify that the wide tests really exercise the INT64 path after spilling.
    const auto& spilled = disk->get_disk_table().columns;
    REQUIRE(spilled.size() == src.columns.size());
    for (std::size_t i = 0; i < spilled.size(); ++i) {
      const auto& col = src.columns[i];
      REQUIRE(spilled[i].type_id == static_cast<std::int32_t>(col.type));
      if (!col.is_string() || rows == 0) { continue; }
      REQUIRE(spilled[i].children.empty() == col.no_offsets);
      if (col.no_offsets) { continue; }
      const auto type = col.wide_offsets ? cudf::type_id::INT64 : cudf::type_id::INT32;
      REQUIRE(spilled[i].children.front().type_id == static_cast<std::int32_t>(type));
    }
    src.rep = std::move(disk);
  }
  return src;
}

std::vector<host_column> mixed_columns(std::size_t num_rows, bool wide_offsets)
{
  std::vector<host_column> columns;
  columns.push_back(make_fixed_column(cudf::type_id::INT8, 1, num_rows, false, 11));
  columns.push_back(make_fixed_column(cudf::type_id::INT16, 2, num_rows, true, 22));
  columns.push_back(make_fixed_column(cudf::type_id::INT32, 4, num_rows, true, 33));
  columns.push_back(make_fixed_column(cudf::type_id::INT64, 8, num_rows, false, 44));
  columns.push_back(make_fixed_column(cudf::type_id::FLOAT64, 8, num_rows, true, 55));
  columns.push_back(make_fixed_column(cudf::type_id::BOOL8, 1, num_rows, false, 66));
  columns.push_back(
    make_fixed_column(cudf::type_id::TIMESTAMP_MILLISECONDS, 8, num_rows, false, 77));
  columns.push_back(make_string_column(num_rows, true, 88, wide_offsets));
  columns.push_back(make_string_column(num_rows, false, 99, wide_offsets));

  columns.push_back(make_fixed_column(cudf::type_id::DECIMAL64, 8, num_rows, false, 101));
  auto valid = make_fixed_column(cudf::type_id::INT32, 4, num_rows, false, 102);
  valid.mask.assign((num_rows + 31) / 32, ~0U);
  columns.push_back(std::move(valid));
  columns.push_back(make_fixed_column(cudf::type_id::INT32, 4, num_rows, false, 103));
  columns.push_back(make_fixed_column(cudf::type_id::INT64, 8, num_rows, true, 104));
  return columns;
}

test_source make_source(Tier tier, std::size_t rows, bool wide_offsets)
{
  return make_source_from(tier, mixed_columns(rows, wide_offsets), rows);
}

slot make_slot(const host_column& col, const slot_spec& spec)
{
  slot s;
  s.data    = device_filled(spec.data_bytes);
  s.mask    = device_filled(spec.mask_words * sizeof(std::uint32_t));
  s.offsets = device_filled(col.is_string() ? spec.offsets_bytes : 0);

  s.dst.type_id         = static_cast<std::int32_t>(col.type);
  s.dst.data            = device_buffer_slot{s.data.data(), s.data.size()};
  s.dst.null_mask       = device_buffer_slot{s.mask.data(), s.mask.size()};
  s.dst.offsets         = device_buffer_slot{s.offsets.data(), s.offsets.size()};
  s.dst.offset_width    = spec.offset_width;
  s.dst.dst_row_offset  = spec.dst_row_offset;
  s.dst.dst_byte_offset = spec.dst_byte_offset;
  return s;
}

/// A slot large enough for `rows` rows starting at `row_begin`, appended at the given position.
slot make_roomy_slot(const host_column& col,
                     std::size_t row_begin,
                     std::size_t rows,
                     std::size_t dst_row_offset,
                     std::size_t dst_byte_offset,
                     std::uint8_t offset_width,
                     bool with_mask)
{
  slot_spec spec;
  spec.offset_width    = offset_width;
  spec.dst_row_offset  = dst_row_offset;
  spec.dst_byte_offset = dst_byte_offset;
  // A few spare bytes/words after the range, so writes past it are caught.
  spec.mask_words = with_mask ? (dst_row_offset + rows + 31) / 32 + 2 : 0;
  if (col.is_string()) {
    spec.data_bytes    = dst_byte_offset + col.chars_bytes(row_begin, rows) + 16;
    spec.offsets_bytes = (dst_row_offset + rows + 1 + 3) * offset_width;
  } else {
    spec.data_bytes = (dst_row_offset + rows + 3) * col.width;
  }
  return make_slot(col, spec);
}

std::vector<std::size_t> all_columns(const test_source& src)
{
  std::vector<std::size_t> columns(src.columns.size());
  std::iota(columns.begin(), columns.end(), std::size_t{0});
  return columns;
}

std::vector<slot> make_slots(const test_source& src,
                             const std::vector<std::size_t>& columns,
                             std::size_t begin,
                             std::size_t rows,
                             std::size_t dst_row,
                             std::size_t dst_byte,
                             std::uint8_t width,
                             bool with_mask)
{
  std::vector<slot> slots;
  for (auto c : columns) {
    slots.push_back(
      make_roomy_slot(src.columns.at(c), begin, rows, dst_row, dst_byte, width, with_mask));
  }
  return slots;
}

std::vector<column_destination> destinations(const std::vector<slot>& slots)
{
  std::vector<column_destination> dst;
  dst.reserve(slots.size());
  for (const auto& s : slots) {
    dst.push_back(s.dst);
  }
  return dst;
}

row_range_result read_rows(const test_source& src,
                           const std::vector<std::size_t>& columns,
                           const std::vector<slot>& slots,
                           std::size_t row_begin,
                           std::size_t max_rows)
{
  row_range_reader_registry registry;
  register_builtin_row_range_readers(registry);
  auto dst    = destinations(slots);
  auto result = registry.read(*src.rep, {columns, row_begin, max_rows}, dst, shared_stream());
  shared_stream().sync();
  return result;
}

std::vector<std::uint8_t> to_host(const rmm::device_buffer& buffer)
{
  std::vector<std::uint8_t> host(buffer.size());
  if (!host.empty()) {
    REQUIRE(cudaMemcpy(host.data(), buffer.data(), buffer.size(), cudaMemcpyDeviceToHost) ==
            cudaSuccess);
  }
  return host;
}

/**
 * @brief Check a slot holds exactly rows [row_begin, row_begin + k) of @p col at the append
 * position, and the sentinel everywhere else.
 */
void check_slot(const host_column& col,
                const slot& s,
                std::size_t row_begin,
                std::size_t k,
                std::size_t dst_row_offset,
                std::size_t dst_byte_offset)
{
  shared_stream().sync();
  INFO("column type id " << static_cast<int>(col.type) << ", row_begin " << row_begin << ", k " << k
                         << ", dst_row_offset " << dst_row_offset << ", dst_byte_offset "
                         << dst_byte_offset);

  // Report the first difference without printing the whole buffer on a failure.
  const auto check_bytes = [](const char* name, const auto& actual, const auto& expected) {
    INFO(name);
    REQUIRE(actual.size() == expected.size());
    const auto [a, e] = std::mismatch(actual.begin(), actual.end(), expected.begin());
    if (a != actual.end()) {
      INFO("first differing element " << (a - actual.begin()));
      CHECK(*a == *e);
    }
  };

  // ---- data (fixed-width values or chars) ----
  {
    std::vector<std::uint8_t> expected(s.data.size(), default_fill);
    const std::size_t src_begin =
      col.is_string() ? static_cast<std::size_t>(col.offsets[row_begin]) : row_begin * col.width;
    const std::size_t dst_begin = col.is_string() ? dst_byte_offset : dst_row_offset * col.width;
    const std::size_t bytes     = col.data_bytes(row_begin, k);
    REQUIRE(dst_begin + bytes <= expected.size());
    std::copy_n(col.data.begin() + static_cast<std::ptrdiff_t>(src_begin),
                bytes,
                expected.begin() + static_cast<std::ptrdiff_t>(dst_begin));
    check_bytes("data", to_host(s.data), expected);
  }

  // ---- rebased offsets ----
  if (col.is_string()) {
    std::vector<std::uint8_t> expected(s.offsets.size(), default_fill);
    const std::size_t width = s.dst.offset_width;
    if (k > 0) {
      REQUIRE((dst_row_offset + k + 1) * width <= expected.size());
      for (std::size_t i = 0; i <= k; ++i) {
        const auto value = static_cast<std::int64_t>(dst_byte_offset) +
                           (col.offsets[row_begin + i] - col.offsets[row_begin]);
        auto* out = expected.data() + (dst_row_offset + i) * width;
        if (width == 4) {
          const auto narrow = static_cast<std::int32_t>(value);
          std::memcpy(out, &narrow, sizeof(narrow));
        } else {
          std::memcpy(out, &value, sizeof(value));
        }
      }
    }
    check_bytes("offsets", to_host(s.offsets), expected);
  }

  // ---- null bits ----
  if (s.mask.size() > 0) {
    std::vector<std::uint32_t> expected(s.mask.size() / sizeof(std::uint32_t));
    std::memset(expected.data(), default_fill, expected.size() * sizeof(std::uint32_t));
    REQUIRE(dst_row_offset + k <= expected.size() * 32);
    for (std::size_t i = 0; i < k; ++i) {
      const std::size_t bit    = dst_row_offset + i;
      const std::uint32_t flag = 1U << (bit % 32);
      if (col.valid(row_begin + i)) {
        expected[bit / 32] |= flag;
      } else {
        expected[bit / 32] &= ~flag;
      }
    }
    const auto raw = to_host(s.mask);
    std::vector<std::uint32_t> actual(expected.size());
    std::memcpy(actual.data(), raw.data(), actual.size() * sizeof(std::uint32_t));
    check_bytes("null mask", actual, expected);
  }
}

/// Check result bookkeeping and slot contents of a read that delivered @p k rows.
void check_read(const test_source& src,
                const std::vector<std::size_t>& columns,
                const std::vector<slot>& slots,
                const row_range_result& result,
                std::size_t row_begin,
                std::size_t k)
{
  REQUIRE(slots.size() == columns.size());
  REQUIRE(result.rows_written == k);
  REQUIRE(result.source_exhausted == (row_begin + k == src.num_rows));
  REQUIRE(result.data_bytes_written.size() == columns.size());
  for (std::size_t i = 0; i < columns.size(); ++i) {
    CAPTURE(i, columns[i]);
    const auto& col = src.columns[columns[i]];
    CHECK(result.data_bytes_written[i] == col.data_bytes(row_begin, k));
    check_slot(
      col, slots[i], row_begin, k, slots[i].dst.dst_row_offset, slots[i].dst.dst_byte_offset);
  }
}

}  // namespace cucascade::test::row_range
