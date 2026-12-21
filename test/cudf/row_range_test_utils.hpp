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

#pragma once

#include <cucascade/cuda/stream.hpp>
#include <cucascade/data/row_range_read.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <rmm/device_buffer.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace cucascade::test::row_range {

using memory::Tier;
inline constexpr std::size_t block_size    = 256;
inline constexpr std::uint8_t default_fill = 0xA5;

::cuda::stream_ref shared_stream();
memory::memory_space& gpu_space();
memory::memory_space& host_space();
memory::memory_space& disk_space();

/// One source column kept on the host: the ground truth every read is compared against.
struct host_column {
  cudf::type_id type{cudf::type_id::EMPTY};
  std::size_t width{0};               ///< bytes per row; 0 for STRING
  std::vector<std::uint8_t> data;     ///< fixed-width values, or STRING chars
  std::vector<std::int32_t> offsets;  ///< STRING only: num_rows + 1 offsets
  bool no_offsets{false};             ///< all-null STRING without an offsets child
  bool wide_offsets{false};           ///< STRING only: spill the offsets as INT64, not INT32
  std::vector<std::uint32_t> mask;    ///< validity words; empty when the column has no mask
  cudf::size_type null_count{0};

  [[nodiscard]] bool is_string() const { return type == cudf::type_id::STRING; }

  [[nodiscard]] bool valid(std::size_t row) const
  {
    return mask.empty() || ((mask[row / 32] >> (row % 32)) & 1U) != 0;
  }

  /// Chars bytes of rows [row_begin, row_begin + k) of a STRING column.
  [[nodiscard]] std::size_t chars_bytes(std::size_t row_begin, std::size_t k) const
  {
    return static_cast<std::size_t>(offsets.at(row_begin + k) - offsets.at(row_begin));
  }

  /// Bytes a reader reports in data_bytes_written for rows [row_begin, row_begin + k).
  [[nodiscard]] std::size_t data_bytes(std::size_t row_begin, std::size_t k) const
  {
    return is_string() ? chars_bytes(row_begin, k) : k * width;
  }
};

host_column make_fixed_column(
  cudf::type_id type, std::size_t width, std::size_t num_rows, bool nullable, std::uint32_t seed);
host_column make_string_column(std::size_t num_rows,
                               bool nullable,
                               std::uint32_t seed,
                               bool wide_offsets = false,
                               bool long_strings = false);
std::unique_ptr<cudf::table> make_table(const std::vector<host_column>& columns, std::size_t rows);

// Column indices of the source table built by make_source().
inline constexpr std::size_t col_int8       = 0;  // no mask
inline constexpr std::size_t col_int16      = 1;  // nullable
inline constexpr std::size_t col_int32      = 2;  // nullable
inline constexpr std::size_t col_int64      = 3;  // no mask
inline constexpr std::size_t col_float64    = 4;  // nullable
inline constexpr std::size_t col_bool8      = 5;  // no mask
inline constexpr std::size_t col_timestamp  = 6;  // no mask
inline constexpr std::size_t col_string     = 7;  // nullable
inline constexpr std::size_t col_string_all = 8;  // no mask

inline constexpr std::size_t col_decimal     = 9;
inline constexpr std::size_t col_all_valid   = 10;  // INT32 with a mask but no nulls
inline constexpr std::size_t col_int32_plain = 11;  // INT32 without a mask
inline constexpr std::size_t col_int64_nulls = 12;  // nullable

struct test_source {
  std::size_t num_rows{};
  std::vector<host_column> columns;
  std::unique_ptr<idata_representation> rep;
};

test_source make_source_from(Tier tier, std::vector<host_column> columns, std::size_t rows);
std::vector<host_column> mixed_columns(std::size_t rows, bool wide_offsets = false);
test_source make_source(Tier tier, std::size_t rows, bool wide_offsets = false);

/// Destination buffers of one requested column, prefilled with a sentinel byte.
struct slot {
  rmm::device_buffer data;
  rmm::device_buffer mask;
  rmm::device_buffer offsets;
  column_destination dst;
};

struct slot_spec {
  std::size_t data_bytes{0};
  std::size_t mask_words{0};     ///< 0 => no null-mask slot
  std::size_t offsets_bytes{0};  ///< STRING only
  std::uint8_t offset_width{4};
  std::size_t dst_row_offset{0};
  std::size_t dst_byte_offset{0};
};

slot make_slot(const host_column& col, const slot_spec& spec);
slot make_roomy_slot(const host_column& col,
                     std::size_t row_begin,
                     std::size_t rows,
                     std::size_t dst_row_offset  = 0,
                     std::size_t dst_byte_offset = 0,
                     std::uint8_t offset_width   = 4,
                     bool with_mask              = true);

std::vector<std::size_t> all_columns(const test_source& src);
std::vector<slot> make_slots(const test_source& src,
                             const std::vector<std::size_t>& columns,
                             std::size_t begin,
                             std::size_t rows,
                             std::size_t dst_row  = 0,
                             std::size_t dst_byte = 0,
                             std::uint8_t width   = 4,
                             bool with_mask       = true);
std::vector<column_destination> destinations(const std::vector<slot>& slots);
std::vector<std::uint8_t> to_host(const rmm::device_buffer& buffer);

row_range_result read_rows(const test_source& src,
                           const std::vector<std::size_t>& columns,
                           const std::vector<slot>& slots,
                           std::size_t row_begin,
                           std::size_t max_rows);

void check_slot(const host_column& col,
                const slot& s,
                std::size_t row_begin,
                std::size_t k,
                std::size_t dst_row_offset  = 0,
                std::size_t dst_byte_offset = 0);
void check_read(const test_source& src,
                const std::vector<std::size_t>& columns,
                const std::vector<slot>& slots,
                const row_range_result& result,
                std::size_t row_begin,
                std::size_t k);

}  // namespace cucascade::test::row_range
