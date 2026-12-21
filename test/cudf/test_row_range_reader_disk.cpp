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
#include "utils/column_buffer.hpp"
#include "utils/cuda_test_utils.hpp"
#include "utils/cudf_test_utils.hpp"

#include <cucascade/cudf/builtin_converters.hpp>
#include <cucascade/cudf/disk_io_context.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/data/representation_converter.hpp>
#include <cucascade/data/row_range_read.hpp>
#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/types.hpp>
#include <cucascade/memory/column_metadata.hpp>
#include <cucascade/memory/config.hpp>
#include <cucascade/memory/disk_table.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>
#include <stdlib.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

using namespace cucascade;

namespace {

constexpr std::uint8_t default_fill = 0xCD;

//===----------------------------------------------------------------------===//
// Shared spaces, stream and backends
//===----------------------------------------------------------------------===//

/// Temp directory the disk memory space writes to; removed at process exit.
struct temp_dir {
  std::filesystem::path path;

  temp_dir()
  {
    auto tmpl = (std::filesystem::temp_directory_path() / "cucascade_rr_disk_XXXXXX").string();
    if (::mkdtemp(tmpl.data()) == nullptr) {
      throw std::runtime_error("mkdtemp failed for " + tmpl);
    }
    path = tmpl;
  }
  temp_dir(const temp_dir&)            = delete;
  temp_dir& operator=(const temp_dir&) = delete;
  ~temp_dir()
  {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

const temp_dir& shared_temp_dir()
{
  static temp_dir dir;
  return dir;
}

/// A GPU memory space on device 0.
auto& shared_gpu_space()
{
  static auto s = [] {
    memory::gpu_memory_space_config config;
    config.device_id       = 0;
    config.memory_capacity = 1024 * 1024 * 1024;
    config.mr_factory_fn   = [](int, std::size_t) {
      return ::cuda::mr::any_resource<::cuda::mr::device_accessible>{
        rmm::mr::cuda_memory_resource{}};
    };
    return std::make_shared<memory::memory_space>(config);
  }();
  return s;
}

/// DISK space on the temp directory, with the default (memory-space) I/O backend.
auto& shared_disk_space()
{
  static auto s = std::make_shared<memory::memory_space>(
    memory::disk_memory_space_config{0, std::size_t{1} << 30, shared_temp_dir().path.string()});
  return s;
}

::cuda::stream_ref shared_stream()
{
  static rmm::cuda_stream s;
  return s;
}

/// io context that delegates to a real one and records every read the reader asks for.
class recording_io_backend final : public io::ioctx {
 public:
  explicit recording_io_backend(std::shared_ptr<io::ioctx> inner) : _inner(std::move(inner)) {}

  [[nodiscard]] io::io_context_type type() const noexcept override { return _inner->type(); }
  void shutdown() noexcept override {}
  [[nodiscard]] bool supports(std::string_view path) const noexcept override
  {
    return _inner->supports(path);
  }
  [[nodiscard]] bool supports_device_read() const noexcept override
  {
    return _inner->supports_device_read();
  }
  [[nodiscard]] bool supports_host_to_device_read() const noexcept override
  {
    return _inner->supports_host_to_device_read();
  }
  [[nodiscard]] bool supports_vector_host_read() const noexcept override
  {
    return _inner->supports_vector_host_read();
  }
  [[nodiscard]] bool supports_device_range_read() const noexcept override
  {
    return _inner->supports_device_range_read();
  }
  [[nodiscard]] std::vector<io::byte_range> align_and_coalesce(
    std::span<io::byte_range const> ranges,
    std::optional<std::size_t> alignment) const noexcept override
  {
    return _inner->align_and_coalesce(ranges, alignment);
  }

  std::size_t host_read_io(io::io_object const& object,
                           std::size_t offset,
                           std::size_t size,
                           std::uint8_t* dst) override
  {
    {
      std::lock_guard<std::mutex> lock(_mutex);
      ++_host_reads;
      _host_read_bytes += size;
    }
    return _inner->host_read_io(object, offset, size, dst);
  }

  exec::semi_future<std::size_t> device_readv_async_io(
    io::io_object const& object,
    std::span<io::slice const> slices,
    ::cuda::stream_ref stream,
    io::io_priority priority = io::io_priority::automatic) noexcept override
  {
    {
      std::lock_guard<std::mutex> lock(_mutex);
      ++_device_requests;
      for (auto const& slice : slices) {
        _device_read_offsets.push_back(slice.offset());
      }
    }
    return _inner->device_readv_async_io(object, slices, stream, priority);
  }

  exec::semi_future<std::size_t> mixed_readv_async_io(
    io::io_object const& object, std::vector<io::prepared_io_slice>&& slices) noexcept override
  {
    return _inner->mixed_readv_async_io(object, std::move(slices));
  }

  [[nodiscard]] std::vector<std::size_t> device_read_offsets() const
  {
    std::lock_guard<std::mutex> lock(_mutex);
    return _device_read_offsets;
  }

  /// Vectored device requests issued (one per read_rows_disk call that delivers rows).
  [[nodiscard]] std::size_t device_requests() const
  {
    std::lock_guard<std::mutex> lock(_mutex);
    return _device_requests;
  }

  [[nodiscard]] std::size_t host_reads() const
  {
    std::lock_guard<std::mutex> lock(_mutex);
    return _host_reads;
  }

  [[nodiscard]] std::size_t host_read_bytes() const
  {
    std::lock_guard<std::mutex> lock(_mutex);
    return _host_read_bytes;
  }

 protected:
  std::shared_ptr<io::io_object> create_io_object(std::string path) override
  {
    return _inner->open_io_object(std::move(path));
  }

 private:
  std::shared_ptr<io::ioctx> _inner;
  mutable std::mutex _mutex;
  std::vector<std::size_t> _device_read_offsets;
  std::size_t _device_requests{0};
  std::size_t _host_reads{0};
  std::size_t _host_read_bytes{0};
};

std::shared_ptr<recording_io_backend> make_recording_backend()
{
  // One real context for the whole process (reactors and pinned staging are not cheap to build).
  static auto inner = make_disk_io_context();
  return std::make_shared<recording_io_backend>(inner);
}

//===----------------------------------------------------------------------===//
// Host <-> device helpers
//===----------------------------------------------------------------------===//

rmm::device_buffer to_device(const void* host, std::size_t bytes)
{
  rmm::device_buffer buffer(bytes, shared_stream());
  if (bytes > 0) {
    REQUIRE(cudaMemcpy(buffer.data(), host, bytes, cudaMemcpyHostToDevice) == cudaSuccess);
  }
  return buffer;
}

/// Column data uploaded from the host, in the buffer type the installed cuDF owns it with.
cudf_compat::data_buffer to_column_data(const void* host, std::size_t bytes)
{
  auto buffer = test::copy_column_data(host, bytes, shared_stream());
  shared_stream().sync();
  return buffer;
}

rmm::device_buffer device_filled(std::size_t bytes, std::uint8_t fill)
{
  const std::vector<std::uint8_t> host(bytes, fill);
  return to_device(host.data(), bytes);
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

//===----------------------------------------------------------------------===//
// Host model of the source table
//===----------------------------------------------------------------------===//

/// One source column kept on the host: the ground truth every read is compared against.
struct host_column {
  cudf::type_id type{cudf::type_id::EMPTY};
  std::size_t width{0};               ///< bytes per row; 0 for STRING
  std::vector<std::uint8_t> data;     ///< fixed-width values, or STRING chars
  std::vector<std::int32_t> offsets;  ///< STRING only: num_rows + 1 offsets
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
    return static_cast<std::size_t>(offsets[row_begin + k] - offsets[row_begin]);
  }

  /// Bytes a reader reports in data_bytes_written for rows [row_begin, row_begin + k).
  [[nodiscard]] std::size_t data_bytes(std::size_t row_begin, std::size_t k) const
  {
    return is_string() ? chars_bytes(row_begin, k) : k * width;
  }
};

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

host_column make_string_column(std::size_t num_rows,
                               bool nullable,
                               std::uint32_t seed,
                               bool wide_offsets = false)
{
  host_column col;
  col.type         = cudf::type_id::STRING;
  col.wide_offsets = wide_offsets;
  col.offsets.reserve(num_rows + 1);
  col.offsets.push_back(0);
  for (std::size_t row = 0; row < num_rows; ++row) {
    // Lengths 0..12, with every fifth row empty.
    const std::size_t length = (row % 5 == 0) ? 0 : (row * 7 + seed) % 13;
    for (std::size_t c = 0; c < length; ++c) {
      col.data.push_back(static_cast<std::uint8_t>('a' + (col.data.size() + seed) % 26));
    }
    col.offsets.push_back(static_cast<std::int32_t>(col.data.size()));
  }
  if (nullable) { add_mask(col, num_rows, seed); }
  return col;
}

/// A non-nullable STRING column of 90..110-byte strings.
host_column make_long_string_column(std::size_t num_rows,
                                    std::uint32_t seed,
                                    bool wide_offsets = false)
{
  host_column col;
  col.type         = cudf::type_id::STRING;
  col.wide_offsets = wide_offsets;
  col.offsets.reserve(num_rows + 1);
  col.offsets.push_back(0);
  for (std::size_t row = 0; row < num_rows; ++row) {
    const std::size_t length = 90 + mix(row, 1, seed) % 21;
    for (std::size_t c = 0; c < length; ++c) {
      col.data.push_back(static_cast<std::uint8_t>('a' + (col.data.size() + seed) % 26));
    }
    col.offsets.push_back(static_cast<std::int32_t>(col.data.size()));
  }
  return col;
}

std::unique_ptr<cudf::column> to_cudf_column(const host_column& col, std::size_t num_rows)
{
  const auto stream = shared_stream();
  const auto rows   = static_cast<cudf::size_type>(num_rows);
  auto mask = col.mask.empty() ? cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream)
                               : test::make_null_mask_from_host(rows, col.mask, stream);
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
  return std::make_unique<cudf::column>(cudf::data_type{col.type},
                                        rows,
                                        to_column_data(col.data.data(), col.data.size()),
                                        std::move(mask),
                                        col.null_count);
}

// Column indices of the source table built by make_source().
constexpr std::size_t col_int8                       = 0;  // no mask
constexpr std::size_t col_int16                      = 1;  // nullable
constexpr std::size_t col_int32                      = 2;  // nullable
constexpr std::size_t col_int64                      = 3;  // no mask
[[maybe_unused]] constexpr std::size_t col_float64   = 4;  // nullable
constexpr std::size_t col_bool8                      = 5;  // no mask
[[maybe_unused]] constexpr std::size_t col_timestamp = 6;  // no mask
constexpr std::size_t col_string                     = 7;  // nullable
constexpr std::size_t col_string_all                 = 8;  // no mask

/// A source table spilled to disk, plus its host ground truth.
struct disk_source {
  std::size_t num_rows{0};
  std::vector<host_column> columns;
  std::unique_ptr<disk_data_representation> rep;
};

/// Spill @p columns (each of @p num_rows rows) to disk as one table.
disk_source make_source_from(std::vector<host_column> columns, std::size_t num_rows)
{
  disk_source src;
  src.num_rows = num_rows;
  src.columns  = std::move(columns);

  std::vector<std::unique_ptr<cudf::column>> cudf_columns;
  cudf_columns.reserve(src.columns.size());
  for (const auto& col : src.columns) {
    cudf_columns.push_back(to_cudf_column(col, num_rows));
  }
  shared_stream().sync();

  representation_converter_registry registry;
  register_builtin_converters(registry);
  auto gpu_rep = std::make_unique<gpu_table_representation>(
    std::make_unique<cudf::table>(std::move(cudf_columns)), *shared_gpu_space(), shared_stream());
  src.rep = registry.convert<disk_data_representation>(
    *gpu_rep, shared_disk_space().get(), shared_stream());
  shared_stream().sync();

  // The spill keeps the offsets type, so a wide column reaches the reader with INT64 offsets.
  const auto& spilled = src.rep->get_disk_table().columns;
  REQUIRE(spilled.size() == src.columns.size());
  for (std::size_t i = 0; i < src.columns.size(); ++i) {
    if (!src.columns[i].is_string() || spilled[i].children.empty()) { continue; }
    const auto expected = src.columns[i].wide_offsets ? cudf::type_id::INT64 : cudf::type_id::INT32;
    REQUIRE(spilled[i].children.front().type_id == static_cast<std::int32_t>(expected));
  }
  return src;
}

/// @p src again, over a copy of its file, with the column layout the file records edited by
/// @p change. The bytes of the file are the same; the host ground truth is the one of @p src.
disk_source with_changed_layout(
  const disk_source& src, const std::function<void(std::vector<memory::column_metadata>&)>& change)
{
  const auto& table = src.rep->get_disk_table();
  // The copy is deleted by the representation that owns it, like any batch file.
  auto path = memory::generate_disk_file_path(shared_temp_dir().path.string());
  std::filesystem::copy_file(
    table.file_path, path, std::filesystem::copy_options::overwrite_existing);
  auto layout = table.columns;
  change(layout);

  disk_source changed;
  changed.num_rows = src.num_rows;
  changed.columns  = src.columns;
  changed.rep      = std::make_unique<disk_data_representation>(
    std::make_unique<memory::disk_table_allocation>(
      std::move(path), std::move(layout), table.data_size),
    *shared_disk_space());
  return changed;
}

/// The multi-type source table; @p wide_offsets spills both STRING columns with INT64 offsets.
disk_source make_source(std::size_t num_rows, bool wide_offsets = false)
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
  return make_source_from(std::move(columns), num_rows);
}

//===----------------------------------------------------------------------===//
// Destination slots and their verification
//===----------------------------------------------------------------------===//

/// Destination buffers of one requested column, prefilled with a sentinel byte.
struct slot {
  rmm::device_buffer data;
  rmm::device_buffer mask;
  rmm::device_buffer offsets;
  column_destination dst;
  std::uint8_t fill{default_fill};
};

struct slot_spec {
  std::size_t data_bytes{0};
  std::size_t mask_words{0};     ///< 0 => no null-mask slot
  std::size_t offsets_bytes{0};  ///< STRING only
  std::uint8_t offset_width{4};
  std::size_t dst_row_offset{0};
  std::size_t dst_byte_offset{0};
  std::uint8_t fill{default_fill};
};

slot make_slot(const host_column& col, const slot_spec& spec)
{
  slot s;
  s.fill    = spec.fill;
  s.data    = device_filled(spec.data_bytes, spec.fill);
  s.mask    = device_filled(spec.mask_words * sizeof(std::uint32_t), spec.fill);
  s.offsets = device_filled(col.is_string() ? spec.offsets_bytes : 0, spec.fill);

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
                     std::size_t dst_row_offset  = 0,
                     std::size_t dst_byte_offset = 0,
                     std::uint8_t offset_width   = 4,
                     bool with_mask              = true,
                     std::uint8_t fill           = default_fill)
{
  slot_spec spec;
  spec.offset_width    = offset_width;
  spec.dst_row_offset  = dst_row_offset;
  spec.dst_byte_offset = dst_byte_offset;
  spec.fill            = fill;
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
  INFO("column type id " << static_cast<int>(col.type) << ", row_begin " << row_begin << ", k " << k
                         << ", dst_row_offset " << dst_row_offset << ", dst_byte_offset "
                         << dst_byte_offset);

  // ---- data (fixed-width values or chars) ----
  {
    std::vector<std::uint8_t> expected(s.data.size(), s.fill);
    const std::size_t src_begin =
      col.is_string() ? static_cast<std::size_t>(col.offsets[row_begin]) : row_begin * col.width;
    const std::size_t dst_begin = col.is_string() ? dst_byte_offset : dst_row_offset * col.width;
    const std::size_t bytes     = col.data_bytes(row_begin, k);
    REQUIRE(dst_begin + bytes <= expected.size());
    std::copy_n(col.data.begin() + static_cast<std::ptrdiff_t>(src_begin),
                bytes,
                expected.begin() + static_cast<std::ptrdiff_t>(dst_begin));
    const bool data_matches = to_host(s.data) == expected;
    CHECK(data_matches);
  }

  // ---- rebased offsets ----
  if (col.is_string()) {
    std::vector<std::uint8_t> expected(s.offsets.size(), s.fill);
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
    const bool offsets_match = to_host(s.offsets) == expected;
    CHECK(offsets_match);
  }

  // ---- null bits ----
  if (s.mask.size() > 0) {
    std::vector<std::uint32_t> expected(s.mask.size() / sizeof(std::uint32_t));
    std::memset(expected.data(), s.fill, expected.size() * sizeof(std::uint32_t));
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
    const bool mask_matches = actual == expected;
    CHECK(mask_matches);
  }
}

/// Run one read of @p columns into @p slots (slot i receives column columns[i]).
row_range_result read_rows(const disk_source& src,
                           const std::vector<std::size_t>& columns,
                           std::vector<slot>& slots,
                           std::size_t row_begin,
                           std::size_t max_rows,
                           std::shared_ptr<io::ioctx> io_backend = nullptr)
{
  std::vector<column_destination> dst;
  dst.reserve(slots.size());
  for (const auto& s : slots) {
    dst.push_back(s.dst);
  }
  row_range_request request;
  request.columns   = std::span<const std::size_t>(columns);
  request.row_begin = row_begin;
  request.max_rows  = max_rows;
  auto result       = detail::read_rows_disk(*src.rep,
                                       request,
                                       std::span<column_destination>(dst),
                                       shared_stream(),
                                       nullptr,
                                       nullptr,
                                       std::move(io_backend));
  shared_stream().sync();
  return result;
}

/// Check result bookkeeping and slot contents of a read that delivered @p k rows.
void check_read(const disk_source& src,
                const std::vector<std::size_t>& columns,
                const std::vector<slot>& slots,
                const row_range_result& result,
                std::size_t row_begin,
                std::size_t k)
{
  REQUIRE(result.rows_written == k);
  REQUIRE(result.source_exhausted == (row_begin + k == src.num_rows));
  REQUIRE(result.data_bytes_written.size() == columns.size());
  for (std::size_t i = 0; i < columns.size(); ++i) {
    const auto& col = src.columns[columns[i]];
    CHECK(result.data_bytes_written[i] == col.data_bytes(row_begin, k));
    check_slot(
      col, slots[i], row_begin, k, slots[i].dst.dst_row_offset, slots[i].dst.dst_byte_offset);
  }
}

std::vector<std::size_t> all_columns(const disk_source& src)
{
  std::vector<std::size_t> columns(src.columns.size());
  for (std::size_t i = 0; i < columns.size(); ++i) {
    columns[i] = i;
  }
  return columns;
}

}  // namespace

//===----------------------------------------------------------------------===//
// 1. Windowed read of a multi-type table
//===----------------------------------------------------------------------===//

TEST_CASE("disk row-range reader reads a multi-type table in windows", "[row_range_reader_disk]")
{
  constexpr std::size_t num_rows = 5000;
  constexpr std::size_t window   = 777;
  // INT32 source offsets, and the INT64 ones of a spilled large-strings column.
  const bool wide_source = GENERATE(false, true);
  CAPTURE(wide_source);
  const auto src     = make_source(num_rows, wide_source);
  const auto columns = all_columns(src);

  std::vector<slot> slots;
  for (const auto& col : src.columns) {
    slots.push_back(make_roomy_slot(col, 0, num_rows));
  }

  std::size_t row_begin = 0;
  std::size_t windows   = 0;
  while (true) {
    for (std::size_t i = 0; i < slots.size(); ++i) {
      slots[i].dst.dst_row_offset = row_begin;
      if (src.columns[i].is_string()) {
        slots[i].dst.dst_byte_offset = src.columns[i].chars_bytes(0, row_begin);
      }
    }
    const auto result      = read_rows(src, columns, slots, row_begin, window);
    const std::size_t want = std::min(window, num_rows - row_begin);
    REQUIRE(result.rows_written == want);
    REQUIRE(result.source_exhausted == (row_begin + want == num_rows));
    REQUIRE(result.data_bytes_written.size() == columns.size());
    for (std::size_t i = 0; i < columns.size(); ++i) {
      CHECK(result.data_bytes_written[i] == src.columns[i].data_bytes(row_begin, want));
    }
    row_begin += want;
    ++windows;
    if (result.source_exhausted) { break; }
    REQUIRE(windows < 100);
  }
  REQUIRE(row_begin == num_rows);
  REQUIRE(windows == (num_rows + window - 1) / window);

  // The concatenation of all windows equals the source.
  for (std::size_t i = 0; i < slots.size(); ++i) {
    check_slot(src.columns[i], slots[i], 0, num_rows, 0, 0);
  }
}

//===----------------------------------------------------------------------===//
// 2. Unaligned row ranges
//===----------------------------------------------------------------------===//

TEST_CASE("disk row-range reader handles unaligned row ranges", "[row_range_reader_disk]")
{
  constexpr std::size_t num_rows = 5000;
  const auto src                 = make_source(num_rows);
  const auto backend             = make_recording_backend();
  // Requested out of table order, to check dst[i] <-> columns[i].
  const std::vector<std::size_t> columns{
    col_string, col_int32, col_int8, col_int64, col_string_all, col_int16};

  struct range {
    std::size_t row_begin;
    std::size_t max_rows;
  };
  // Odd starts and lengths; the large ones cross several 4 KiB file blocks, the small ones stay
  // inside one, and 1023/1025 straddle the first block boundary of the 4-byte column.
  const auto r = GENERATE(range{1237, 1531},
                          range{3, 5},
                          range{1023, 3},
                          range{1025, 2049},
                          range{4095, 1},
                          range{4999, 1});
  CAPTURE(r.row_begin, r.max_rows);
  std::vector<slot> slots;
  for (const auto c : columns) {
    slots.push_back(make_roomy_slot(src.columns[c], r.row_begin, r.max_rows));
  }
  const auto result = read_rows(src, columns, slots, r.row_begin, r.max_rows, backend);
  check_read(src, columns, slots, result, r.row_begin, r.max_rows);

  // Device reads are issued at 4 KiB-aligned file offsets (direct I/O / GDS requirement).
  const auto offsets = backend->device_read_offsets();
  REQUIRE_FALSE(offsets.empty());
  const bool all_aligned =
    std::all_of(offsets.begin(), offsets.end(), [](std::size_t off) { return off % 4096 == 0; });
  CHECK(all_aligned);
  // All device ranges of the call go out as one vectored request.
  CHECK(backend->device_requests() == 1);
  // STRING offsets are fitted from a host-side read.
  CHECK(backend->host_reads() > 0);
}

//===----------------------------------------------------------------------===//
// 3. Budget truncation
//===----------------------------------------------------------------------===//

TEST_CASE("disk row-range reader truncates to the STRING byte budget", "[row_range_reader_disk]")
{
  constexpr std::size_t num_rows = 2000;
  const bool wide_source         = GENERATE(false, true);
  CAPTURE(wide_source);
  const auto src  = make_source(num_rows, wide_source);
  const auto& str = src.columns[col_string];
  const std::vector<std::size_t> columns{col_string};

  SECTION("chars capacity fits only some rows")
  {
    constexpr std::size_t row_begin = 11;
    constexpr std::size_t max_rows  = 200;
    // One byte short of 21 rows; row_begin + 20 is not empty, so exactly 20 rows fit.
    REQUIRE(str.chars_bytes(row_begin + 20, 1) > 0);
    const std::size_t capacity = str.chars_bytes(row_begin, 21) - 1;

    slot_spec spec;
    spec.data_bytes    = capacity;
    spec.mask_words    = 16;
    spec.offsets_bytes = (max_rows + 1) * 4;
    std::vector<slot> slots;
    slots.push_back(make_slot(str, spec));

    const auto result = read_rows(src, columns, slots, row_begin, max_rows);
    REQUIRE(result.rows_written == 20);
    REQUIRE_FALSE(result.source_exhausted);
    check_read(src, columns, slots, result, row_begin, 20);
  }

  SECTION("chars capacity with an append offset")
  {
    constexpr std::size_t row_begin       = 301;
    constexpr std::size_t max_rows        = 500;
    constexpr std::size_t dst_byte_offset = 37;
    constexpr std::size_t capacity        = 400;

    // Brute-force rule 1 for the chars slot.
    std::size_t expected = 0;
    while (expected < max_rows &&
           dst_byte_offset + str.chars_bytes(row_begin, expected + 1) <= capacity) {
      ++expected;
    }
    REQUIRE(expected > 0);
    REQUIRE(expected < max_rows);

    slot_spec spec;
    spec.data_bytes      = capacity;
    spec.mask_words      = 32;
    spec.offsets_bytes   = (max_rows + 1) * 8;
    spec.offset_width    = 8;
    spec.dst_byte_offset = dst_byte_offset;
    std::vector<slot> slots;
    slots.push_back(make_slot(str, spec));

    const auto result = read_rows(src, columns, slots, row_begin, max_rows);
    REQUIRE_FALSE(result.source_exhausted);
    check_read(src, columns, slots, result, row_begin, expected);
  }

  SECTION("a single row larger than the chars capacity delivers nothing")
  {
    constexpr std::size_t row_begin = 1;
    const std::size_t first_row     = str.chars_bytes(row_begin, 1);
    REQUIRE(first_row >= 2);

    slot_spec spec;
    spec.data_bytes    = first_row - 1;
    spec.mask_words    = 4;
    spec.offsets_bytes = 64;
    std::vector<slot> slots;
    slots.push_back(make_slot(str, spec));

    const auto result = read_rows(src, columns, slots, row_begin, 50);
    REQUIRE(result.rows_written == 0);
    REQUIRE_FALSE(result.source_exhausted);
    // Nothing is written: data, offsets and mask keep the sentinel.
    check_read(src, columns, slots, result, row_begin, 0);
  }

  SECTION("offsets capacity limits the rows")
  {
    constexpr std::size_t row_begin      = 77;
    constexpr std::size_t max_rows       = 100;
    constexpr std::size_t dst_row_offset = 5;
    const auto width                     = GENERATE(std::uint8_t{4}, std::uint8_t{8});

    slot_spec spec;
    spec.data_bytes     = str.chars_bytes(row_begin, max_rows) + 8;
    spec.mask_words     = 8;
    spec.offset_width   = width;
    spec.dst_row_offset = dst_row_offset;
    // Room for 9 rows (10 offsets) after the append position, plus a partial offset.
    spec.offsets_bytes = (dst_row_offset + 9 + 1) * width + (width - 1U);
    std::vector<slot> slots;
    slots.push_back(make_slot(str, spec));

    const auto result = read_rows(src, columns, slots, row_begin, max_rows);
    REQUIRE(result.rows_written == 9);
    REQUIRE_FALSE(result.source_exhausted);
    check_read(src, columns, slots, result, row_begin, 9);
  }

  SECTION("the tightest column decides for a mixed request")
  {
    constexpr std::size_t row_begin = 123;
    constexpr std::size_t max_rows  = 300;
    const std::vector<std::size_t> mixed{col_int64, col_string, col_int16};

    std::vector<slot> slots;
    slots.push_back(make_roomy_slot(src.columns[col_int64], row_begin, max_rows));
    slots.push_back(make_roomy_slot(src.columns[col_string], row_begin, max_rows));
    // INT16 data slot: 41 rows and one spare byte.
    slot_spec spec;
    spec.data_bytes = 41 * 2 + 1;
    spec.mask_words = 16;
    slots.push_back(make_slot(src.columns[col_int16], spec));

    const auto result = read_rows(src, mixed, slots, row_begin, max_rows);
    REQUIRE(result.rows_written == 41);
    REQUIRE_FALSE(result.source_exhausted);
    check_read(src, mixed, slots, result, row_begin, 41);
  }
}

//===----------------------------------------------------------------------===//
// 4. Rebased offsets
//===----------------------------------------------------------------------===//

TEST_CASE("disk row-range reader rebases STRING offsets at the append position",
          "[row_range_reader_disk]")
{
  constexpr std::size_t num_rows        = 3000;
  constexpr std::size_t row_begin       = 101;
  constexpr std::size_t max_rows        = 333;
  constexpr std::size_t dst_row_offset  = 17;
  constexpr std::size_t dst_byte_offset = 29;
  // Every pair of source and destination offset widths: the rebase converts between them.
  const bool wide_source = GENERATE(false, true);
  const auto width       = GENERATE(std::uint8_t{4}, std::uint8_t{8});
  CAPTURE(wide_source, static_cast<int>(width));
  const auto src = make_source(num_rows, wide_source);

  const std::vector<std::size_t> columns{col_string, col_string_all, col_int32};
  std::vector<slot> slots;
  slots.push_back(make_roomy_slot(
    src.columns[col_string], row_begin, max_rows, dst_row_offset, dst_byte_offset, width));
  slots.push_back(make_roomy_slot(
    src.columns[col_string_all], row_begin, max_rows, dst_row_offset, dst_byte_offset, width));
  slots.push_back(make_roomy_slot(src.columns[col_int32], row_begin, max_rows, dst_row_offset));

  const auto result = read_rows(src, columns, slots, row_begin, max_rows);
  // check_slot verifies the k + 1 rebased offsets, the chars at dst_byte_offset, and that every
  // byte before the append positions (and after the range) still holds the sentinel.
  check_read(src, columns, slots, result, row_begin, max_rows);
}

//===----------------------------------------------------------------------===//
// 5. Null bits at unaligned offsets
//===----------------------------------------------------------------------===//

TEST_CASE("disk row-range reader writes null bits at unaligned positions",
          "[row_range_reader_disk]")
{
  constexpr std::size_t num_rows = 1000;
  const auto src                 = make_source(num_rows);

  SECTION("destination bits outside the range are preserved")
  {
    struct layout {
      std::size_t row_begin;
      std::size_t rows;
      std::size_t dst_row_offset;
    };
    const auto l = GENERATE(layout{37, 77, 13},   // spans several words on both sides
                            layout{5, 3, 9},      // inside one source and one destination word
                            layout{31, 2, 31},    // crosses a word boundary on both sides
                            layout{64, 64, 1},    // aligned source, unaligned destination
                            layout{33, 100, 0});  // unaligned source, aligned destination
    CAPTURE(l.row_begin, l.rows, l.dst_row_offset);
    // 0xA5 = 1010'0101: both 0s and 1s must survive around the written range.
    constexpr std::uint8_t fill = 0xA5;

    // Nullable fixed-width, nullable STRING, and two all-valid sources (1s are written).
    const std::vector<std::size_t> columns{col_int32, col_string, col_int8, col_string_all};
    std::vector<slot> slots;
    for (const auto c : columns) {
      slots.push_back(
        make_roomy_slot(src.columns[c], l.row_begin, l.rows, l.dst_row_offset, 0, 4, true, fill));
    }
    REQUIRE(src.columns[col_int32].null_count > 0);
    REQUIRE(src.columns[col_string].null_count > 0);

    const auto result = read_rows(src, columns, slots, l.row_begin, l.rows);
    check_read(src, columns, slots, result, l.row_begin, l.rows);
  }

  SECTION("an all-valid source needs no null-mask slot")
  {
    const std::vector<std::size_t> columns{col_int64, col_string_all};
    std::vector<slot> slots;
    for (const auto c : columns) {
      slots.push_back(make_roomy_slot(src.columns[c], 41, 99, 0, 0, 4, false));
    }
    const auto result = read_rows(src, columns, slots, 41, 99);
    check_read(src, columns, slots, result, 41, 99);
  }

  SECTION("a nullable source without a null-mask slot is refused")
  {
    const auto c = GENERATE(col_int32, col_string);
    const std::vector<std::size_t> columns{c};
    std::vector<slot> slots;
    slots.push_back(make_roomy_slot(src.columns[c], 41, 99, 0, 0, 4, false));
    REQUIRE_THROWS_AS(read_rows(src, columns, slots, 41, 99), row_range_unsupported_error);
  }
}

//===----------------------------------------------------------------------===//
// 6. Exhausted source and request validation
//===----------------------------------------------------------------------===//

TEST_CASE("disk row-range reader reports an exhausted source", "[row_range_reader_disk]")
{
  constexpr std::size_t num_rows = 600;
  const auto src                 = make_source(num_rows);
  const std::vector<std::size_t> columns{col_int32, col_string, col_bool8};

  auto make_slots = [&](std::size_t row_begin, std::size_t rows) {
    std::vector<slot> slots;
    for (const auto c : columns) {
      slots.push_back(make_roomy_slot(src.columns[c], row_begin, rows));
    }
    return slots;
  };

  SECTION("the last rows exhaust the source")
  {
    auto slots        = make_slots(num_rows - 3, 3);
    const auto result = read_rows(src, columns, slots, num_rows - 3, 100);
    REQUIRE(result.source_exhausted);
    check_read(src, columns, slots, result, num_rows - 3, 3);
  }

  SECTION("row_begin == num_rows reads nothing")
  {
    auto slots        = make_slots(num_rows, 0);
    const auto result = read_rows(src, columns, slots, num_rows, 100);
    REQUIRE(result.rows_written == 0);
    REQUIRE(result.source_exhausted);
    check_read(src, columns, slots, result, num_rows, 0);
  }

  SECTION("row_begin > num_rows throws")
  {
    auto slots = make_slots(num_rows, 0);
    REQUIRE_THROWS_AS(read_rows(src, columns, slots, num_rows + 1, 100), std::out_of_range);
  }

  SECTION("a column index past the table throws")
  {
    const std::vector<std::size_t> bad{src.columns.size()};
    std::vector<slot> slots;
    slots.push_back(make_roomy_slot(src.columns[col_int32], 0, 10));
    REQUIRE_THROWS_AS(read_rows(src, bad, slots, 0, 10), std::out_of_range);
  }

  SECTION("a destination of another type throws")
  {
    const std::vector<std::size_t> one{col_int64};
    std::vector<slot> slots;
    slots.push_back(make_roomy_slot(src.columns[col_int64], 0, 10));
    slots[0].dst.type_id = static_cast<std::int32_t>(cudf::type_id::FLOAT64);
    REQUIRE_THROWS_AS(read_rows(src, one, slots, 0, 10), std::invalid_argument);
  }
}

//===----------------------------------------------------------------------===//
// 7. Explicit I/O backend vs the memory space's backend
//===----------------------------------------------------------------------===//

TEST_CASE("disk row-range reader gives the same result with an explicit io backend",
          "[row_range_reader_disk]")
{
  constexpr std::size_t num_rows  = 3000;
  constexpr std::size_t row_begin = 411;
  constexpr std::size_t max_rows  = 1777;
  const auto src                  = make_source(num_rows);
  const auto columns              = all_columns(src);
  const auto backend              = make_recording_backend();

  auto make_slots = [&]() {
    std::vector<slot> slots;
    for (const auto& col : src.columns) {
      slots.push_back(make_roomy_slot(col, row_begin, max_rows, 7, 11));
    }
    return slots;
  };

  // nullptr => the backend of the source's memory space; the explicit one is not involved.
  auto default_slots        = make_slots();
  const auto default_result = read_rows(src, columns, default_slots, row_begin, max_rows);
  check_read(src, columns, default_slots, default_result, row_begin, max_rows);
  REQUIRE(backend->device_read_offsets().empty());
  REQUIRE(backend->host_reads() == 0);

  auto explicit_slots = make_slots();
  const auto explicit_result =
    read_rows(src, columns, explicit_slots, row_begin, max_rows, backend);
  check_read(src, columns, explicit_slots, explicit_result, row_begin, max_rows);
  REQUIRE_FALSE(backend->device_read_offsets().empty());
  REQUIRE(backend->host_reads() > 0);

  REQUIRE(explicit_result.rows_written == default_result.rows_written);
  REQUIRE(explicit_result.source_exhausted == default_result.source_exhausted);
  REQUIRE(explicit_result.data_bytes_written == default_result.data_bytes_written);
  for (std::size_t i = 0; i < columns.size(); ++i) {
    CAPTURE(i);
    const bool same_data = to_host(explicit_slots[i].data) == to_host(default_slots[i].data);
    const bool same_mask = to_host(explicit_slots[i].mask) == to_host(default_slots[i].mask);
    const bool same_offsets =
      to_host(explicit_slots[i].offsets) == to_host(default_slots[i].offsets);
    CHECK(same_data);
    CHECK(same_mask);
    CHECK(same_offsets);
  }
}

//===----------------------------------------------------------------------===//
// 8. Edge cases: null-mask budget, empty windows, wrong source
//===----------------------------------------------------------------------===//

TEST_CASE("disk row-range reader edge cases", "[row_range_reader_disk]")
{
  constexpr std::size_t num_rows = 700;
  const auto src                 = make_source(num_rows);

  SECTION("null-mask capacity limits the rows")
  {
    // One mask word with the append position at bit 5: 27 rows fit (rule 1, null-mask term).
    constexpr std::size_t row_begin      = 19;
    constexpr std::size_t dst_row_offset = 5;
    const auto c                         = GENERATE(col_int32, col_string);
    CAPTURE(c);
    const std::vector<std::size_t> columns{c};
    auto s          = make_roomy_slot(src.columns[c], row_begin, 200, dst_row_offset);
    s.mask          = device_filled(sizeof(std::uint32_t), default_fill);
    s.dst.null_mask = device_buffer_slot{s.mask.data(), s.mask.size()};
    std::vector<slot> slots;
    slots.push_back(std::move(s));

    const auto result = read_rows(src, columns, slots, row_begin, 200);
    REQUIRE(result.rows_written == 32 - dst_row_offset);
    REQUIRE_FALSE(result.source_exhausted);
    check_read(src, columns, slots, result, row_begin, 32 - dst_row_offset);
  }

  SECTION("a window of empty strings writes offsets but no chars")
  {
    // Row 5 is empty in every STRING column (every fifth row is).
    constexpr std::size_t row_begin       = 5;
    constexpr std::size_t dst_row_offset  = 3;
    constexpr std::size_t dst_byte_offset = 13;
    const std::vector<std::size_t> columns{col_string, col_string_all};
    REQUIRE(src.columns[col_string].chars_bytes(row_begin, 1) == 0);
    REQUIRE(src.columns[col_string_all].chars_bytes(row_begin, 1) == 0);
    std::vector<slot> slots;
    for (const auto c : columns) {
      slots.push_back(
        make_roomy_slot(src.columns[c], row_begin, 1, dst_row_offset, dst_byte_offset, 8));
    }
    const auto result = read_rows(src, columns, slots, row_begin, 1);
    REQUIRE(result.rows_written == 1);
    CHECK(result.data_bytes_written == std::vector<std::size_t>{0, 0});
    check_read(src, columns, slots, result, row_begin, 1);
  }

  SECTION("max_rows == 0 delivers nothing and does not exhaust the source")
  {
    const std::vector<std::size_t> columns{col_int16, col_string, col_int64};
    std::vector<slot> slots;
    for (const auto c : columns) {
      slots.push_back(make_roomy_slot(src.columns[c], 50, 10));
    }
    const auto result = read_rows(src, columns, slots, 50, 0);
    REQUIRE(result.rows_written == 0);
    REQUIRE_FALSE(result.source_exhausted);
    check_read(src, columns, slots, result, 50, 0);
  }

  SECTION("a fixed-width-only read of the whole table")
  {
    const std::vector<std::size_t> columns{col_int8, col_int16, col_int32, col_int64, col_bool8};
    std::vector<slot> slots;
    for (const auto c : columns) {
      slots.push_back(make_roomy_slot(src.columns[c], 0, num_rows));
    }
    const auto result = read_rows(src, columns, slots, 0, num_rows + 50);
    REQUIRE(result.source_exhausted);
    check_read(src, columns, slots, result, 0, num_rows);
  }

  SECTION("a source that is not a disk representation is refused")
  {
    const auto col = make_fixed_column(cudf::type_id::INT32, 4, 10, false, 5);
    std::vector<std::unique_ptr<cudf::column>> cudf_columns;
    cudf_columns.push_back(to_cudf_column(col, 10));
    gpu_table_representation gpu_rep(
      std::make_unique<cudf::table>(std::move(cudf_columns)), *shared_gpu_space(), shared_stream());

    std::vector<slot> slots;
    slots.push_back(make_roomy_slot(col, 0, 10));
    std::vector<column_destination> dst{slots[0].dst};
    const std::vector<std::size_t> columns{0};
    row_range_request request;
    request.columns   = std::span<const std::size_t>(columns);
    request.row_begin = 0;
    request.max_rows  = 10;
    REQUIRE_THROWS_AS(detail::read_rows_disk(gpu_rep,
                                             request,
                                             std::span<column_destination>(dst),
                                             shared_stream(),
                                             nullptr,
                                             nullptr,
                                             nullptr),
                      std::invalid_argument);
  }
}

//===----------------------------------------------------------------------===//
// 9. STRING offsets read from disk are proportional to the rows delivered
//===----------------------------------------------------------------------===//

TEST_CASE("disk row-range reader reads an all-null STRING column without an offsets child",
          "[row_range_reader_disk]")
{
  constexpr std::size_t num_rows = 100;

  // Host truth of the STRING column: no chars, every offset 0, every row null.
  host_column strings;
  strings.type = cudf::type_id::STRING;
  strings.offsets.assign(num_rows + 1, 0);
  strings.mask.assign((num_rows + 31) / 32, 0U);
  strings.null_count = static_cast<cudf::size_type>(num_rows);

  disk_source src;
  src.num_rows = num_rows;
  src.columns.push_back(make_fixed_column(cudf::type_id::INT32, 4, num_rows, true, 7));
  src.columns.push_back(strings);

  std::vector<std::unique_ptr<cudf::column>> cudf_columns;
  cudf_columns.push_back(to_cudf_column(src.columns[0], num_rows));
  // A STRING column of nulls only may come with a null mask and no children at all.
  cudf_columns.push_back(std::make_unique<cudf::column>(
    cudf::data_type{cudf::type_id::STRING},
    static_cast<cudf::size_type>(num_rows),
    cudf_compat::make_data_buffer(0, shared_stream(), rmm::mr::get_current_device_resource_ref()),
    cudf::create_null_mask(
      static_cast<cudf::size_type>(num_rows), cudf::mask_state::ALL_NULL, shared_stream()),
    static_cast<cudf::size_type>(num_rows)));
  shared_stream().sync();
  REQUIRE(cudf_columns.back()->num_children() == 0);

  representation_converter_registry registry;
  register_builtin_converters(registry);
  auto gpu_rep = std::make_unique<gpu_table_representation>(
    std::make_unique<cudf::table>(std::move(cudf_columns)), *shared_gpu_space(), shared_stream());
  src.rep = registry.convert<disk_data_representation>(
    *gpu_rep, shared_disk_space().get(), shared_stream());
  shared_stream().sync();
  REQUIRE(src.rep->get_disk_table().columns.at(1).children.empty());

  const std::uint8_t offset_width = GENERATE(std::uint8_t{4}, std::uint8_t{8});
  CAPTURE(static_cast<int>(offset_width));

  SECTION("a window next to a fixed-width column, at an unaligned append position")
  {
    constexpr std::size_t row_begin = 37;
    constexpr std::size_t rows      = 50;
    const std::vector<std::size_t> columns{0, 1};
    std::vector<slot> slots;
    slots.push_back(make_roomy_slot(src.columns[0], row_begin, rows, 3));
    slots.push_back(make_roomy_slot(src.columns[1], row_begin, rows, 3, 9, offset_width));
    const auto result = read_rows(src, columns, slots, row_begin, rows);
    check_read(src, columns, slots, result, row_begin, rows);
  }

  SECTION("the column alone, to the end of the source")
  {
    constexpr std::size_t row_begin = 80;
    const std::vector<std::size_t> columns{1};
    std::vector<slot> slots;
    slots.push_back(make_roomy_slot(src.columns[1], row_begin, 20, 0, 0, offset_width));
    const auto result = read_rows(src, columns, slots, row_begin, 1000);
    check_read(src, columns, slots, result, row_begin, 20);
  }
}

TEST_CASE("disk row-range reader refuses an EMPTY column", "[row_range_reader_disk]")
{
  constexpr std::size_t num_rows = 4;

  disk_source src;
  src.num_rows = num_rows;
  src.columns.push_back(make_fixed_column(cudf::type_id::INT32, 4, num_rows, false, 11));
  // Host truth of the EMPTY column: its type and nothing else.
  src.columns.emplace_back();
  REQUIRE(src.columns[1].type == cudf::type_id::EMPTY);

  std::vector<std::unique_ptr<cudf::column>> cudf_columns;
  cudf_columns.push_back(to_cudf_column(src.columns[0], num_rows));
  // An EMPTY column has neither a data buffer nor a null mask; all its rows are null.
  cudf_columns.push_back(std::make_unique<cudf::column>(
    cudf::data_type{cudf::type_id::EMPTY},
    static_cast<cudf::size_type>(num_rows),
    cudf_compat::make_data_buffer(0, shared_stream(), rmm::mr::get_current_device_resource_ref()),
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, shared_stream()),
    static_cast<cudf::size_type>(num_rows)));
  shared_stream().sync();

  // The column spills like any other; only the row-range read refuses it.
  representation_converter_registry registry;
  register_builtin_converters(registry);
  auto gpu_rep = std::make_unique<gpu_table_representation>(
    std::make_unique<cudf::table>(std::move(cudf_columns)), *shared_gpu_space(), shared_stream());
  src.rep = registry.convert<disk_data_representation>(
    *gpu_rep, shared_disk_space().get(), shared_stream());
  shared_stream().sync();
  REQUIRE(src.rep->get_disk_table().columns.at(1).type_id ==
          static_cast<std::int32_t>(cudf::type_id::EMPTY));

  slot_spec empty_spec;
  empty_spec.data_bytes = 64;
  empty_spec.mask_words = 2;

  SECTION("alone")
  {
    const std::vector<std::size_t> columns{1};
    std::vector<slot> slots;
    slots.push_back(make_slot(src.columns[1], empty_spec));
    REQUIRE_THROWS_AS(read_rows(src, columns, slots, 0, num_rows), row_range_unsupported_error);
  }

  SECTION("next to a supported column, which is not written")
  {
    const std::vector<std::size_t> columns{0, 1};
    std::vector<slot> slots;
    slots.push_back(make_roomy_slot(src.columns[0], 0, num_rows));
    slots.push_back(make_slot(src.columns[1], empty_spec));
    REQUIRE_THROWS_AS(read_rows(src, columns, slots, 0, num_rows), row_range_unsupported_error);
    shared_stream().sync();
    check_slot(src.columns[0], slots[0], 0, 0, 0, 0);
  }

  SECTION("the supported column of the same file still reads")
  {
    const std::vector<std::size_t> columns{0};
    std::vector<slot> slots;
    slots.push_back(make_roomy_slot(src.columns[0], 0, num_rows));
    const auto result = read_rows(src, columns, slots, 0, num_rows);
    check_read(src, columns, slots, result, 0, num_rows);
  }
}

TEST_CASE("disk row-range reader refuses a stream that is capturing a graph",
          "[row_range_reader_disk]")
{
  constexpr std::size_t num_rows = 300;
  const auto src                 = make_source(num_rows);
  const auto backend             = make_recording_backend();
  const std::vector<std::size_t> columns{col_int32, col_string};
  std::vector<slot> slots;
  for (const auto c : columns) {
    slots.push_back(make_roomy_slot(src.columns[c], 0, num_rows));
  }
  shared_stream().sync();

  {
    cucascade::test::stream_capture capture{shared_stream().get()};
    REQUIRE_THROWS_AS(read_rows(src, columns, slots, 0, num_rows, backend), std::invalid_argument);
  }
  // The file was not read, and the destinations are as they were.
  REQUIRE(backend->host_reads() == 0);
  REQUIRE(backend->device_requests() == 0);
  for (std::size_t i = 0; i < columns.size(); ++i) {
    check_slot(src.columns[columns[i]], slots[i], 0, 0, 0, 0);
  }

  // The same read is served once the stream runs what is enqueued on it.
  const auto result = read_rows(src, columns, slots, 0, num_rows, backend);
  check_read(src, columns, slots, result, 0, num_rows);
}

TEST_CASE("disk row-range reader refuses offsets that do not fit 4-byte destination offsets",
          "[row_range_reader_disk]")
{
  // The rebased offsets start just below INT32_MAX; the chars of the range push them past it.
  constexpr std::size_t num_rows = 64;
  const auto src                 = make_source(num_rows);
  const auto& col                = src.columns[col_string_all];
  const std::size_t chars        = col.chars_bytes(0, num_rows);
  REQUIRE(chars > 10);
  const std::size_t dst_byte_offset =
    static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) - 10;
  const std::uint8_t offset_width = GENERATE(std::uint8_t{4}, std::uint8_t{8});
  CAPTURE(static_cast<int>(offset_width));

  // The fixed-width column comes first: a refused read must not have written it either.
  const std::vector<std::size_t> columns{col_int8, col_string_all};
  std::vector<slot> slots;
  slots.push_back(make_roomy_slot(src.columns[col_int8], 0, num_rows, 0, 0, 4, false));
  // The chars slot is real memory, so a reader that did not refuse would still write in bounds.
  slot str;
  str.data                = rmm::device_buffer(dst_byte_offset + chars, shared_stream());
  str.offsets             = device_filled((num_rows + 1) * offset_width, default_fill);
  str.dst.type_id         = static_cast<std::int32_t>(col.type);
  str.dst.data            = device_buffer_slot{str.data.data(), str.data.size()};
  str.dst.offsets         = device_buffer_slot{str.offsets.data(), str.offsets.size()};
  str.dst.offset_width    = offset_width;
  str.dst.dst_byte_offset = dst_byte_offset;
  slots.push_back(std::move(str));

  if (offset_width == 4) {
    REQUIRE_THROWS_AS(read_rows(src, columns, slots, 0, num_rows), std::overflow_error);
    shared_stream().sync();
    const auto untouched = [](const rmm::device_buffer& buffer) {
      const auto bytes = to_host(buffer);
      return std::all_of(
        bytes.begin(), bytes.end(), [](std::uint8_t b) { return b == default_fill; });
    };
    REQUIRE(untouched(slots[1].offsets));
    REQUIRE(untouched(slots[0].data));
  } else {
    const auto result = read_rows(src, columns, slots, 0, num_rows);
    REQUIRE(result.rows_written == num_rows);
    REQUIRE(result.data_bytes_written == std::vector<std::size_t>{num_rows, chars});

    const auto raw = to_host(slots[1].offsets);
    std::vector<std::int64_t> values(num_rows + 1);
    std::memcpy(values.data(), raw.data(), values.size() * sizeof(std::int64_t));
    for (std::size_t i = 0; i <= num_rows; ++i) {
      INFO("offset " << i);
      REQUIRE(values[i] == static_cast<std::int64_t>(dst_byte_offset) + col.offsets[i]);
    }
    std::vector<std::uint8_t> written(chars);
    REQUIRE(cudaMemcpy(written.data(),
                       static_cast<const std::uint8_t*>(slots[1].data.data()) + dst_byte_offset,
                       chars,
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    const std::vector<std::uint8_t> expected(col.data.begin(),
                                             col.data.begin() + static_cast<std::ptrdiff_t>(chars));
    REQUIRE(written == expected);
  }
}

TEST_CASE("disk row-range reader refuses STRING offsets that are neither INT32 nor INT64",
          "[row_range_reader_disk]")
{
  constexpr std::size_t num_rows = 300;
  const auto src                 = make_source(num_rows);
  // Only the type the file records for the offsets child changes. UINT32 is as wide as a type
  // the reader takes, and is refused like the others.
  const auto offsets_type = GENERATE(cudf::type_id::UINT32, cudf::type_id::INT16);
  CAPTURE(static_cast<int>(offsets_type));
  const auto changed = with_changed_layout(src, [&](std::vector<memory::column_metadata>& layout) {
    layout.at(col_string_all).children.at(0).type_id = static_cast<std::int32_t>(offsets_type);
  });
  const auto backend = make_recording_backend();

  SECTION("before the file is read or a destination written")
  {
    // The supported column comes first: a refused read must not have written it either.
    const std::vector<std::size_t> columns{col_int8, col_string_all};
    std::vector<slot> slots;
    for (const auto c : columns) {
      slots.push_back(make_roomy_slot(changed.columns[c], 0, num_rows));
    }
    REQUIRE_THROWS_AS(read_rows(changed, columns, slots, 0, num_rows, backend),
                      row_range_unsupported_error);
    shared_stream().sync();
    REQUIRE(backend->host_reads() == 0);
    REQUIRE(backend->device_requests() == 0);
    for (std::size_t i = 0; i < columns.size(); ++i) {
      check_slot(changed.columns[columns[i]], slots[i], 0, 0, 0, 0);
    }
  }

  SECTION("the other columns of the same file still read")
  {
    const std::vector<std::size_t> columns{col_int8, col_string};
    std::vector<slot> slots;
    for (const auto c : columns) {
      slots.push_back(make_roomy_slot(changed.columns[c], 0, num_rows));
    }
    const auto result = read_rows(changed, columns, slots, 0, num_rows, backend);
    check_read(changed, columns, slots, result, 0, num_rows);
  }
}

TEST_CASE("disk row-range reader writes nothing when the file layout of a later column is refused",
          "[row_range_reader_disk]")
{
  constexpr std::size_t num_rows  = 400;
  constexpr std::size_t row_begin = 33;
  constexpr std::size_t rows      = 200;
  const auto src                  = make_source(num_rows);

  // The refused column comes last. The two before it are the ones a reader would enqueue work
  // for as it visits them: the offsets of the STRING column and the null bits of both.
  std::vector<std::size_t> columns{col_string_all, col_int8};
  disk_source changed;
  SECTION("a fixed-width data buffer shorter than the rows")
  {
    changed = with_changed_layout(src, [&](std::vector<memory::column_metadata>& layout) {
      layout.at(col_int64).data_size = (row_begin + rows) * sizeof(std::int64_t) - 1;
    });
    columns.push_back(col_int64);
  }
  SECTION("a null mask shorter than the rows")
  {
    REQUIRE(src.columns[col_int32].null_count > 0);
    // A zero-byte mask still represents a nullable column and must fail the same check.
    constexpr std::size_t words = (row_begin + rows + 31) / 32;
    const auto mask_words       = GENERATE(std::size_t{0}, words - 1);
    CAPTURE(mask_words);
    changed = with_changed_layout(src, [&](std::vector<memory::column_metadata>& layout) {
      layout.at(col_int32).null_mask_size = mask_words * sizeof(std::uint32_t);
    });
    columns.push_back(col_int32);
  }

  std::vector<slot> slots;
  for (const auto c : columns) {
    slots.push_back(make_roomy_slot(changed.columns[c], row_begin, rows, 5, 7));
  }
  REQUIRE_THROWS_WITH(read_rows(changed, columns, slots, row_begin, rows),
                      Catch::Matchers::ContainsSubstring("is shorter than the requested rows"));
  shared_stream().sync();
  for (std::size_t i = 0; i < columns.size(); ++i) {
    check_slot(changed.columns[columns[i]],
               slots[i],
               row_begin,
               0,
               slots[i].dst.dst_row_offset,
               slots[i].dst.dst_byte_offset);
  }
}

TEST_CASE("disk row-range reader refuses decreasing interior STRING offsets before writing",
          "[row_range_reader_disk]")
{
  constexpr std::size_t row_begin = 33;
  constexpr std::size_t rows      = 1500;
  const bool wide_source          = GENERATE(false, true);
  // Inside the first chunk, or the first new offset after the 1024-row probe.
  const auto index = GENERATE(std::size_t{2}, std::size_t{1025});
  CAPTURE(wide_source, index);
  const auto src = make_source(row_begin + rows, wide_source);

  // Keep both endpoints intact. Only the comparison with the preceding offset detects the drop.
  const auto& table       = src.rep->get_disk_table();
  const auto& child       = table.columns.at(col_string_all).children.at(0);
  const std::size_t width = wide_source ? 8 : 4;
  REQUIRE(src.columns[col_string_all].offsets.at(row_begin + index - 1) > 0);
  std::fstream file(table.file_path, std::ios::binary | std::ios::in | std::ios::out);
  file.seekp(static_cast<std::streamoff>(child.data_offset + (row_begin + index) * width));
  const char zero[8]{};
  file.write(zero, static_cast<std::streamsize>(width));
  file.close();
  REQUIRE(file.good());

  const auto backend = make_recording_backend();
  const std::vector<std::size_t> columns{col_int8, col_string_all};
  std::vector<slot> slots;
  for (const auto c : columns) {
    slots.push_back(make_roomy_slot(src.columns[c], row_begin, rows));
  }
  REQUIRE_THROWS_WITH(read_rows(src, columns, slots, row_begin, rows, backend),
                      Catch::Matchers::ContainsSubstring("STRING offsets are not ascending"));
  shared_stream().sync();
  REQUIRE(backend->device_requests() == 0);
  for (std::size_t i = 0; i < columns.size(); ++i) {
    check_slot(src.columns[columns[i]], slots[i], row_begin, 0, 0, 0);
  }
}

TEST_CASE("disk row-range reader distinguishes a short STRING source from a full destination",
          "[row_range_reader_disk]")
{
  const bool wide_source = GENERATE(false, true);
  CAPTURE(wide_source);
  host_column str;
  str.type         = cudf::type_id::STRING;
  str.wide_offsets = wide_source;
  str.offsets      = {0, 65};
  str.data.resize(65, 'x');
  const auto src     = make_source_from({str}, 1);
  const auto backend = make_recording_backend();
  std::vector<slot> slots;
  slots.push_back(make_slot(str, {.data_bytes = 64, .offsets_bytes = 2 * sizeof(std::int32_t)}));

  // A valid 65-byte row can be retried with a larger destination.
  const auto result = read_rows(src, {0}, slots, 0, 1, backend);
  check_read(src, {0}, slots, result, 0, 0);

  // The same offsets cannot describe a row in a missing or one-byte chars buffer.
  const bool missing = GENERATE(false, true);
  CAPTURE(missing);
  const auto changed = with_changed_layout(src, [&](auto& layout) {
    if (missing) {
      layout.at(0).has_data = false;
    } else {
      layout.at(0).data_size = 1;
    }
  });
  REQUIRE_THROWS_WITH(read_rows(changed, {0}, slots, 0, 1, backend),
                      Catch::Matchers::ContainsSubstring("STRING chars buffer is shorter"));
  shared_stream().sync();
  REQUIRE(backend->device_requests() == 0);
  check_slot(str, slots.front(), 0, 0, 0, 0);
}

TEST_CASE("disk row-range reader reads only the STRING offsets it needs", "[row_range_reader_disk]")
{
  constexpr std::size_t num_rows         = 20000;
  constexpr std::size_t dst_offset_width = 4;
  const bool wide_source                 = GENERATE(false, true);
  CAPTURE(wide_source);
  // The host reads are of source offsets, so their size follows the source width.
  const std::size_t src_offset_width     = wide_source ? 8 : 4;
  const std::size_t source_offsets_bytes = (num_rows + 1) * src_offset_width;
  std::vector<host_column> source_columns;
  source_columns.push_back(make_long_string_column(num_rows, 7, wide_source));
  source_columns.push_back(make_fixed_column(cudf::type_id::INT32, 4, num_rows, false, 8));
  const auto src  = make_source_from(std::move(source_columns), num_rows);
  const auto& str = src.columns[0];
  const std::vector<std::size_t> columns{0, 1};

  // Chars slots for about 100 rows (inside the first offsets chunk), about 3000 rows (several
  // chunks) and all rows; the offsets slot always has room for the whole table.
  const auto chars_capacity =
    GENERATE(std::size_t{10} << 10, std::size_t{300} << 10, std::size_t{4} << 20);
  CAPTURE(chars_capacity);

  std::size_t row_begin = 0;
  for (std::size_t window = 0; window < 4 && row_begin < num_rows; ++window) {
    CAPTURE(window, row_begin);
    // Brute-force rule 1 for the chars slot; nothing else limits the rows.
    std::size_t expected = 0;
    while (row_begin + expected < num_rows &&
           str.chars_bytes(row_begin, expected + 1) <= chars_capacity) {
      ++expected;
    }
    REQUIRE(expected > 0);

    slot_spec spec;
    spec.data_bytes    = chars_capacity;
    spec.offsets_bytes = (num_rows + 1) * dst_offset_width;
    std::vector<slot> slots;
    slots.push_back(make_slot(str, spec));
    slots.push_back(make_roomy_slot(src.columns[1], row_begin, num_rows, 0, 0, 4, false));

    const auto backend = make_recording_backend();
    const auto result  = read_rows(src, columns, slots, row_begin, num_rows, backend);
    check_read(src, columns, slots, result, row_begin, expected);

    // Chunks double from 1024 rows and stop at the first one that overflows the chars slot, so at
    // most max(1024, 2 * delivered) rows' offsets (plus one) are read, whatever the offsets slot
    // and max_rows allow.
    const std::size_t read_bound =
      (std::max<std::size_t>(1024, 2 * expected) + 1) * src_offset_width;
    CHECK(backend->host_read_bytes() >= (expected + 1) * src_offset_width);
    CHECK(backend->host_read_bytes() <= read_bound);
    if (expected < 4096) { CHECK(backend->host_read_bytes() < source_offsets_bytes / 4); }

    row_begin += expected;
  }
  REQUIRE(row_begin > 0);
}
