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

#include <cucascade/cudf/disk_io_context.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/types.hpp>
#include <cucascade/memory/column_metadata.hpp>
#include <cucascade/memory/disk_table.hpp>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

using namespace cucascade;
using namespace cucascade::test::row_range;

namespace {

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

// Call the DISK reader directly so capture rejection and the backend's I/O are observable.
row_range_result read_disk(const test_source& src,
                           const std::vector<std::size_t>& columns,
                           const std::vector<slot>& slots,
                           std::size_t begin,
                           std::size_t rows,
                           std::shared_ptr<io::ioctx> backend = nullptr)
{
  auto dst    = destinations(slots);
  auto result = detail::read_rows_disk(
    *src.rep, {columns, begin, rows}, dst, shared_stream(), nullptr, nullptr, std::move(backend));
  shared_stream().sync();
  return result;
}

/// @p src again, over a copy of its file, with the column layout the file records edited by
/// @p change. The bytes of the file are the same; the host ground truth is the one of @p src.
test_source with_changed_layout(
  const test_source& src, const std::function<void(std::vector<memory::column_metadata>&)>& change)
{
  const auto& table = dynamic_cast<const disk_data_representation&>(*src.rep).get_disk_table();
  // The copy is deleted by the representation that owns it, like any batch file.
  auto path =
    memory::generate_disk_file_path(std::filesystem::path(table.file_path).parent_path().string());
  std::filesystem::copy_file(
    table.file_path, path, std::filesystem::copy_options::overwrite_existing);
  auto layout = table.columns;
  change(layout);

  test_source changed;
  changed.num_rows = src.num_rows;
  changed.columns  = src.columns;
  changed.rep      = std::make_unique<disk_data_representation>(
    std::make_unique<memory::disk_table_allocation>(
      std::move(path), std::move(layout), table.data_size),
    disk_space());
  return changed;
}

}  // namespace

TEST_CASE("disk row-range reader handles unaligned row ranges", "[row_range_reader_disk]")
{
  constexpr std::size_t num_rows = 5000;
  const auto src                 = make_source(Tier::DISK, num_rows);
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
  auto slots        = make_slots(src, columns, r.row_begin, r.max_rows);
  const auto result = read_disk(src, columns, slots, r.row_begin, r.max_rows, backend);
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
TEST_CASE("disk row-range reader gives the same result with an explicit io backend",
          "[row_range_reader_disk]")
{
  constexpr std::size_t num_rows  = 3000;
  constexpr std::size_t row_begin = 411;
  constexpr std::size_t max_rows  = 1777;
  const auto src                  = make_source(Tier::DISK, num_rows);
  const auto columns              = all_columns(src);
  const auto backend              = make_recording_backend();

  // nullptr => the backend of the source's memory space; the explicit one is not involved.
  auto default_slots        = make_slots(src, columns, row_begin, max_rows, 7, 11);
  const auto default_result = read_disk(src, columns, default_slots, row_begin, max_rows);
  check_read(src, columns, default_slots, default_result, row_begin, max_rows);
  REQUIRE(backend->device_read_offsets().empty());
  REQUIRE(backend->host_reads() == 0);

  auto explicit_slots = make_slots(src, columns, row_begin, max_rows, 7, 11);
  const auto explicit_result =
    read_disk(src, columns, explicit_slots, row_begin, max_rows, backend);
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

TEST_CASE("disk row-range reader refuses a GPU representation", "[row_range_reader_disk]")
{
  const auto gpu = make_source(Tier::GPU, 10);
  auto slots     = make_slots(gpu, {col_int32}, 0, 10);
  REQUIRE_THROWS_AS(read_disk(gpu, {col_int32}, slots, 0, 10), std::invalid_argument);
}

TEST_CASE("disk row-range reader refuses a stream that is capturing a graph",
          "[row_range_reader_disk]")
{
  constexpr std::size_t num_rows = 300;
  const auto src                 = make_source(Tier::DISK, num_rows);
  const auto backend             = make_recording_backend();
  const std::vector<std::size_t> columns{col_int32, col_string};
  auto slots = make_slots(src, columns, 0, num_rows);
  shared_stream().sync();

  {
    cucascade::test::stream_capture capture{shared_stream().get()};
    REQUIRE_THROWS_AS(read_disk(src, columns, slots, 0, num_rows, backend), std::invalid_argument);
  }
  // The file was not read, and the destinations are as they were.
  REQUIRE(backend->host_reads() == 0);
  REQUIRE(backend->device_requests() == 0);
  for (std::size_t i = 0; i < columns.size(); ++i) {
    check_slot(src.columns[columns[i]], slots[i], 0, 0, 0, 0);
  }

  // The same read is served once the stream runs what is enqueued on it.
  const auto result = read_disk(src, columns, slots, 0, num_rows, backend);
  check_read(src, columns, slots, result, 0, num_rows);
}

TEST_CASE("disk row-range reader refuses STRING offsets that are neither INT32 nor INT64",
          "[row_range_reader_disk]")
{
  constexpr std::size_t num_rows = 300;
  const auto src                 = make_source(Tier::DISK, num_rows);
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
    auto slots = make_slots(changed, columns, 0, num_rows);
    REQUIRE_THROWS_AS(read_disk(changed, columns, slots, 0, num_rows, backend),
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
    auto slots        = make_slots(changed, columns, 0, num_rows);
    const auto result = read_disk(changed, columns, slots, 0, num_rows, backend);
    check_read(changed, columns, slots, result, 0, num_rows);
  }
}

TEST_CASE("disk row-range reader writes nothing when the file layout of a later column is refused",
          "[row_range_reader_disk]")
{
  constexpr std::size_t num_rows  = 400;
  constexpr std::size_t row_begin = 33;
  constexpr std::size_t rows      = 200;
  const auto src                  = make_source(Tier::DISK, num_rows);

  // The refused column comes last. The two before it are the ones a reader would enqueue work
  // for as it visits them: the offsets of the STRING column and the null bits of both.
  std::vector<std::size_t> columns{col_string_all, col_int8};
  test_source changed;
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

  auto slots = make_slots(changed, columns, row_begin, rows, 5, 7);
  REQUIRE_THROWS_WITH(read_disk(changed, columns, slots, row_begin, rows),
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
  const auto src = make_source(Tier::DISK, row_begin + rows, wide_source);

  // Keep both endpoints intact. Only the comparison with the preceding offset detects the drop.
  const auto& table = dynamic_cast<const disk_data_representation&>(*src.rep).get_disk_table();
  const auto& child = table.columns.at(col_string_all).children.at(0);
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
  auto slots = make_slots(src, columns, row_begin, rows);
  REQUIRE_THROWS_WITH(read_disk(src, columns, slots, row_begin, rows, backend),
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
  const auto src     = make_source_from(Tier::DISK, {str}, 1);
  const auto backend = make_recording_backend();
  std::vector<slot> slots;
  slots.push_back(make_slot(str, {.data_bytes = 64, .offsets_bytes = 2 * sizeof(std::int32_t)}));

  // A valid 65-byte row can be retried with a larger destination.
  const auto result = read_disk(src, {0}, slots, 0, 1, backend);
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
  REQUIRE_THROWS_WITH(read_disk(changed, {0}, slots, 0, 1, backend),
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
  source_columns.push_back(make_string_column(num_rows, false, 7, wide_source, true));
  source_columns.push_back(make_fixed_column(cudf::type_id::INT32, 4, num_rows, false, 8));
  const auto src  = make_source_from(Tier::DISK, std::move(source_columns), num_rows);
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
    const auto result  = read_disk(src, columns, slots, row_begin, num_rows, backend);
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
