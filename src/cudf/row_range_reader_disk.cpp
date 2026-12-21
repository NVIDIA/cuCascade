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

#include "row_range_detail.hpp"

#include <cucascade/cudf/disk_io_context.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/data/disk_file_format.hpp>
#include <cucascade/error.hpp>
#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/types.hpp>
#include <cucascade/memory/column_metadata.hpp>
#include <cucascade/memory/disk_table.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <cudf/types.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cucascade::detail {

namespace {

/// Rows whose offsets the first host read of a STRING column covers.
constexpr std::size_t first_offset_chunk_rows = 1024;

/// Synchronizes the stream on scope exit when a copy out of pageable host memory was enqueued on
/// it. CUDA may stage such a copy on a worker thread after cudaMemcpyAsync returns, so the host
/// bytes must stay alive until the stream has run it. Rule 6 allows this reader the wait.
struct host_copy_guard {
  ::cuda::stream_ref stream;
  bool pending{false};

  explicit host_copy_guard(::cuda::stream_ref s) : stream(s) {}
  host_copy_guard(const host_copy_guard&)            = delete;
  host_copy_guard& operator=(const host_copy_guard&) = delete;
  ~host_copy_guard()
  {
    if (pending) { static_cast<void>(cudaStreamSynchronize(stream.get())); }
  }
};

/// A read that delivered fewer bytes than asked for: the batch file is truncated.
[[noreturn]] void throw_short_read(const io::io_object& object,
                                   std::size_t got,
                                   std::size_t expected)
{
  throw std::runtime_error("row-range read (disk): read of '" + object.object_path() +
                           "' transferred " + std::to_string(got) + " of " +
                           std::to_string(expected) + " bytes");
}

[[noreturn]] void fail_layout(std::size_t column, const std::string& what)
{
  throw std::runtime_error("row-range read (disk): column " + std::to_string(column) + ": " + what);
}

/// A STRING column's source offsets starting at the request's row_begin, read on demand.
struct host_offsets {
  std::vector<std::byte> bytes;  ///< The offsets read so far, `width` bytes each
  std::uint8_t width{4};         ///< 4 (INT32) or 8 (INT64)
  std::size_t file_offset{0};    ///< File offset of the offset of row_begin
  std::size_t chars_size{0};     ///< Recorded chars buffer size, or zero if absent
  /// False for a column without an offsets child. Such a column holds no chars (all its rows are
  /// null), so every source offset is 0 and nothing is read from the file.
  bool in_file{false};

  /// Offset number @p index of the run (0 is the offset of row_begin); throws past the read ones.
  [[nodiscard]] std::int64_t at(std::size_t index) const
  {
    return load_offset(bytes, width, index);
  }

  /// Extend the host copy to the offsets of the first @p rows rows (`rows + 1` offsets).
  void fetch_up_to(std::size_t rows,
                   io::ioctx& ctx,
                   const io::io_object& object,
                   std::size_t column)
  {
    const std::size_t have = bytes.size();
    const std::size_t want = (rows + 1) * width;
    if (want <= have) { return; }
    bytes.resize(want);
    // Synchronous, cache-unaware host read on the calling thread's reactor.
    const std::size_t got = ctx.host_read_io(object,
                                             file_offset + have,
                                             want - have,
                                             reinterpret_cast<std::uint8_t*>(bytes.data() + have));
    if (got != want - have) { throw_short_read(object, got, want - have); }

    // Fitting assumes nonnegative, nondecreasing offsets. Check only the new entries,
    // including the transition from the last offset of the previous chunk.
    const std::size_t first = have / width;
    std::int64_t previous   = first == 0 ? 0 : at(first - 1);
    for (std::size_t i = first; i <= rows; ++i) {
      const auto current = at(i);
      if (current < previous) { fail_layout(column, "STRING offsets are not ascending"); }
      previous = current;
    }
    // The last offset bounds every nonempty span in the probe. Check it before fitting so a
    // corrupt row cannot look like a request to retry with a larger destination.
    if (previous > at(0) && static_cast<std::size_t>(previous) > chars_size) {
      fail_layout(column, "STRING chars buffer is shorter than the requested rows");
    }
  }
};

/// Holds the future of the one vectored device read and waits for it if it is destroyed
/// unconsumed, so the request never outlives the destinations and scratch buffers it writes.
class pending_read {
 public:
  explicit pending_read(exec::semi_future<std::size_t>&& future) noexcept
    : _future(std::move(future))
  {
  }
  pending_read(const pending_read&)            = delete;
  pending_read& operator=(const pending_read&) = delete;
  ~pending_read()
  {
    if (!_future.valid()) { return; }
    try {
      _future.wait();
    } catch (...) {
      // Unwinding from another error already.
    }
  }

  [[nodiscard]] std::size_t get() { return std::move(_future).get(); }

 private:
  exec::semi_future<std::size_t> _future;
};

/**
 * @brief Reads byte ranges of one batch file into device memory.
 *
 * Buffers start on a DISK_FILE_ALIGNMENT boundary in the file. Device reads are issued only at
 * file offsets that are a multiple of it, because an O_DIRECT / GDS backend cannot read from an
 * arbitrary file offset. The reads are queued and issued together by submit() as ONE vectored
 * request on the io context (one future), ordered after the work already queued on the stream.
 */
class range_reader {
 public:
  range_reader(io::ioctx& ctx,
               const io::io_object& object,
               memory::reservation* scratch,
               ::cuda::stream_ref stream)
    : _ctx(ctx), _object(object), _scratch(scratch), _stream(stream)
  {
  }

  /// Queue a read of file bytes [file_offset, file_offset + size) into `dst`.
  void read_into(void* dst, std::size_t size, std::size_t file_offset)
  {
    if (size == 0) { return; }
    auto* out                = static_cast<std::byte*>(dst);
    const std::size_t prefix = file_offset % DISK_FILE_ALIGNMENT;
    if (prefix != 0) {
      // The first (partial) block goes through scratch; the rest starts on a block boundary and is
      // read straight into the destination.
      const std::size_t head = std::min(size, DISK_FILE_ALIGNMENT - prefix);
      _head_copies.push_back({out, read_aligned_superset(head, file_offset), head});
      out += head;
      size -= head;
      file_offset += head;
    }
    if (size > 0) { queue(out, size, file_offset); }
  }

  /// Queue a read of file bytes [file_offset, file_offset + size) into a scratch buffer owned by
  /// this reader and return a pointer to the first requested byte, valid once submit() has run.
  /// The pointer is as aligned as `file_offset`.
  [[nodiscard]] const std::byte* read_aligned_superset(std::size_t size, std::size_t file_offset)
  {
    const std::size_t prefix = file_offset % DISK_FILE_ALIGNMENT;
    auto& buffer             = allocate(prefix + size);
    queue(buffer.data(), prefix + size, file_offset - prefix);
    return static_cast<const std::byte*>(buffer.data()) + prefix;
  }

  /// Issue the queued reads as one batch, then move the partial first blocks into place.
  void submit()
  {
    if (!_reads.empty()) {
      // The future resolves once every byte is in device memory; no stream synchronization is
      // needed to finish the read, and the copies below are ordered after it on `_stream`.
      pending_read request{_ctx.device_readv_async_io(_object, _reads, _stream)};
      const std::size_t got = request.get();
      if (got != _read_bytes) { throw_short_read(_object, got, _read_bytes); }
    }
    _reads.clear();
    _read_bytes = 0;
    for (const auto& copy : _head_copies) {
      CUCASCADE_CUDA_TRY(
        cudaMemcpyAsync(copy.dst, copy.src, copy.size, cudaMemcpyDeviceToDevice, _stream.get()));
    }
    _head_copies.clear();
  }

  /// Allocate a temporary that lives as long as this reader.
  [[nodiscard]] rmm::device_buffer& allocate(std::size_t bytes)
  {
    return _temporaries.emplace_back(allocate_scratch(_scratch, bytes, _stream));
  }

 private:
  /// A partial first block read into scratch, to copy to its destination after the read.
  struct head_copy {
    std::byte* dst;
    const std::byte* src;
    std::size_t size;
  };

  void queue(void* dst, std::size_t size, std::size_t file_offset)
  {
    _reads.emplace_back(file_offset, size, static_cast<std::uint8_t*>(dst));
    _read_bytes += size;
  }

  io::ioctx& _ctx;
  const io::io_object& _object;
  memory::reservation* _scratch;
  ::cuda::stream_ref _stream;
  // Freed on `_stream` (rmm::device_buffer remembers its stream), after the work that uses them.
  std::vector<rmm::device_buffer> _temporaries;
  std::vector<io::slice> _reads;
  std::size_t _read_bytes{0};
  std::vector<head_copy> _head_copies;
};

/// Null bits of one column to copy out of a mask read queued on a range_reader.
struct mask_copy {
  std::uint32_t* dst;
  std::size_t dst_bit;
  const std::uint32_t* src;
  std::size_t src_bit;
};

[[nodiscard]] bool is_string(const memory::column_metadata& meta)
{
  return static_cast<cudf::type_id>(meta.type_id) == cudf::type_id::STRING;
}

[[nodiscard]] bool may_have_nulls(const memory::column_metadata& meta)
{
  // Anything but 0 counts, so a domain-defined "unknown" null count is treated as "has nulls".
  return meta.has_null_mask && meta.null_count != 0;
}

/// Width in bytes of one source offset of a STRING column, from the type the file records for
/// its offsets child. Only INT32 and INT64 offsets are read (rule 5).
[[nodiscard]] std::uint8_t source_offset_width(const memory::column_metadata& offsets_child,
                                               std::size_t request_index)
{
  const auto type = static_cast<cudf::type_id>(offsets_child.type_id);
  if (type == cudf::type_id::INT32) { return 4; }
  if (type == cudf::type_id::INT64) { return 8; }
  throw row_range_unsupported_error(
    "row-range read (disk): requested column " + std::to_string(request_index) +
    ": STRING offsets have type id " + std::to_string(offsets_child.type_id) +
    ", expected INT32 or INT64");
}

/// The part of a source null mask that holds the bits of a run of rows, in whole 32-bit words.
struct mask_extent {
  std::size_t first;  ///< Byte offset of the first word within the mask
  std::size_t bytes;  ///< Bytes of the words
};

[[nodiscard]] mask_extent mask_words_of(std::size_t row_begin, std::size_t rows)
{
  const std::size_t first_word = row_begin / 32;
  const std::size_t last_word  = (row_begin + rows + 31) / 32;
  return {first_word * sizeof(std::uint32_t), (last_word - first_word) * sizeof(std::uint32_t)};
}

}  // namespace

row_range_result read_rows_disk(const idata_representation& source,
                                const row_range_request& request,
                                std::span<column_destination> dst,
                                ::cuda::stream_ref stream,
                                memory::reservation* scratch,
                                std::unique_ptr<row_range_reader_state>* /*state*/,
                                std::shared_ptr<io::ioctx> io_context)
{
  const auto* disk = dynamic_cast<const disk_data_representation*>(&source);
  if (disk == nullptr) {
    throw std::invalid_argument("row-range read (disk): source is not a disk_data_representation");
  }
  // Held for the whole call, so a concurrent memory_space::set_io_context() cannot tear the
  // context down underneath the read.
  const std::shared_ptr<io::ioctx> ctx_owner =
    io_context != nullptr ? std::move(io_context)
                          : resolve_disk_io_context(source.get_memory_space());
  io::ioctx& ctx    = *ctx_owner;
  const auto& table = disk->get_disk_table();
  // Opened lazily, once per call: a call that delivers no rows does no I/O at all.
  std::shared_ptr<io::io_object> object;
  auto file = [&]() -> const io::io_object& {
    if (object == nullptr) { object = ctx.open_io_object(std::string(table.file_path)); }
    return *object;
  };

  const std::size_t num_columns = request.columns.size();
  const std::size_t num_rows =
    table.columns.empty() ? 0 : static_cast<std::size_t>(table.columns.front().num_rows);

  // ---- validation (rules 2, 4, 5) ----
  std::vector<const memory::column_metadata*> metas(num_columns);
  std::vector<std::int32_t> type_ids(num_columns);
  for (std::size_t i = 0; i < num_columns; ++i) {
    if (request.columns[i] >= table.columns.size()) {
      throw std::out_of_range("row-range read (disk): requested column index " +
                              std::to_string(request.columns[i]) + " is past the source's " +
                              std::to_string(table.columns.size()) + " columns");
    }
    metas[i]    = &table.columns[request.columns[i]];
    type_ids[i] = metas[i]->type_id;
  }
  validate_request(request, std::span<const column_destination>{dst}, type_ids, num_rows);
  // Width of one source offset, for the STRING columns that have an offsets child.
  std::vector<std::uint8_t> source_offset_widths(num_columns, 4);
  for (std::size_t i = 0; i < num_columns; ++i) {
    if (dst[i].null_mask.data == nullptr && may_have_nulls(*metas[i])) {
      throw row_range_unsupported_error("row-range read (disk): requested column " +
                                        std::to_string(i) +
                                        " may contain nulls but its destination has no null mask");
    }
    if (is_string(*metas[i]) && !metas[i]->children.empty()) {
      source_offset_widths[i] = source_offset_width(metas[i]->children.front(), i);
    }
  }

  // A graph cannot replay this read: the file is read by this call and not by a graph node, and
  // the device temporaries and host offsets that the enqueued work reads are gone when the call
  // returns. Refused before the file is touched.
  refuse_stream_capture(stream, "row-range read (disk)");

  row_range_result result;
  result.data_bytes_written.assign(num_columns, 0);

  // ---- fitting (rule 1) ----
  std::vector<fit_column> fit(num_columns);
  for (std::size_t i = 0; i < num_columns; ++i) {
    fit[i].dst       = &dst[i];
    fit[i].is_string = is_string(*metas[i]);
    if (fit[i].is_string) {
      fit[i].offset_at = [](std::size_t) { return std::int64_t{0}; };
    } else {
      fit[i].fixed_width =
        cudf::size_of(cudf::data_type{static_cast<cudf::type_id>(metas[i]->type_id)});
    }
  }
  // First pass with chars that always fit: an upper bound from the closed-form terms alone, read
  // from the slot capacities without touching the file.
  std::size_t k_bound = fit_rows(fit, request.row_begin, request.max_rows, num_rows);

  // Second pass: small synchronous host reads of the STRING offsets, in chunks that double in size
  // and stop at the first one whose chars overflow a data slot, so the offsets read are
  // proportional to the rows delivered and not to k_bound.
  std::vector<host_offsets> offsets(num_columns);
  if (k_bound > 0) {
    bool any_offsets = false;
    for (std::size_t i = 0; i < num_columns; ++i) {
      if (!fit[i].is_string) { continue; }
      const auto& meta = *metas[i];
      // No offsets child: the first-pass stub already describes the column (see
      // host_offsets::in_file).
      if (meta.children.empty()) { continue; }
      const auto& child       = meta.children.front();
      auto& host              = offsets[i];
      host.width              = source_offset_widths[i];
      const std::size_t first = request.row_begin * host.width;
      if (!child.has_data || first + (k_bound + 1) * host.width > child.data_size) {
        fail_layout(i, "STRING offsets buffer is shorter than the requested rows");
      }
      host.file_offset = child.data_offset + first;
      host.chars_size  = meta.has_data ? meta.data_size : 0;
      fit[i].offset_at = [&host, row_begin = request.row_begin](std::size_t row) {
        return host.at(row - row_begin);
      };
      host.in_file = true;
      any_offsets  = true;
    }
    if (any_offsets) {
      k_bound = probe_offsets_for_fit(
        fit, request.row_begin, k_bound, first_offset_chunk_rows, [&](std::size_t rows) {
          // Every STRING column is read up to `rows`: the fit below indexes all of them.
          for (std::size_t i = 0; i < offsets.size(); ++i) {
            if (offsets[i].in_file) { offsets[i].fetch_up_to(rows, ctx, file(), i); }
          }
        });
    }
  }
  // Only the offsets of rows [row_begin, row_begin + k_bound] are on the host.
  const std::size_t k = k_bound == 0 ? 0 : fit_rows(fit, request.row_begin, k_bound, num_rows);

  result.rows_written     = k;
  result.source_exhausted = request.row_begin + k == num_rows;
  if (k == 0) { return result; }

  // Size every column and check it against the layout the file records before anything is
  // enqueued, so a read refused for either leaves the destination untouched.
  for (std::size_t i = 0; i < num_columns; ++i) {
    const auto& meta = *metas[i];
    if (fit[i].is_string) {
      std::size_t chars = 0;
      if (offsets[i].in_file) {
        const std::int64_t begin = offsets[i].at(0);
        const std::int64_t end   = offsets[i].at(k);
        chars                    = static_cast<std::size_t>(end - begin);
      }
      check_offsets_fit(dst[i], chars, i);
      result.data_bytes_written[i] = chars;
    } else {
      const std::size_t width = fit[i].fixed_width;
      const std::size_t bytes = k * width;
      if (!meta.has_data || request.row_begin * width + bytes > meta.data_size) {
        fail_layout(i, "data buffer is shorter than the requested rows");
      }
      result.data_bytes_written[i] = bytes;
    }
    if (dst[i].null_mask.data != nullptr && may_have_nulls(meta)) {
      const auto words = mask_words_of(request.row_begin, k);
      if (words.first + words.bytes > meta.null_mask_size) {
        fail_layout(i, "null mask is shorter than the requested rows");
      }
    }
  }

  // ---- device reads, all ordered on `stream` ----
  // The file reads of all columns are queued, then issued as one batch; the copies out of scratch
  // follow it.
  // Declared before anything is enqueued, so it also runs when a later column throws.
  host_copy_guard host_copies{stream};
  if (!ctx.supports_device_read()) {
    throw std::logic_error(
      "row-range read (disk): the io context of the DISK memory space cannot read into device "
      "memory");
  }
  range_reader reader(ctx, file(), scratch, stream);
  std::vector<mask_copy> mask_copies;
  for (std::size_t i = 0; i < num_columns; ++i) {
    const auto& meta = *metas[i];
    const auto& out  = dst[i];

    if (fit[i].is_string && !offsets[i].in_file) {
      // No chars to read: every destination offset is the append position.
      fill_offsets(
        static_cast<std::byte*>(out.offsets.data) + out.dst_row_offset * out.offset_width,
        out.offset_width,
        k + 1,
        static_cast<std::int64_t>(out.dst_byte_offset),
        stream);
    } else if (fit[i].is_string) {
      const auto& host        = offsets[i];
      const std::size_t chars = result.data_bytes_written[i];
      if (chars > 0) {
        reader.read_into(static_cast<std::byte*>(out.data.data) + out.dst_byte_offset,
                         chars,
                         meta.data_offset + static_cast<std::size_t>(host.at(0)));
      }

      // Offsets: the host vector already holds the source values; copy the k + 1 of them to the
      // device and rebase there (rule 3). The copy is asynchronous, so `offsets` must outlive it:
      // `host_copies` synchronizes the stream once, when this call ends.
      const std::size_t bytes = (k + 1) * host.width;
      auto& staged            = reader.allocate(bytes);
      CUCASCADE_CUDA_TRY(cudaMemcpyAsync(
        staged.data(), host.bytes.data(), bytes, cudaMemcpyHostToDevice, stream.get()));
      host_copies.pending = true;
      rebase_offsets(
        static_cast<std::byte*>(out.offsets.data) + out.dst_row_offset * out.offset_width,
        out.offset_width,
        staged.data(),
        host.width,
        k + 1,
        static_cast<std::int64_t>(out.dst_byte_offset),
        stream);
    } else {
      const std::size_t width = fit[i].fixed_width;
      reader.read_into(static_cast<std::byte*>(out.data.data) + out.dst_row_offset * width,
                       result.data_bytes_written[i],
                       meta.data_offset + request.row_begin * width);
    }

    // Null bits (rule 4).
    if (out.null_mask.data == nullptr) { continue; }
    auto* dst_mask = static_cast<std::uint32_t*>(out.null_mask.data);
    if (!may_have_nulls(meta)) {
      copy_bits(dst_mask, out.dst_row_offset, nullptr, 0, k, stream);
      continue;
    }
    // The words start at a multiple of 4 bytes and the mask on a block boundary, so they are
    // aligned.
    const auto words = mask_words_of(request.row_begin, k);
    const auto* src_mask =
      reader.read_aligned_superset(words.bytes, meta.null_mask_offset + words.first);
    mask_copies.push_back({dst_mask,
                           out.dst_row_offset,
                           reinterpret_cast<const std::uint32_t*>(src_mask),
                           request.row_begin % 32});
  }

  reader.submit();
  for (const auto& copy : mask_copies) {
    copy_bits(copy.dst, copy.dst_bit, copy.src, copy.src_bit, k, stream);
  }
  return result;
}

}  // namespace cucascade::detail
