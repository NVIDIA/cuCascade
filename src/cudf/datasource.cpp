/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cucascade/cudf/datasource.hpp>
#include <cucascade/io/byte_range.hpp>
#include <cucascade/io/datasource.hpp>

#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cucascade::io {

namespace {

// A host read into a buffer that the returned future owns.  The read is declared after the buffer
// so that it is joined before the buffer is freed.
class owning_host_read {
 public:
  owning_host_read(std::vector<uint8_t> buffer, std::future<size_t> read) noexcept
    : _buffer(std::move(buffer)), _read(std::move(read))
  {
  }

  std::unique_ptr<cudf::io::datasource::buffer> operator()()
  {
    _buffer.resize(_read.get());
    return cudf::io::datasource::buffer::create(std::move(_buffer));
  }

 private:
  std::vector<uint8_t> _buffer;
  std::future<size_t> _read;
};

[[nodiscard]] ::cuda::stream_ref to_stream_ref(cudf_stream_type stream) noexcept
{
#if CUDF_VERSION_MAJOR > 26 || (CUDF_VERSION_MAJOR == 26 && CUDF_VERSION_MINOR >= 10)
  return stream;
#else
  return ::cuda::stream_ref{stream.value()};
#endif
}

}  // namespace

cudf_datasource::cudf_datasource(std::shared_ptr<io::datasource> source)
  : _source(std::move(source))
{
  if (!_source) { throw std::invalid_argument("cudf_datasource: source must be non-null"); }
}

cudf_datasource::~cudf_datasource() = default;

size_t cudf_datasource::size() const { return _source->size(); }

bool cudf_datasource::supports_device_read() const { return _source->supports_device_read(); }

bool cudf_datasource::is_device_read_preferred(size_t size) const
{
  return _source->is_device_read_preferred(size);
}

size_t cudf_datasource::host_read(size_t offset, size_t size, uint8_t* dst)
{
  return _source->host_read(offset, size, dst);
}

std::unique_ptr<cudf::io::datasource::buffer> cudf_datasource::host_read(size_t offset, size_t size)
{
  std::vector<uint8_t> buf(size);
  auto n = host_read(offset, size, buf.data());
  buf.resize(n);
  return cudf::io::datasource::buffer::create(std::move(buf));
}

std::future<size_t> cudf_datasource::host_read_async(size_t offset, size_t size, uint8_t* dst)
{
  return _source->host_read_async(offset, size, dst);
}

std::future<std::unique_ptr<cudf::io::datasource::buffer>> cudf_datasource::host_read_async(
  size_t offset, size_t size)
{
  auto file_size = _source->size();
  size           = std::min(size, file_size > offset ? file_size - offset : size_t{0});
  auto buf       = std::vector<uint8_t>(size);
  auto fut       = host_read_async(offset, size, buf.data());
  return std::async(std::launch::deferred, owning_host_read{std::move(buf), std::move(fut)});
}

std::unique_ptr<cudf::io::datasource::buffer> cudf_datasource::device_read(size_t offset,
                                                                           size_t size,
                                                                           cudf_stream_type stream)
{
  rmm::device_buffer buf(size, stream);
  auto n = device_read(offset, size, reinterpret_cast<uint8_t*>(buf.data()), stream);
  n      = std::min(n, size);
  buf.resize(n, stream);
  return cudf::io::datasource::buffer::create(std::move(buf));
}

size_t cudf_datasource::device_read(size_t offset,
                                    size_t size,
                                    uint8_t* dst,
                                    cudf_stream_type stream)
{
  return _source->device_read(offset, size, dst, to_stream_ref(stream));
}

std::future<size_t> cudf_datasource::device_read_async(size_t offset,
                                                       size_t size,
                                                       uint8_t* dst,
                                                       cudf_stream_type stream)
{
  return _source->device_read_async(offset, size, dst, to_stream_ref(stream));
}

std::vector<byte_range> to_byte_ranges(std::span<const cudf::io::text::byte_range_info> ranges)
{
  std::vector<byte_range> converted;
  converted.reserve(ranges.size());
  for (auto const& r : ranges) {
    converted.emplace_back(r.offset(), r.size());
  }
  return converted;
}

}  // namespace cucascade::io
