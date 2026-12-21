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

#pragma once

#include <cucascade/io/byte_range.hpp>
#include <cucascade/io/datasource.hpp>

#include <cudf/io/datasource.hpp>
#include <cudf/io/text/byte_range_info.hpp>
#include <cudf/version_config.hpp>

#if CUDF_VERSION_MAJOR < 26 || (CUDF_VERSION_MAJOR == 26 && CUDF_VERSION_MINOR < 10)
#include <rmm/cuda_stream_view.hpp>
#endif

#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <span>
#include <vector>

namespace cucascade::io {

#if CUDF_VERSION_MAJOR > 26 || (CUDF_VERSION_MAJOR == 26 && CUDF_VERSION_MINOR >= 10)
using cudf_stream_type = ::cuda::stream_ref;
#else
using cudf_stream_type = rmm::cuda_stream_view;
#endif

// ---------------------------------------------------------------------------
// cudf_datasource
// ---------------------------------------------------------------------------

/**
 * @brief @c cudf::io::datasource adapter over a cuCascade @c datasource.
 *
 * The cudf bridge over the cudf-free io core (<cucascade/io/datasource.hpp>):
 * every @c cudf::io::datasource override forwards to the wrapped
 * @c cucascade::io::datasource, adding only the @c datasource::buffer shapes
 * cudf expects.  Lives in the cucascade-cudf bundle — the io core has no cudf
 * dependency.
 *
 * The wrapped datasource is shared, so per-scan state (the @c fadvise cache
 * handle, a bound route) is the core object's: advise and prefetch through
 * @ref source(), then hand this adapter to cudf (e.g. in a
 * @c cudf::io::source_info).  The futures keep the core datasource's contract
 * (see @c cucascade::io::datasource): the future of an asynchronous read owns
 * the read, and getting, waiting on or destroying it waits until the read has
 * finished.
 */
class cudf_datasource final : public cudf::io::datasource {
 public:
  /// Wrap @p source, which must be non-null.
  explicit cudf_datasource(std::shared_ptr<io::datasource> source);

  ~cudf_datasource() override;

  cudf_datasource(cudf_datasource const&)            = delete;
  cudf_datasource& operator=(cudf_datasource const&) = delete;

  /// The wrapped cuCascade datasource.
  [[nodiscard]] io::datasource& source() const noexcept { return *_source; }

  /// The wrapped cuCascade datasource, shared.
  [[nodiscard]] std::shared_ptr<io::datasource> const& shared_source() const noexcept
  {
    return _source;
  }

  // ---- cudf::io::datasource overrides ---------------------------------------

  [[nodiscard]] size_t size() const override;

  [[nodiscard]] bool supports_device_read() const override;

  [[nodiscard]] bool is_device_read_preferred(size_t size) const override;

  size_t host_read(size_t offset, size_t size, uint8_t* dst) override;

  std::unique_ptr<cudf::io::datasource::buffer> host_read(size_t offset, size_t size) override;

  std::future<size_t> host_read_async(size_t offset, size_t size, uint8_t* dst) override;

  std::future<std::unique_ptr<cudf::io::datasource::buffer>> host_read_async(size_t offset,
                                                                             size_t size) override;

  std::unique_ptr<cudf::io::datasource::buffer> device_read(size_t offset,
                                                            size_t size,
                                                            cudf_stream_type stream) override;

  size_t device_read(size_t offset, size_t size, uint8_t* dst, cudf_stream_type stream) override;

  std::future<size_t> device_read_async(size_t offset,
                                        size_t size,
                                        uint8_t* dst,
                                        cudf_stream_type stream) override;

 private:
  std::shared_ptr<io::datasource> _source;
};

/// Convert cudf byte ranges to the io core's cudf-free @c byte_range, e.g. to
/// pass ranges held as @c cudf::io::text::byte_range_info to
/// @c datasource::fadvise.
[[nodiscard]] std::vector<byte_range> to_byte_ranges(
  std::span<const cudf::io::text::byte_range_info> ranges);

}  // namespace cucascade::io
