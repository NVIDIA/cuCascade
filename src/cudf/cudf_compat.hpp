/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <cudf/column/column.hpp>
#include <cudf/null_mask.hpp>

#include <rmm/aligned.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/std/execution>

#include <cstddef>
#include <type_traits>
#include <utility>

/**
 * @brief Compatibility helpers for cuDF owning column buffers.
 *
 * Null masks are `cuda::device_buffer<cudf::bitmask_type>`. Column data buffers moved
 * from `rmm::device_buffer` to `cuda::device_buffer<std::byte>` after cudf 26.12, so
 * their type is detected from the installed cuDF.
 *
 * TODO(https://github.com/rapidsai/build-planning/issues/321): retire these helpers
 * once all supported cuDF versions use CUDA buffers for column data.
 */
namespace cucascade::cudf_compat {
using null_mask_buffer = ::cuda::device_buffer<cudf::bitmask_type>;
/// Owning column data buffer of the installed cuDF.
using data_buffer = typename decltype(cudf::column::contents::data)::element_type;

/** @brief Allocate column data in bytes, preserving RMM's alignment guarantee. */
template <typename Buffer = data_buffer>
[[nodiscard]] Buffer make_data_buffer(std::size_t bytes,
                                      ::cuda::stream_ref stream,
                                      rmm::device_async_resource_ref mr)
{
  if constexpr (std::is_same_v<Buffer, rmm::device_buffer>) {
    return Buffer(bytes, stream, mr);
  } else {
    return Buffer(
      stream,
      mr,
      bytes,
      ::cuda::no_init,
      ::cuda::std::execution::prop{::cuda::allocation_alignment, rmm::CUDA_ALLOCATION_ALIGNMENT});
  }
}

/** @brief Transfer character-buffer ownership without copying the allocation. */
template <typename Buffer>
[[nodiscard]] auto into_chars_buffer(Buffer buffer)
{
  if constexpr (std::is_same_v<Buffer, rmm::device_buffer>) {
    return buffer;
  } else {
    return std::move(buffer).template as_bytes<char>();
  }
}

/** @brief Return the null-mask allocation size in bytes. */
[[nodiscard]] inline std::size_t get_null_mask_size_bytes(null_mask_buffer const& mask) noexcept
{
  return mask.size() * sizeof(cudf::bitmask_type);
}
}  // namespace cucascade::cudf_compat
