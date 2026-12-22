/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../src/cudf/cudf_compat.hpp"

#include <cucascade/error.hpp>

#include <rmm/mr/per_device_resource.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

namespace cucascade::test {

/// Upload column data; the source must remain alive until the stream completes.
inline cudf_compat::data_buffer copy_column_data(
  void const* source,
  std::size_t bytes,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr = rmm::mr::get_current_device_resource_ref())
{
  auto buffer = cudf_compat::make_data_buffer(bytes, stream, mr);
  if (bytes != 0) {
    CUCASCADE_CUDA_TRY(
      cudaMemcpyAsync(buffer.data(), source, bytes, cudaMemcpyHostToDevice, stream.get()));
  }
  return buffer;
}

}  // namespace cucascade::test
