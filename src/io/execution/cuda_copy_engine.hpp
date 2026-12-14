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

#include <cucascade/io/execution/copy.hpp>

#include <cuda_runtime_api.h>

#include <memory>

/// @file cuda_copy_engine.hpp
/// @brief The CUDA seam of the device copy engine (src-private).

namespace cucascade::io::detail {

/// Queue the segments of @p plan on @p stream as one batch.
[[nodiscard]] cudaError_t enqueue_copy_plan(copy_plan const& plan, cudaStream_t stream);

/// Create an event without timing, as the engine's completion events are.
[[nodiscard]] cudaError_t create_copy_event(cudaEvent_t* event);

/**
 * @brief The CUDA calls the copy engine makes.
 *
 * Tests substitute this to drive retirement, error and teardown paths without a GPU.  A
 * substitute keeps CUDA's meaning of every status: an event or stream query answers
 * @c cudaSuccess once the work is done and @c cudaErrorNotReady while it may still run.
 */
struct copy_cuda_api {
  cudaError_t (*get_device)(int*)                               = &cudaGetDevice;
  cudaError_t (*set_device)(int)                                = &cudaSetDevice;
  cudaError_t (*event_create)(cudaEvent_t*)                     = &create_copy_event;
  cudaError_t (*event_destroy)(cudaEvent_t)                     = &cudaEventDestroy;
  cudaError_t (*event_record)(cudaEvent_t, cudaStream_t)        = &cudaEventRecord;
  cudaError_t (*event_query)(cudaEvent_t)                       = &cudaEventQuery;
  cudaError_t (*stream_query)(cudaStream_t)                     = &cudaStreamQuery;
  cudaError_t (*enqueue)(copy_plan const&, cudaStream_t stream) = &enqueue_copy_plan;
  /// Clears the calling thread's sticky error after a failed call.
  cudaError_t (*clear_error)() = &cudaGetLastError;
};

/// @ref make_cuda_copy_engine over @p api.
[[nodiscard]] std::shared_ptr<copy_engine> make_cuda_copy_engine(cuda_copy_options options,
                                                                 copy_cuda_api api);

}  // namespace cucascade::io::detail
