/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Performs memory work on GPU memory using CUDA kernels.
 *
 * This function launches CUDA kernels to write patterns to GPU memory,
 * read the data back, and compute a checksum. This ensures actual work
 * is performed on the GPU memory and prevents compiler optimizations.
 *
 * @param gpu_ptr Pointer to GPU memory (must be device memory)
 * @param size_bytes Size of the memory region in bytes
 * @param result_checksum Output parameter for the computed checksum
 * @return cudaError_t indicating success or failure
 */
cudaError_t performGpuMemoryWork(void* gpu_ptr, size_t size_bytes, uint64_t* result_checksum);

/**
 * @brief Verifies that GPU memory work was performed correctly.
 *
 * This function launches kernels to verify the memory contains the expected
 * patterns and computes a verification checksum.
 *
 * @param gpu_ptr Pointer to GPU memory (must be device memory)
 * @param size_bytes Size of the memory region in bytes
 * @param verification_checksum Output parameter for the verification checksum
 * @return cudaError_t indicating success or failure
 */
cudaError_t verifyGpuMemoryWork(void* gpu_ptr, size_t size_bytes, uint64_t* verification_checksum);

/**
 * @brief Copy bytes with GPU loads and stores, including pointers into a peer GPU's memory pool
 *
 * @return The kernel launch error
 */
cudaError_t copy_peer_bytes(void* destination,
                            void const* source,
                            std::size_t bytes,
                            cudaStream_t stream);

/**
 * @brief Adds one (modulo 256) to each of @p bytes bytes at @p data with GPU loads and stores
 *
 * @p data may be host-pinned memory, such as memory from `pinned_host_pool_memory_resource`, as
 * long as the device that owns @p stream can access it.
 *
 * @return The kernel launch error
 */
cudaError_t increment_bytes(void* data, std::size_t bytes, cudaStream_t stream);

/**
 * @brief Launch one thread that spins until @p release is nonzero or @p timeout_ns elapses
 *
 * @p release must be host memory mapped into the device address space, so that the host can end the
 * kernel early by writing to it.
 *
 * @return The kernel launch error
 */
cudaError_t spin_until_released(int const* release,
                                unsigned long long timeout_ns,
                                cudaStream_t stream);

#ifdef __cplusplus
}
#endif
