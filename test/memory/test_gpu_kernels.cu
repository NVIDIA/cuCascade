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

#include "test_gpu_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

__global__ void gpu_memory_work_kernel(uint32_t* data, size_t num_elements, uint64_t* result)
{
  int idx    = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;

  // Each thread processes multiple elements
  uint64_t local_sum = 0;

  for (size_t i = idx; i < num_elements; i += stride) {
    // Write a pattern to memory
    data[i] = static_cast<uint32_t>(i ^ 0xDEADBEEF ^ threadIdx.x);

    // Read back and accumulate (prevents optimization)
    local_sum += data[i];

    // Do some additional computation to simulate real work
    if (data[i] % 2 == 0) {
      data[i] = data[i] ^ 0xCAFEBABE;
    } else {
      data[i] = data[i] + threadIdx.x;
    }

    local_sum += data[i];
  }

  // Use atomics to accumulate results from all threads
  atomicAdd(reinterpret_cast<unsigned long long*>(result),
            static_cast<unsigned long long>(local_sum));
}

__global__ void gpu_memory_verification_kernel(uint32_t* data,
                                               size_t num_elements,
                                               uint64_t* checksum)
{
  int idx    = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;

  uint64_t local_checksum = 0;

  for (size_t i = idx; i < num_elements; i += stride) {
    // Verify the data has been modified and compute checksum
    local_checksum += data[i];

    // Additional verification work
    uint32_t expected_pattern =
      static_cast<uint32_t>(i ^ 0xDEADBEEF ^ (i % 32));  // threadIdx.x would be up to 31
    if ((data[i] % 2 == 0 && (data[i] & 0xCAFEBABE) != 0) ||
        (data[i] % 2 == 1 && data[i] > expected_pattern)) {
      // Data appears to have been processed correctly
      local_checksum += 1;
    }
  }

  atomicAdd(reinterpret_cast<unsigned long long*>(checksum),
            static_cast<unsigned long long>(local_checksum));
}

namespace {

__global__ void copy_peer_bytes_kernel(unsigned char* destination,
                                       unsigned char const* source,
                                       std::size_t bytes)
{
  for (std::size_t index = threadIdx.x; index < bytes; index += blockDim.x) {
    destination[index] = source[index];
  }
}

__global__ void increment_bytes_kernel(unsigned char* data, std::size_t bytes)
{
  auto const stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < bytes;
       index += stride) {
    data[index] = static_cast<unsigned char>(data[index] + 1);
  }
}

// Use the intrinsic nanosecond timer (%globaltimer) for the timeout; clock64() varies across SMs as
// it counts SM clock cycles.
__device__ unsigned long long global_timer_ns()
{
  unsigned long long time = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time));
  return time;
}

__global__ void spin_until_released_kernel(int const volatile* release,
                                           unsigned long long timeout_ns)
{
  auto const start = global_timer_ns();
  while (*release == 0 && global_timer_ns() - start < timeout_ns) {}
}

}  // namespace

extern "C" {

cudaError_t spin_until_released(int const* release,
                                unsigned long long timeout_ns,
                                cudaStream_t stream)
{
  spin_until_released_kernel<<<1, 1, 0, stream>>>(release, timeout_ns);
  return cudaGetLastError();
}

cudaError_t increment_bytes(void* data, std::size_t bytes, cudaStream_t stream)
{
  constexpr unsigned int block_size = 256;
  constexpr std::size_t max_blocks  = 1024;
  auto const blocks =
    static_cast<unsigned int>(std::min(max_blocks, (bytes + block_size - 1) / block_size));
  if (blocks == 0) { return cudaSuccess; }
  increment_bytes_kernel<<<blocks, block_size, 0, stream>>>(static_cast<unsigned char*>(data),
                                                            bytes);
  return cudaGetLastError();
}

cudaError_t copy_peer_bytes(void* destination,
                            void const* source,
                            std::size_t bytes,
                            cudaStream_t stream)
{
  copy_peer_bytes_kernel<<<1, 256, 0, stream>>>(
    static_cast<unsigned char*>(destination), static_cast<unsigned char const*>(source), bytes);
  return cudaGetLastError();
}

cudaError_t performGpuMemoryWork(void* gpu_ptr, size_t size_bytes, uint64_t* result_checksum)
{
  if (!gpu_ptr || size_bytes == 0 || !result_checksum) { return cudaErrorInvalidValue; }

  // Calculate number of elements
  size_t num_elements = size_bytes / sizeof(uint32_t);
  if (num_elements == 0) { return cudaErrorInvalidValue; }

  uint32_t* data = static_cast<uint32_t*>(gpu_ptr);

  // Allocate GPU memory for result
  uint64_t* d_result;
  cudaError_t err = cudaMalloc(&d_result, sizeof(uint64_t));
  if (err != cudaSuccess) { return err; }

  // Initialize result to 0
  err = cudaMemset(d_result, 0, sizeof(uint64_t));
  if (err != cudaSuccess) {
    cudaFree(d_result);
    return err;
  }

  // Calculate grid and block dimensions
  int block_size = 256;
  int num_blocks = std::min(static_cast<int>((num_elements + block_size - 1) / block_size), 65535);

  // Launch kernel to do memory work
  gpu_memory_work_kernel<<<num_blocks, block_size>>>(data, num_elements, d_result);

  // Check for kernel launch errors
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    cudaFree(d_result);
    return err;
  }

  // Wait for kernel to complete
  err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    cudaFree(d_result);
    return err;
  }

  // Copy result back to host
  err = cudaMemcpy(result_checksum, d_result, sizeof(uint64_t), cudaMemcpyDeviceToHost);

  // Clean up - check for error but don't overwrite previous error
  cudaError_t free_err = cudaFree(d_result);
  if (err == cudaSuccess) { err = free_err; }

  return err;
}

cudaError_t verifyGpuMemoryWork(void* gpu_ptr, size_t size_bytes, uint64_t* verification_checksum)
{
  if (!gpu_ptr || size_bytes == 0 || !verification_checksum) { return cudaErrorInvalidValue; }

  size_t num_elements = size_bytes / sizeof(uint32_t);
  if (num_elements == 0) { return cudaErrorInvalidValue; }

  uint32_t* data = static_cast<uint32_t*>(gpu_ptr);

  // Allocate GPU memory for checksum
  uint64_t* d_checksum;
  cudaError_t err = cudaMalloc(&d_checksum, sizeof(uint64_t));
  if (err != cudaSuccess) { return err; }

  // Initialize checksum to 0
  err = cudaMemset(d_checksum, 0, sizeof(uint64_t));
  if (err != cudaSuccess) {
    cudaFree(d_checksum);
    return err;
  }

  // Calculate grid and block dimensions
  int block_size = 256;
  int num_blocks = std::min(static_cast<int>((num_elements + block_size - 1) / block_size), 65535);

  // Launch verification kernel
  gpu_memory_verification_kernel<<<num_blocks, block_size>>>(data, num_elements, d_checksum);

  // Check for kernel launch errors
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    cudaFree(d_checksum);
    return err;
  }

  // Wait for kernel to complete
  err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    cudaFree(d_checksum);
    return err;
  }

  // Copy result back to host
  err = cudaMemcpy(verification_checksum, d_checksum, sizeof(uint64_t), cudaMemcpyDeviceToHost);

  // Clean up - check for error but don't overwrite previous error
  cudaError_t free_err = cudaFree(d_checksum);
  if (err == cudaSuccess) { err = free_err; }

  return err;
}

}  // extern "C"
