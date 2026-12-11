/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cudaTypedefs.h>

#include <stdexcept>
#include <string>
#include <type_traits>

namespace cucascade::test {

/// Number of visible CUDA devices; a runtime that cannot enumerate any
/// (cudaErrorNoDevice, no driver) counts as zero so callers can SKIP.
inline int cuda_device_count()
{
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) { return 0; }
  return count;
}

/**
 * @brief Resolves the CUDA driver entry point @p name for ABI version @p cuda_version through the
 * runtime without a `libcuda` link dependency.
 *
 * Pass the exact CUDA version matching the @c PFN_*_vXXXX typedef used for @p Function (for
 * example, `4000` for @c PFN_cuCtxGetCurrent_v4000) so the returned symbol's ABI stays pinned to @p
 * Function across toolkit and driver versions.
 *
 * @tparam Function Function-pointer typedef matching the ABI of @p name at @p cuda_version.
 * @param name Unversioned CUDA driver API symbol name (for example, `"cuCtxGetCurrent"`).
 * @param cuda_version CUDA ABI version encoded as `1000 * major + 10 * minor` (for example, `4000`
 * for CUDA 4.0).
 * @return Resolved function pointer cast to @p Function.
 * @throws std::runtime_error if @p name is unavailable for @p cuda_version.
 */
template <typename Function>
  requires(std::is_pointer_v<Function> && std::is_function_v<std::remove_pointer_t<Function>>)
[[nodiscard]] inline Function cuda_driver_function(char const* name, unsigned int cuda_version)
{
  void* function{};
  cudaDriverEntryPointQueryResult result{};
  auto const status =
    cudaGetDriverEntryPointByVersion(name, &function, cuda_version, cudaEnableDefault, &result);
  if (status != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error{std::string{name} + " (CUDA " + std::to_string(cuda_version) +
                             ") lookup failed: " + cudaGetErrorString(status)};
  }
  if (result != cudaDriverEntryPointSuccess || function == nullptr) {
    throw std::runtime_error{std::string{name} + " (CUDA " + std::to_string(cuda_version) +
                             ") is not available"};
  }
  return reinterpret_cast<Function>(function);
}

/**
 * @brief Returns the calling thread's current CUDA context, or @c nullptr if none is bound.
 *
 * @return Active @c CUcontext for the calling thread, or @c nullptr.
 * @throws std::runtime_error if @c cuCtxGetCurrent cannot be resolved or fails.
 */
[[nodiscard]] inline CUcontext current_cuda_context()
{
  static auto const get_current =
    cuda_driver_function<PFN_cuCtxGetCurrent_v4000>("cuCtxGetCurrent", 4000);
  CUcontext context{};
  if (get_current(&context) != CUDA_SUCCESS) { throw std::runtime_error{"cuCtxGetCurrent failed"}; }
  return context;
}

}  // namespace cucascade::test
