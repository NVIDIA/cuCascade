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

#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cudaTypedefs.h>

#include <concepts>
#include <functional>
#include <source_location>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace cucascade {
namespace memory {
namespace detail {

/**
 * @brief Dynamically resolved CUDA driver entry points used by
 *   @c pinned_host_pool_memory_resource::private_stream,
 *   @c pinned_host_slab_resource::private_stream, and
 *   @c context_scope.
 */
struct driver_api {
  PFN_cuGetErrorName_v6000 get_error_name;
  PFN_cuGetErrorString_v6000 get_error_string;
  PFN_cuDeviceGet_v2000 get_device;
  PFN_cuDevicePrimaryCtxRetain_v7000 retain_primary_context;
  PFN_cuDevicePrimaryCtxRelease_v11000 release_primary_context;
  PFN_cuCtxPushCurrent_v4000 push_current_context;
  PFN_cuCtxPopCurrent_v4000 pop_current_context;
  PFN_cuStreamCreate_v2000 create_stream;
  PFN_cuStreamDestroy_v4000 destroy_stream;
};

/**
 * @brief Resolves (on first call) and returns the real CUDA driver function table.
 */
[[nodiscard]] driver_api const& loaded_driver_api(std::string_view component);

/**
 * @brief Substitutes @p api for the CUDA driver table in tests, or restores the real table when @p
 * api is `nullptr`.
 */
void set_driver_api_for_testing(driver_api const* api) noexcept;

/**
 * @brief Builds a component-prefixed CUDA failure message of the form "<component>: <context>
 * failed: <detail>".
 *
 * @param component The component that failed.
 * @param context The context of the failure.
 * @param detail The detail of the failure.
 * @return A string containing the failure message.
 */
[[nodiscard]] std::string failure_message(std::string_view component,
                                          std::string_view context,
                                          std::string_view detail);

/**
 * @brief Formats a CUDA runtime status as "<status name>: <status description>".
 */
[[nodiscard]] std::string describe(cudaError_t status);

/**
 * @brief Formats a CUDA driver status as "<status name>: <status description>".
 */
[[nodiscard]] std::string describe(CUresult status);

/**
 * @brief Clears @p status from the calling thread's sticky CUDA error and throws @c
 * cucascade::cuda_error.
 */
[[noreturn]] void throw_cuda_error(std::string_view component,
                                   cudaError_t status,
                                   std::string_view context);

/**
 * @brief Throws @c cucascade::cuda_error describing a failed CUDA driver @p status.
 */
[[noreturn]] void throw_cuda_error(std::string_view component,
                                   CUresult status,
                                   std::string_view context);

/**
 * @brief Clears @p status from the calling thread's sticky CUDA error and throws @c
 * rmm::out_of_memory on @c cudaErrorMemoryAllocation or @c rmm::bad_alloc otherwise.
 */
[[noreturn]] void throw_allocation_failure(std::string_view component,
                                           cudaError_t status,
                                           std::string_view context);

/**
 * @brief Logs a failed CUDA runtime @p status from a @c noexcept path, clears the sticky error, and
 * asserts in debug builds.
 */
void report_failure(
  cudaError_t status,
  std::source_location const& location = std::source_location::current()) noexcept;

/**
 * @brief Logs a failed CUDA driver @p status from a @c noexcept path and asserts in debug builds.
 */
void report_failure(
  CUresult status, std::source_location const& location = std::source_location::current()) noexcept;

/**
 * @brief Pushes a CUDA context onto the calling thread's context stack for the scope's lifetime,
 * restoring the prior context (or lack of one) on destruction.
 */
class context_scope {
 public:
  explicit context_scope(CUcontext context) noexcept;
  ~context_scope();

  context_scope(context_scope const&)            = delete;
  context_scope& operator=(context_scope const&) = delete;
  context_scope(context_scope&&)                 = delete;
  context_scope& operator=(context_scope&&)      = delete;

  /**
   * @brief Returns the status of pushing the context; when non-success, the thread's context stack
   * was left unchanged.
   */
  [[nodiscard]] CUresult status() const noexcept { return _status; }

  /**
   * @brief Pops the context at most once so a caller can check restoration explicitly.
   */
  [[nodiscard]] CUresult restore() noexcept;

 private:
  CUcontext const _context;
  CUresult const _status;
  bool _active{_status == CUDA_SUCCESS};
};

/**
 * @brief Invokes @p fn with @p context current on the calling thread, restoring the previous
 * context (or lack of one) and throwing @c cucascade::cuda_error if push or pop fails.
 */
template <std::invocable Fn>
decltype(auto) in_context(CUcontext context,
                          std::string_view component,
                          std::string_view operation,
                          Fn&& fn)
{
  context_scope scope{context};
  if (auto const status = scope.status(); status != CUDA_SUCCESS) {
    throw_cuda_error(component, status, "context switch before " + std::string{operation});
  }
  auto const restore = [&] {
    if (auto const status = scope.restore(); status != CUDA_SUCCESS) {
      throw_cuda_error(component, status, "context restore after " + std::string{operation});
    }
  };
  if constexpr (std::is_void_v<std::invoke_result_t<Fn>>) {
    std::invoke(std::forward<Fn>(fn));
    restore();
  } else {
    auto result = std::invoke(std::forward<Fn>(fn));
    restore();
    return result;
  }
}

}  // namespace detail
}  // namespace memory
}  // namespace cucascade
