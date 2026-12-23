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
 * @brief Dynamically resolved CUDA driver entry points shared by @c detail::private_stream (in @c
 * pinned_host_pool_memory_resource and @c pinned_host_slab_resource) and @c context_scope.
 *
 * Resolving these entry points lazily via @c cudaGetDriverEntryPointByVersion avoids adding a
 * link-time dependency on @c libcuda while allowing internal context-scoped stream operations.
 */
struct driver_api {
  PFN_cuGetErrorName_v6000 get_error_name;      ///< @c cuGetErrorName entry point
  PFN_cuGetErrorString_v6000 get_error_string;  ///< @c cuGetErrorString entry point
  PFN_cuDeviceGet_v2000 get_device;             ///< @c cuDeviceGet entry point
  PFN_cuDevicePrimaryCtxRetain_v7000
    retain_primary_context;  ///< @c cuDevicePrimaryCtxRetain entry point
  PFN_cuDevicePrimaryCtxRelease_v11000
    release_primary_context;                        ///< @c cuDevicePrimaryCtxRelease entry point
  PFN_cuCtxPushCurrent_v4000 push_current_context;  ///< @c cuCtxPushCurrent entry point
  PFN_cuCtxPopCurrent_v4000 pop_current_context;    ///< @c cuCtxPopCurrent entry point
  PFN_cuStreamCreate_v2000 create_stream;           ///< @c cuStreamCreate entry point
  PFN_cuStreamDestroy_v4000 destroy_stream;         ///< @c cuStreamDestroy entry point
};

/**
 * @brief Resolves (on first call) and returns the process-wide CUDA driver function table.
 *
 * @param component Component prefix used in diagnostic messages if driver entry-point lookup fails.
 * @return Immutable reference to the resolved @c driver_api function table.
 * @throw cucascade::cuda_error if any required CUDA driver entry point cannot be resolved.
 */
[[nodiscard]] driver_api const& loaded_driver_api(std::string_view component);

/**
 * @brief Substitutes @p api for the CUDA driver table in tests, or restores the real table when @p
 * api is @c nullptr.
 *
 * @param api Pointer to a test-owned @c driver_api table that outlives its active installation, or
 * @c nullptr to restore the real dynamically resolved table.
 */
void set_driver_api_for_testing(driver_api const* api) noexcept;

/**
 * @brief Builds a component-prefixed CUDA failure message of the form
 * "@p component: @p context failed: @p detail".
 *
 * @param component Component prefix identifying the failing module.
 * @param context Description of the operation that failed.
 * @param detail Formatted error status name and description.
 * @return Formatted failure message.
 */
[[nodiscard]] std::string failure_message(std::string_view component,
                                          std::string_view context,
                                          std::string_view detail);

/**
 * @brief Formats a CUDA runtime status as "<status name>: <status description>".
 *
 * @param status CUDA runtime error status code to describe.
 * @return Formatted CUDA runtime error description.
 */
[[nodiscard]] std::string describe(cudaError_t status);

/**
 * @brief Formats a CUDA driver status as "<status name>: <status description>".
 *
 * @param status CUDA driver error status code to describe.
 * @return Formatted CUDA driver error description.
 */
[[nodiscard]] std::string describe(CUresult status);

/**
 * @brief Clears @p status from the calling thread's sticky CUDA error and throws @c
 * cucascade::cuda_error.
 *
 * @param component Component prefix identifying the failing module.
 * @param status Failed CUDA runtime status code.
 * @param context Description of the operation that failed.
 * @throw cucascade::cuda_error Always thrown with a message built via @c failure_message.
 */
[[noreturn]] void throw_cuda_error(std::string_view component,
                                   cudaError_t status,
                                   std::string_view context);

/**
 * @brief Throws @c cucascade::cuda_error describing a failed CUDA driver @p status.
 *
 * @param component Component prefix identifying the failing module.
 * @param status Failed CUDA driver status code.
 * @param context Description of the operation that failed.
 * @throw cucascade::cuda_error Always thrown with a message built via @c failure_message.
 */
[[noreturn]] void throw_cuda_error(std::string_view component,
                                   CUresult status,
                                   std::string_view context);

/**
 * @brief Clears @p status from the calling thread's sticky CUDA error before formatting any
 * diagnostic strings, and throws @c rmm::out_of_memory on @c cudaErrorMemoryAllocation or @c
 * rmm::bad_alloc otherwise.
 *
 * @param component Component prefix identifying the failing module.
 * @param status Failed CUDA runtime status code.
 * @param allocation_kind Short label for the failed allocation (for example, @c "allocation" or
 * @c "chunk allocation").
 * @param bytes Byte count of the failed allocation request.
 * @throw rmm::out_of_memory if @p status equals @c cudaErrorMemoryAllocation.
 * @throw rmm::bad_alloc for any other non-success @p status.
 */
[[noreturn]] void throw_allocation_failure(std::string_view component,
                                           cudaError_t status,
                                           std::string_view allocation_kind,
                                           std::size_t bytes);

/**
 * @brief Logs a failed CUDA runtime @p status from a @c noexcept path, clears the sticky error, and
 * asserts in debug builds.
 *
 * Does nothing when @p status equals @c cudaSuccess.
 *
 * @param status CUDA runtime status code to check and report.
 * @param location Source location recorded in the diagnostic log entry.
 */
void report_failure(
  cudaError_t status,
  std::source_location const& location = std::source_location::current()) noexcept;

/**
 * @brief Logs a failed CUDA driver @p status from a @c noexcept path and asserts in debug builds.
 *
 * Does nothing when @p status equals @c CUDA_SUCCESS.
 *
 * @param status CUDA driver status code to check and report.
 * @param location Source location recorded in the diagnostic log entry.
 */
void report_failure(
  CUresult status, std::source_location const& location = std::source_location::current()) noexcept;

/**
 * @brief RAII guard that pushes a CUDA context onto the calling thread's context stack for the
 * scope's lifetime, restoring the prior context (or lack of one) on destruction.
 */
class context_scope {
 public:
  /**
   * @brief Pushes @p context onto the calling thread's CUDA context stack and records the result.
   *
   * @param context CUDA context to make current on the calling thread.
   */
  explicit context_scope(CUcontext context) noexcept;

  /**
   * @brief Pops the pushed context if @c restore() has not already been called, reporting any
   * driver error via @c report_failure.
   */
  ~context_scope();

  context_scope(context_scope const&)            = delete;
  context_scope& operator=(context_scope const&) = delete;
  context_scope(context_scope&&)                 = delete;
  context_scope& operator=(context_scope&&)      = delete;

  /**
   * @brief Returns the status of pushing the context; when non-success, the thread's context stack
   * was left unchanged.
   *
   * @return Driver status returned by @c cuCtxPushCurrent.
   */
  [[nodiscard]] CUresult status() const noexcept { return _status; }

  /**
   * @brief Pops the pushed context at most once so a caller can inspect restoration explicitly.
   *
   * @return @c CUDA_SUCCESS if already restored or push failed, otherwise the status returned by @c
   * cuCtxPopCurrent.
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
 *
 * @tparam Fn Nullary invocable type executed while @p context is current.
 * @param context CUDA context to push before invoking @p fn.
 * @param component Component prefix used in diagnostic messages if context push or pop fails.
 * @param operation Description of the guarded operation included in context-error messages.
 * @param fn Callable to invoke inside @p context.
 * @return Result returned by @p fn (or @c void if @p fn returns @c void).
 * @throw cucascade::cuda_error if pushing or restoring @p context fails.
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
