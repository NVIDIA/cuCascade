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

#include "driver_stream.hpp"

#include <cucascade/error.hpp>
#include <cucascade/memory/detail/private_stream.hpp>

#include <rmm/error.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cudaTypedefs.h>

#include <atomic>
#include <cassert>
#include <source_location>
#include <string>
#include <string_view>
#include <utility>

namespace cucascade {
namespace memory {
namespace detail {

namespace {

/**
 * @brief Looks up a CUDA 12.0+ driver entry point by symbol name via the CUDA runtime.
 *
 * @tparam Function Function-pointer type matching the requested CUDA driver symbol.
 * @param component Component prefix used in diagnostic messages on lookup failure.
 * @param name Null-terminated CUDA driver symbol name (for example, @c "cuCtxPushCurrent").
 * @return Resolved driver entry point cast to @p Function.
 * @throw cucascade::cuda_error if the entry-point query fails or the symbol is unavailable.
 */
template <typename Function>
[[nodiscard]] Function driver_function(std::string_view component, char const* name)
{
  void* function{};
  cudaDriverEntryPointQueryResult result{};
  if (auto const status =
        cudaGetDriverEntryPointByVersion(name, &function, 12000, cudaEnableDefault, &result);
      status != cudaSuccess) {
    throw_cuda_error(component, status, std::string{"lookup of driver function "} + name);
  }
  if (result != cudaDriverEntryPointSuccess || function == nullptr) {
    throw cucascade::cuda_error{
      failure_message(component, std::string{"lookup of driver function "} + name, "not found")};
  }
  return reinterpret_cast<Function>(function);
}

std::atomic<driver_api const*> api_for_testing{nullptr};

/**
 * @brief Returns the active CUDA driver entry-point table (test substitute if installed, otherwise
 * the lazily initialized real table).
 *
 * @c detail::private_stream (constructed by @c pinned_host_pool_memory_resource and @c
 * pinned_host_slab_resource) initializes the real table during construction, so @c noexcept
 * deleters and @c context_scope never trigger first-time lookup unless a test substituted its own
 * table.
 *
 * @param component Component prefix used in diagnostic messages if first-time lookup fails.
 * @return Active @c driver_api table.
 * @throw cucascade::cuda_error if first-time driver entry-point lookup fails.
 */
[[nodiscard]] driver_api const& driver(std::string_view component = "driver_stream")
{
  if (auto const* substitute = api_for_testing.load(std::memory_order_acquire);
      substitute != nullptr) {
    return *substitute;
  }
  return loaded_driver_api(component);
}

/**
 * @brief Pair of CUDA driver error name and description strings populated by @c
 * lookup_error_strings.
 */
struct driver_error_strings {
  char const* name{};  ///< Symbolic CUDA driver error name (e.g., @c "CUDA_ERROR_INVALID_VALUE")
  char const* description{};  ///< Human-readable CUDA driver error description
};

/**
 * @brief Resolves the symbolic name and description for a CUDA driver @p status.
 *
 * @param status CUDA driver status code to look up.
 * @param[out] out Output struct populated with error name and description on success.
 * @return @c true if both @c cuGetErrorName and @c cuGetErrorString succeeded.
 */
[[nodiscard]] bool lookup_error_strings(CUresult status, driver_error_strings& out) noexcept
{
  return driver().get_error_name(status, &out.name) == CUDA_SUCCESS &&
         driver().get_error_string(status, &out.description) == CUDA_SUCCESS;
}

/**
 * @brief Retains one reference to the primary CUDA context of @p device.
 *
 * @param device Visible CUDA device id.
 * @param component Component prefix used in diagnostic messages if lookup or retention fails.
 * @return RAII @c primary_context_handle owning the retained primary context.
 * @throw cucascade::cuda_error if device lookup or primary-context retention fails.
 */
[[nodiscard]] primary_context_handle retain_primary_context(int device, std::string_view component)
{
  auto const& api = driver(component);
  CUdevice handle{};
  if (auto const status = api.get_device(&handle, device); status != CUDA_SUCCESS) {
    throw_cuda_error(
      component, status, "device lookup for private stream on device " + std::to_string(device));
  }
  CUcontext context{};
  if (auto const status = api.retain_primary_context(&context, handle); status != CUDA_SUCCESS) {
    throw_cuda_error(
      component, status, "primary context retention on device " + std::to_string(device));
  }
  return primary_context_handle{context, primary_context_deleter{handle}};
}

/**
 * @brief Creates one non-blocking CUDA stream inside @p context without altering the calling
 * thread's active context.
 *
 * @param context Retained primary CUDA context in which to create the stream.
 * @param device CUDA device id associated with @p context (for diagnostic messages).
 * @param component Component prefix used in diagnostic messages on failure.
 * @return RAII @c stream_handle owning the created non-blocking stream.
 * @throw cucascade::cuda_error if context switching, stream creation, or context restoration fails.
 */
[[nodiscard]] stream_handle make_private_stream(CUcontext context,
                                                int device,
                                                std::string_view component)
{
  auto const operation = "private stream creation on device " + std::to_string(device);
  return in_context(context, component, operation, [&]() -> stream_handle {
    CUstream stream{};
    if (auto const status = driver(component).create_stream(&stream, CU_STREAM_NON_BLOCKING);
        status != CUDA_SUCCESS) {
      throw_cuda_error(component, status, operation);
    }
    return stream_handle{stream};
  });
}

}  // namespace

driver_api const& loaded_driver_api(std::string_view component)
{
  static driver_api const api{
    .get_error_name   = driver_function<PFN_cuGetErrorName_v6000>(component, "cuGetErrorName"),
    .get_error_string = driver_function<PFN_cuGetErrorString_v6000>(component, "cuGetErrorString"),
    .get_device       = driver_function<PFN_cuDeviceGet_v2000>(component, "cuDeviceGet"),
    .retain_primary_context =
      driver_function<PFN_cuDevicePrimaryCtxRetain_v7000>(component, "cuDevicePrimaryCtxRetain"),
    .release_primary_context =
      driver_function<PFN_cuDevicePrimaryCtxRelease_v11000>(component, "cuDevicePrimaryCtxRelease"),
    .push_current_context =
      driver_function<PFN_cuCtxPushCurrent_v4000>(component, "cuCtxPushCurrent"),
    .pop_current_context = driver_function<PFN_cuCtxPopCurrent_v4000>(component, "cuCtxPopCurrent"),
    .create_stream       = driver_function<PFN_cuStreamCreate_v2000>(component, "cuStreamCreate"),
    .destroy_stream = driver_function<PFN_cuStreamDestroy_v4000>(component, "cuStreamDestroy")};
  return api;
}

void set_driver_api_for_testing(driver_api const* api) noexcept
{
  api_for_testing.store(api, std::memory_order_release);
}

std::string failure_message(std::string_view component,
                            std::string_view context,
                            std::string_view detail)
{
  std::string message{component};
  message.append(": ").append(context).append(" failed: ").append(detail);
  return message;
}

std::string describe(cudaError_t status)
{
  std::string description{cudaGetErrorName(status)};
  description.append(": ").append(cudaGetErrorString(status));
  return description;
}

std::string describe(CUresult status)
{
  driver_error_strings strings;
  if (!lookup_error_strings(status, strings)) {
    return "unknown CUDA driver status " + std::to_string(static_cast<int>(status));
  }
  return std::string{strings.name}.append(": ").append(strings.description);
}

void throw_cuda_error(std::string_view component, cudaError_t status, std::string_view context)
{
  (void)cudaGetLastError();
  throw cucascade::cuda_error{failure_message(component, context, describe(status))};
}

void throw_cuda_error(std::string_view component, CUresult status, std::string_view context)
{
  throw cucascade::cuda_error{failure_message(component, context, describe(status))};
}

void throw_allocation_failure(std::string_view component,
                              cudaError_t status,
                              std::string_view allocation_kind,
                              std::size_t bytes)
{
  (void)cudaGetLastError();
  auto const message =
    failure_message(component,
                    std::string{allocation_kind} + " of " + std::to_string(bytes) + " bytes",
                    describe(status));
  if (status == cudaErrorMemoryAllocation) { throw rmm::out_of_memory{message}; }
  throw rmm::bad_alloc{message};
}

void report_failure(cudaError_t status, std::source_location const& location) noexcept
{
  if (status == cudaSuccess) { return; }
  (void)cudaGetLastError();
  ::cucascade::log::detail::report_cuda_error(
    cudaGetErrorName(status), cudaGetErrorString(status), location);
  assert(status == cudaSuccess);
}

void report_failure(CUresult status, std::source_location const& location) noexcept
{
  if (status == CUDA_SUCCESS) { return; }
  driver_error_strings strings;
  if (!lookup_error_strings(status, strings)) {
    strings.name        = "unknown CUDA driver status";
    strings.description = "";
  }
  ::cucascade::log::detail::report_cuda_error(strings.name, strings.description, location);
  assert(status == CUDA_SUCCESS);
}

context_scope::context_scope(CUcontext context) noexcept
  : _context{context}, _status{driver().push_current_context(_context)}
{
}

context_scope::~context_scope() { report_failure(restore()); }

CUresult context_scope::restore() noexcept
{
  if (!std::exchange(_active, false)) { return CUDA_SUCCESS; }
  CUcontext popped{};
  auto const status = driver().pop_current_context(&popped);
  assert(status != CUDA_SUCCESS || popped == _context);
  return status;
}

void primary_context_deleter::operator()([[maybe_unused]] CUcontext context) const noexcept
{
  report_failure(driver().release_primary_context(_device));
}

void stream_deleter::operator()(cudaStream_t stream) const noexcept
{
  report_failure(driver().destroy_stream(stream));
}

private_stream::private_stream(int device, std::string_view component)
  : _context{retain_primary_context(device, component)},
    _stream{make_private_stream(_context.get(), device, component)}
{
}

}  // namespace detail
}  // namespace memory
}  // namespace cucascade
