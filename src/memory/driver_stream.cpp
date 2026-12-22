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
#include <cucascade/memory/detail/pinned_host_pool_memory_resource_impl.hpp>

#include <rmm/error.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cudaTypedefs.h>

#include <atomic>
#include <cassert>
#include <source_location>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace cucascade {
namespace memory {
namespace detail {

namespace {

template <typename Function>
  requires(std::is_pointer_v<Function> && std::is_function_v<std::remove_pointer_t<Function>>)
[[nodiscard]] Function driver_function(std::string_view component,
                                       char const* name,
                                       unsigned int cuda_version)
{
  void* function{};
  cudaDriverEntryPointQueryResult result{};
  if (auto const status =
        cudaGetDriverEntryPointByVersion(name, &function, cuda_version, cudaEnableDefault, &result);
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

/// @c pinned_host_pool_memory_resource::private_stream and
/// @c pinned_host_slab_resource::private_stream initialize the real table during construction, so
/// `noexcept` deleters and @c context_scope never trigger first-time lookup unless a test
/// substituted its own table.
[[nodiscard]] driver_api const& driver(std::string_view component = "pinned_host_pool")
{
  if (auto const* substitute = api_for_testing.load(std::memory_order_acquire);
      substitute != nullptr) {
    return *substitute;
  }
  return loaded_driver_api(component);
}

struct driver_error_strings {
  char const* name{};
  char const* description{};
};

[[nodiscard]] bool lookup_error_strings(CUresult status, driver_error_strings& out) noexcept
{
  return driver().get_error_name(status, &out.name) == CUDA_SUCCESS &&
         driver().get_error_string(status, &out.description) == CUDA_SUCCESS;
}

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
    .get_error_name = driver_function<PFN_cuGetErrorName_v6000>(component, "cuGetErrorName", 6000),
    .get_error_string =
      driver_function<PFN_cuGetErrorString_v6000>(component, "cuGetErrorString", 6000),
    .get_device = driver_function<PFN_cuDeviceGet_v2000>(component, "cuDeviceGet", 2000),
    .retain_primary_context = driver_function<PFN_cuDevicePrimaryCtxRetain_v7000>(
      component, "cuDevicePrimaryCtxRetain", 7000),
    .release_primary_context = driver_function<PFN_cuDevicePrimaryCtxRelease_v11000>(
      component, "cuDevicePrimaryCtxRelease", 11000),
    .push_current_context =
      driver_function<PFN_cuCtxPushCurrent_v4000>(component, "cuCtxPushCurrent", 4000),
    .pop_current_context =
      driver_function<PFN_cuCtxPopCurrent_v4000>(component, "cuCtxPopCurrent", 4000),
    .create_stream = driver_function<PFN_cuStreamCreate_v2000>(component, "cuStreamCreate", 2000),
    .destroy_stream =
      driver_function<PFN_cuStreamDestroy_v4000>(component, "cuStreamDestroy", 4000)};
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
                              std::string_view context)
{
  (void)cudaGetLastError();
  auto const message = failure_message(component, context, describe(status));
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
