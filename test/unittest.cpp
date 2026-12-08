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

#include <rmm/cuda_device.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>
#include <rmm/version_config.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <optional>
#include <utility>

namespace {

using current_device_resource_handle = cuda::mr::any_resource<cuda::mr::device_accessible>;

current_device_resource_handle replace_current_device_resource(std::size_t initial_bytes,
                                                               std::size_t max_bytes)
{
  rmm::mr::cuda_async_memory_resource resource{initial_bytes, max_bytes};
  return rmm::mr::set_current_device_resource(
    cuda::mr::any_resource<cuda::mr::device_accessible>{std::move(resource)});
}

void restore_current_device_resource(current_device_resource_handle previous)
{
  rmm::mr::set_current_device_resource(std::move(previous));
}

class test_gpu_pool {
 public:
  test_gpu_pool()
  {
    // "0" disables the pool before any CUDA call, so a child process can start without a context.
    auto const configured_bytes = read_configured_pool_bytes();
    if (configured_bytes == 0) { return; }

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) { return; }

    auto [free_bytes, total_bytes] = rmm::available_device_memory();
    if (total_bytes == 0) { return; }

    auto const default_bytes =
      std::min(default_max_bytes, static_cast<std::size_t>(static_cast<double>(total_bytes) * 0.9));
    auto const max_bytes =
      configured_bytes.has_value() ? std::min(*configured_bytes, default_bytes) : default_bytes;
    if (max_bytes == 0) { return; }

    auto initial_bytes = default_initial_bytes;
    if (initial_bytes > max_bytes) { initial_bytes = max_bytes; }

    previous_.emplace(replace_current_device_resource(initial_bytes, max_bytes));
  }

  ~test_gpu_pool()
  {
    if (previous_.has_value()) { restore_current_device_resource(std::move(*previous_)); }
  }

 private:
  static std::optional<std::size_t> read_configured_pool_bytes()
  {
    const char* env = std::getenv("CUCASCADE_TEST_GPU_POOL_BYTES");
    if (env == nullptr || *env == '\0') { return std::nullopt; }
    char* end = nullptr;
    auto val  = std::strtoull(env, &end, 10);
    if (end == env) { return std::nullopt; }
    return static_cast<std::size_t>(val);
  }

  static constexpr std::size_t default_initial_bytes = 2ULL * 1024 * 1024 * 1024;
  static constexpr std::size_t default_max_bytes     = 10ULL * 1024 * 1024 * 1024;

  std::optional<current_device_resource_handle> previous_;
};

test_gpu_pool global_pool;

}  // namespace

namespace {
struct device_sync_listener : Catch::EventListenerBase {
  using Catch::EventListenerBase::EventListenerBase;

  void testCaseEnded(Catch::TestCaseStats const&) override { cudaDeviceSynchronize(); }
};
}  // namespace

CATCH_REGISTER_LISTENER(device_sync_listener)

int main(int argc, char* argv[])
{
  // Run tests
  int code = Catch::Session().run(argc, argv);
  std::fflush(stdout);
  std::fflush(stderr);
  return code;
}
