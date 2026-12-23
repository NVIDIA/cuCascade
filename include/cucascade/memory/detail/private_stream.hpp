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

#include <cucascade/cuda/stream.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <memory>
#include <string_view>
#include <type_traits>

namespace cucascade {
namespace memory {
namespace detail {

/**
 * @brief Releases one retain of a CUDA device's primary context; failures are logged, never thrown.
 */
struct primary_context_deleter {
  CUdevice _device{};  ///< CUDA device handle whose primary context is released

  /**
   * @brief Releases one retain of the primary context for @c _device.
   *
   * @param context Retained primary context handle being released (unused by @c
   * cuDevicePrimaryCtxRelease).
   */
  void operator()(CUcontext context) const noexcept;
};

/**
 * @brief Sole RAII owner of one retain of a CUDA device's primary context.
 */
using primary_context_handle =
  std::unique_ptr<std::remove_pointer_t<CUcontext>, primary_context_deleter>;

/**
 * @brief Destroys a @c cudaStream_t; failures are logged, never thrown.
 */
struct stream_deleter {
  /**
   * @brief Destroys the CUDA stream @p stream via the dynamically resolved CUDA driver API.
   *
   * @param stream Non-null CUDA stream handle to destroy.
   */
  void operator()(cudaStream_t stream) const noexcept;
};

/**
 * @brief Sole RAII owner of one @c cudaStream_t.
 */
using stream_handle = std::unique_ptr<std::remove_pointer_t<cudaStream_t>, stream_deleter>;

/**
 * @brief Owns a private non-blocking CUDA stream together with one retain of the primary context of
 * the device it belongs to.
 *
 * Used by host-memory resources (such as @c pinned_host_pool_memory_resource and @c
 * pinned_host_slab_resource) for internal stream-ordered operations without disturbing the calling
 * thread's current device or CUDA context. Member declaration order ensures @c _stream is destroyed
 * before releasing @c _context.
 */
class private_stream {
 public:
  /**
   * @brief Retains the primary context of @p device and creates one non-blocking CUDA stream in
   * that context without modifying the calling thread's active context.
   *
   * @param device Visible CUDA device id whose primary context owns the private stream.
   * @param component Component prefix used in diagnostic messages if setup fails.
   * @throw cucascade::cuda_error if driver entry-point lookup, device lookup, primary-context
   * retention, context switching, or stream creation fails.
   */
  explicit private_stream(int device, std::string_view component);

  /**
   * @brief Returns the retained primary CUDA context associated with this stream.
   *
   * @return Retained @c CUcontext handle.
   */
  [[nodiscard]] CUcontext context() const noexcept { return _context.get(); }

  /**
   * @brief Returns the underlying non-blocking CUDA stream handle.
   *
   * @return Owned @c cudaStream_t handle.
   */
  [[nodiscard]] cudaStream_t get() const noexcept { return _stream.get(); }

  /**
   * @brief Returns a non-owning @c ::cuda::stream_ref view of the underlying private stream.
   *
   * @return Non-owning stream reference bound to @c get().
   */
  [[nodiscard]] ::cuda::stream_ref ref() const noexcept
  {
    return ::cuda::stream_ref{_stream.get()};
  }

 private:
  primary_context_handle _context;
  stream_handle _stream;
};

}  // namespace detail
}  // namespace memory
}  // namespace cucascade
