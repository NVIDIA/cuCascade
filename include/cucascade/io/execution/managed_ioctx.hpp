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

#include <cucascade/cuda/stream.hpp>
#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/execution/context.hpp>
#include <cucascade/io/execution/copy.hpp>
#include <cucascade/io/execution/managed_reader.hpp>
#include <cucascade/io/execution/read_route.hpp>
#include <cucascade/io/execution/storage.hpp>
#include <cucascade/io/types.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>

/**
 * @file managed_ioctx.hpp
 * @brief The managed @c ioctx calls on top of the execution contract, and a datasource's reads
 *        through a @c read_route.
 *
 * Not part of the io_execution.hpp umbrella: it names CUDA stream types, as the @c ioctx read
 * calls do.
 *
 * Two entry points share one implementation:
 *
 *  - @c ioctx::enable_managed_execution makes the asynchronous read calls of an @c ioctx
 *    (@c host_read_async, @c device_read_async, the vectored forms) run on the context's RX
 *    contexts through default staging: a read takes a window of pinned blocks, the transport
 *    fills it and is free again, a copy engine moves the bytes to the device, and the public
 *    future settles when the destination is usable.  It is opt-in; without it the calls run on
 *    the reactors' own queues and staging exactly as before.
 *  - @ref route_host_read and @ref route_device_read are the same calls for a caller that was
 *    assigned a context: they go to the given route and never to the balancing of an @c ioctx.
 *
 * Both keep the contract of the public calls: every range is clamped to the size recorded on the
 * object (a range starting at or past it reads nothing), the future resolves to the bytes
 * delivered once every destination is usable and nothing of the read touches one any more, a
 * read that delivered fewer bytes than the clamped total fails (@c std::errc::io_error) instead
 * of resolving short, and a null or per-thread default stream is resolved on the submitting
 * thread before a driver sees it.
 */

namespace cucascade::io {

/// How @c ioctx::enable_managed_execution stages and copies.
struct managed_execution_config {
  /// Copies of device reads (@c make_cuda_copy_engine).  Required.
  std::shared_ptr<copy_engine> copies;
  /**
   * @brief The staging of one RX context's reads.  Required.
   *
   * Called once per host RX context while enabling; @c capacity() of the context names the NUMA
   * node and GPU its driver serves.  The floor windows of the context's reader are taken from
   * the returned pool at once (@c managed_reader_config::floor_windows), so that pressure later
   * cannot shorten reads.  Several contexts may share one pool.
   */
  std::function<std::shared_ptr<storage_pool>(rx_context& context)> staging;
  managed_reader_config reader{};
  /// GPU of a device destination whose slice names none.  Unset: ask CUDA, as the reactors do.
  std::function<int(std::uint8_t const* destination)> device_of{};
};

/**
 * @brief Read @p slices of @p object into host memory through @p route.
 *
 * @param hint @c io_priority::low makes the read @c traffic_class::speculative on an unleased
 *             route; anything else is @c traffic_class::demand.  A leased route reads under its
 *             lease's class.
 * @return the bytes delivered; never throws, errors arrive through the future.
 */
[[nodiscard]] exec::semi_future<std::size_t> route_host_read(
  std::shared_ptr<read_route> route,
  std::shared_ptr<const io_object> object,
  std::span<const slice> slices,
  io_req_hint hint = {}) noexcept;

/**
 * @brief Read @p slices of @p object into device memory through @p route, ordered after the work
 *        queued on @p stream before the call.
 *
 * The future settles once the copies retired: the bytes are in place without further
 * synchronization of @p stream.  Destinations stay valid until then.
 *
 * @param device GPU of the destinations, or -1 to ask CUDA on the calling thread.
 */
[[nodiscard]] exec::semi_future<std::size_t> route_device_read(
  std::shared_ptr<read_route> route,
  std::shared_ptr<const io_object> object,
  std::span<const slice> slices,
  ::cuda::stream_ref stream,
  io_priority priority = io_priority::automatic,
  int device           = -1) noexcept;

}  // namespace cucascade::io
