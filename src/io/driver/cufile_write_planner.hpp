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

#include "io/driver/cufile_device_planner.hpp"
#include "io/driver/write_planner.hpp"

#include <cucascade/error.hpp>
#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/cufile/cufile_api.hpp>
#include <cucascade/io/driver/cufile_driver.hpp>
#include <cucascade/io/driver/segment.hpp>
#include <cucascade/log/logging.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

/**
 * @file cufile_write_planner.hpp
 * @brief Writes of device memory to a file through cuFile: registered device staging and
 *        device-to-device copies (see write_planner.hpp for the planning).
 *
 * The cuFile read planner (cufile_device_planner.hpp) in reverse, and for its reasons: cuFile
 * moves bytes straight from device memory to storage only for a buffer registered with it, at
 * offsets and sizes of whole 4 KiB, one transfer at a time per registered buffer.  The planner
 * owns device memory cut into slots, each registered on its own.  A chunk takes a slot, has
 * the caller's bytes copied into it on the caller's stream, and has the cuFile writer write
 * the slot.  The slot is free once that write is over.
 *
 * This header is private to the io library.
 */

namespace cucascade::io::driver {

class cufile_write_planner
  : private detail::write_planner<cufile_write_planner, void*, detail::slot_lease> {
  using planning = detail::write_planner<cufile_write_planner, void*, detail::slot_lease>;
  friend planning;

 public:
  /**
   * @param options As the read planner's: `reader` configures the writer, and a slot is the most
   *                one transfer moves.
   * @throws std::invalid_argument for no slots or slots that are not whole 4 KiB,
   *         std::runtime_error when libcufile or its driver is missing, cucascade::cuda_error
   *         when the device memory or a stream cannot be had, and whatever the writer throws
   */
  explicit cufile_write_planner(cufile_planner_options options = {})
    : planning(options.reader.device), _slot_bytes(options.slot_bytes)
  {
    auto const count = options.slots != 0 ? options.slots : 2UL * options.reader.lanes;
    if (count == 0 || _slot_bytes == 0 || _slot_bytes % alignment != 0) {
      throw std::invalid_argument("cufile_write_planner: needs slots of whole 4 KiB");
    }
    auto const* const api = cufile::cufile_api::get();
    if (api == nullptr || !cufile::cufile_api::open_driver()) {
      throw std::runtime_error("cufile_write_planner: libcufile or its driver is unavailable");
    }
    rmm::cuda_set_device_raii const on_device{rmm::cuda_device_id{_device}};
    try {
      // cudaMalloc does not promise a multiple of 4 KiB: the slots start at the first one.
      CUCASCADE_CUDA_TRY(cudaMalloc(&_memory, count * _slot_bytes + alignment));
      auto const start =
        (reinterpret_cast<std::uintptr_t>(_memory) + alignment - 1) / alignment * alignment;
      _slots.base.reserve(count);
      _slots.free.reserve(count);
      _registered.reserve(count);
      options.reader.registered_buffers.reserve(count);
      for (std::size_t i = 0; i < count; ++i) {
        auto* const slot = reinterpret_cast<std::byte*>(start + i * _slot_bytes);
        _slots.base.push_back(slot);
        _slots.free.push_back(static_cast<std::uint32_t>(i));
        // A registration per slot: a registered buffer takes one transfer at a time.
        if (api->buf_register(slot, _slot_bytes, 0).err == CU_FILE_SUCCESS) {
          _registered.push_back(slot);
          options.reader.registered_buffers.emplace_back(slot, _slot_bytes);
        }
      }
      if (_registered.size() != count) {
        CUCASCADE_LOG_WARN(
          "cufile_write_planner: cuFile registered {} of {} staging slots; writes from the others "
          "go through its bounce buffers",
          _registered.size(),
          count);
      }
      // A write reads its slot once the copies into it have run: it waits for no stream.
      CUCASCADE_CUDA_TRY(cudaStreamCreateWithFlags(&_quiet, cudaStreamNonBlocking));
      prepare(count, 1);
      _writer.emplace(std::move(options.reader));
      _writer->on_reap(_tick);
    } catch (...) {
      release();
      throw;
    }
  }

  /// Finishes every request already made, then stops the writer and frees the device memory.
  ~cufile_write_planner()
  {
    finish();
    _writer.reset();  // its worker is gone: nothing runs the planner any more
    int caller       = -1;
    bool const moved = cudaGetDevice(&caller) == cudaSuccess && caller != _device &&
                       cudaSetDevice(_device) == cudaSuccess;
    release();
    if (moved) { std::ignore = cudaSetDevice(caller); }
  }

  /**
   * @brief Write @p segments to the file of @p handle (its @c CUfileHandle_t), each from the
   *        device memory its @c buffer names.
   *
   * Never blocks; any thread.  As io_uring_write_planner::device_writev_async: the sources are
   * read on @p stream behind the work queued there, the future is ready once the bytes are
   * written, and the file is written in whole 4 KiB blocks.
   *
   * @param keep Held until the request is over: what keeps the file registered.
   * @throws cucascade::cuda_error when @p stream cannot be marked, std::invalid_argument for a
   *         segment with bytes and no memory, std::bad_alloc
   */
  [[nodiscard]] exec::semi_future<std::size_t> device_writev_async(
    void* handle,
    std::span<segment const> segments,
    cudaStream_t stream,
    std::shared_ptr<void const> keep = {})
  {
    return submit(handle, segments, stream, std::move(keep), nullptr);
  }

 private:
  /// Give back what the constructor took, on the planner's GPU.
  void release() noexcept
  {
    destroy();
    auto const* const api = cufile::cufile_api::get();
    for (auto* const slot : _registered) {
      if (api != nullptr) { std::ignore = api->buf_deregister(slot); }
    }
    _registered.clear();
    if (_quiet != nullptr) { std::ignore = cudaStreamDestroy(_quiet); }
    if (_memory != nullptr) { std::ignore = cudaFree(_memory); }
    _quiet  = nullptr;
    _memory = nullptr;
  }

  // What the planning asks of its planner (see write_planner.hpp).
  [[nodiscard]] detail::slot_lease acquire(std::size_t) noexcept
  {
    if (_slots.free.empty()) { return {}; }
    auto const index = _slots.free.back();
    _slots.free.pop_back();
    return {_slots, index};
  }
  [[nodiscard]] std::size_t block_size() const noexcept { return _slot_bytes; }
  static void shrink(detail::slot_lease&, std::size_t) noexcept {}
  /// Queued on @p stream, where the chunk's copies follow it.
  static void zero(std::byte* to, std::size_t bytes, cudaStream_t stream)
  {
    if (auto const status = cudaMemsetAsync(to, 0, bytes, stream); status != cudaSuccess) {
      // What was queued still writes the slot: it goes back only once that has run.
      std::ignore = cudaStreamSynchronize(stream);
      std::ignore = cudaGetLastError();
      throw cuda_status_error(
        status, std::string{"write planner: device fill: "} + cudaGetErrorString(status));
    }
  }
  [[nodiscard]] auto write(void* handle, std::span<segment> staged)
  {
    return _writer->enqueue({handle, _quiet, staged});
  }
  void after_pass(bool) noexcept {}
  [[nodiscard]] bool poke() noexcept { return _writer->poke(); }

  std::size_t const _slot_bytes;
  void* _memory{nullptr};               ///< the one allocation the slots are cut from
  std::vector<std::byte*> _registered;  ///< the slots cuFile registered
  cudaStream_t _quiet{nullptr};         ///< never has work: the writes wait for nothing
  detail::device_slots _slots;          ///< the worker's: touched from the reap hook only
  std::optional<cufile_writer> _writer;
};

}  // namespace cucascade::io::driver
