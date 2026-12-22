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

#include "io/driver/device_planner.hpp"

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
#include <tuple>
#include <utility>
#include <vector>

/**
 * @file cufile_device_planner.hpp
 * @brief Reads of a file into device memory through cuFile: registered staging and device
 *        copies.
 *
 * cuFile moves bytes straight between storage and device memory only for a buffer registered
 * with it, and at offsets and sizes of whole 4 KiB; a caller's destinations are neither.  The
 * planner owns device memory (one @c cudaMalloc) cut into slots, each registered with cuFile on
 * its own.  A chunk (see device_planner.hpp) takes a slot, has the cuFile reader read the
 * 4 KiB-aligned file range around the bytes wanted into it, on a lane's aligned stream, and
 * copies the bytes device to device to their destinations, on the caller's stream.  The slot is
 * free for the next read once that copy has run.
 *
 * A chunk is one transfer, of one range of the file: cuFile is given one at a time per
 * registered buffer (libcufile in compatibility mode mixes up the bytes of two).  Bytes that do
 * not follow each other in the file go in chunks of their own, on other lanes.
 *
 * No read reaches past the end of the file (some nvidia-fs builds do not survive one): the last
 * range of a file whose size is not a multiple of 4 KiB ends where the file does, and the
 * reader runs it on a lane's other stream, which makes cuFile no promise of whole blocks.
 *
 * This header is private to the io library, as the planning it shares is.
 */

namespace cucascade::io::driver {

/// A file open for cuFile.
struct cufile_file {
  /// Its @c CUfileHandle_t, from @c cuFileHandleRegister.
  void* handle{nullptr};
  /// Its size in bytes: nothing is read from there on.
  std::uint64_t size{0};
};

struct cufile_planner_options {
  /// Slots of registered device memory: a chunk holds one from its read until its copies are
  /// done.  0 is two for every lane of the reader, so that a lane reads into one while the
  /// copies out of another drain.
  std::size_t slots{0};
  /// Bytes of a slot, and so the most one cuFile transfer moves.  A multiple of 4 KiB.  Small
  /// enough that a large read is spread over the lanes: libcufile's asynchronous transfers are
  /// slow one at a time (measured in compatibility mode, an 8 MiB read takes 4.4 ms through
  /// slots of 8 MiB and 1.6 ms through slots of 1 MiB; one cuFileRead of it takes 1.5 ms).
  std::size_t slot_bytes{1UL << 20};
  /// The reader: its lanes, its GPU (the planner's too) and how its worker runs.  Its
  /// registered buffers are the planner's slots.
  cufile_options reader{};
};

namespace detail {

/// The slots of a cuFile planner's device memory.
struct device_slots {
  std::vector<std::byte*> base;     ///< where each starts
  std::vector<std::uint32_t> free;  ///< those not out
};

/// One slot, out with a chunk.  Move-only; gives the slot back when it goes.
class slot_lease {
 public:
  slot_lease() noexcept = default;
  slot_lease(device_slots& slots, std::uint32_t index) noexcept : _slots(&slots), _index(index) {}
  slot_lease(slot_lease&& other) noexcept
    : _slots(std::exchange(other._slots, nullptr)), _index(other._index)
  {
  }
  slot_lease& operator=(slot_lease&& other) noexcept
  {
    if (this != &other) {
      reset();
      _slots = std::exchange(other._slots, nullptr);
      _index = other._index;
    }
    return *this;
  }
  ~slot_lease() { reset(); }

  [[nodiscard]] explicit operator bool() const noexcept { return _slots != nullptr; }
  [[nodiscard]] std::span<std::byte* const> blocks() const noexcept
  {
    return {&_slots->base[_index], 1};
  }
  void reset() noexcept
  {
    if (_slots != nullptr) { _slots->free.push_back(_index); }  // within capacity
    _slots = nullptr;
  }

 private:
  device_slots* _slots{nullptr};
  std::uint32_t _index{0};
};

}  // namespace detail

/**
 * @tparam reader_t A cuFile reader: built from @c cufile_options, with `enqueue`, `on_reap` and
 *                  `poke` as @c cufile_reader has them.
 */
template <class reader_t = cufile_reader>
class cufile_device_planner : private detail::device_planner<cufile_device_planner<reader_t>,
                                                             cufile_file,
                                                             detail::slot_lease> {
  using planning =
    detail::device_planner<cufile_device_planner<reader_t>, cufile_file, detail::slot_lease>;
  friend planning;

 public:
  /**
   * @throws std::invalid_argument for no slots or slots that are not whole 4 KiB,
   *         std::runtime_error when libcufile or its driver is missing, cucascade::cuda_error
   *         when the device memory or a stream cannot be had, and whatever the reader throws
   */
  explicit cufile_device_planner(cufile_planner_options options = {})
    : planning(options.reader.device),
      _device(options.reader.device),
      _slot_bytes(options.slot_bytes)
  {
    auto const count = options.slots != 0 ? options.slots : 2UL * options.reader.lanes;
    if (count == 0 || _slot_bytes == 0 || _slot_bytes % detail::planner_alignment != 0) {
      throw std::invalid_argument("cufile_device_planner: needs slots of whole 4 KiB");
    }
    auto const* const api = cufile::cufile_api::get();
    if (api == nullptr || !cufile::cufile_api::open_driver()) {
      throw std::runtime_error("cufile_device_planner: libcufile or its driver is unavailable");
    }
    rmm::cuda_set_device_raii const on_device{rmm::cuda_device_id{_device}};
    try {
      // cudaMalloc does not promise a multiple of 4 KiB: the slots start at the first one.
      CUCASCADE_CUDA_TRY(cudaMalloc(&_memory, count * _slot_bytes + detail::planner_alignment));
      auto const start =
        (reinterpret_cast<std::uintptr_t>(_memory) + detail::planner_alignment - 1) /
        detail::planner_alignment * detail::planner_alignment;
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
          "cufile_device_planner: cuFile registered {} of {} staging slots; reads into the others "
          "go through its bounce buffers",
          _registered.size(),
          count);
      }
      // The reads go into the slots, which no stream of a caller's has work on.
      CUCASCADE_CUDA_TRY(cudaStreamCreateWithFlags(&_quiet, cudaStreamNonBlocking));
      this->prepare(count, 1);
      _reader.emplace(std::move(options.reader));
      _reader->on_reap(this->_tick);
    } catch (...) {
      release();
      throw;
    }
  }

  /// Finishes every request already made, then stops the reader and frees the device memory.
  ~cufile_device_planner()
  {
    this->finish();
    _reader.reset();  // its worker is gone: nothing runs the planner any more
    int caller       = -1;
    bool const moved = cudaGetDevice(&caller) == cudaSuccess && caller != _device &&
                       cudaSetDevice(_device) == cudaSuccess;
    release();
    if (moved) { std::ignore = cudaSetDevice(caller); }
  }

  /**
   * @brief Read @p segments of @p file, each into the device memory its @c buffer names.
   *
   * Never blocks; any thread.  The copies to the destinations are queued on @p stream (null:
   * the default stream), and the future is ready once the last of them is: the bytes are there
   * for whatever is queued on @p stream after that, and anything else waits for @p stream
   * first.  It yields the bytes those copies move: less than asked only for bytes at or past
   * @c file.size.  It fails with the error of the first read or copy that failed, once nothing
   * of the request is in flight.
   *
   * @p segments is the caller's, and alive until the future is ready; the destinations, until
   * the copies have run.
   *
   * @param keep Held until the request is over, its copies too: what keeps @p file registered.
   * @throws cucascade::cuda_error when @p stream cannot be marked, std::invalid_argument when a
   *         segment with bytes to read names no memory, std::bad_alloc
   */
  [[nodiscard]] exec::semi_future<std::size_t> device_readv_async(
    cufile_file file,
    std::span<segment const> segments,
    cudaStream_t stream,
    std::shared_ptr<void const> keep = {})
  {
    return this->submit(file, file.size, segments, stream, std::move(keep));
  }

 private:
  /// Give back what the constructor took, on the planner's GPU.
  void release() noexcept
  {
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

  // What the planning asks of its planner (see device_planner.hpp).
  [[nodiscard]] detail::slot_lease acquire(std::size_t) noexcept
  {
    if (_slots.free.empty()) { return {}; }
    auto const index = _slots.free.back();
    _slots.free.pop_back();
    return {_slots, index};
  }
  void detach(detail::slot_lease&) noexcept {}
  void after_pass(bool) noexcept {}
  [[nodiscard]] std::size_t block_size() const noexcept { return _slot_bytes; }
  [[nodiscard]] std::size_t chunk_transfers(std::size_t) const noexcept
  {
    return 1;  // see the file comment
  }
  [[nodiscard]] auto read(cufile_file const& file, std::span<segment> staged)
  {
    return _reader->enqueue({file.handle, _quiet, staged});
  }
  [[nodiscard]] bool poke() noexcept { return _reader->poke(); }

  int const _device;
  std::size_t const _slot_bytes;
  void* _memory{nullptr};               ///< the one allocation the slots are cut from
  std::vector<std::byte*> _registered;  ///< the slots cuFile registered
  cudaStream_t _quiet{nullptr};         ///< never has work: the reads wait for nothing
  detail::device_slots _slots;          ///< the worker's: touched from the reap hook only
  std::optional<reader_t> _reader;
};

}  // namespace cucascade::io::driver
