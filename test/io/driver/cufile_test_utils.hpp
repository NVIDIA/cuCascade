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

// What the tests of the cuFile drivers and of the cuFile planner share: a file registered with
// libcufile, and a substitute for libcufile's table (fake_cufile) that shows what is asked of it
// and can fail, hold a lane or move less than asked.

#include "io/driver/driver_gpu_test_utils.hpp"
#include "io/driver/driver_test_utils.hpp"
#include "utils/hardware_requirements.hpp"

#include <cucascade/io/cufile/cufile_api.hpp>
#include <cucascade/io/cufile/detail.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace cucascade::test::driver {

using cucascade::io::cufile::cufile_api;

inline constexpr std::size_t KiB = 1UL << 10;

#define REQUIRE_GPU()                                                   \
  do {                                                                  \
    if (!::cucascade::test::driver::gpu_visible()) {                    \
      CUCASCADE_SKIP_MISSING_HARDWARE("the cuFile drivers need a GPU"); \
    }                                                                   \
  } while (false)

#define REQUIRE_CUFILE()                                                                   \
  do {                                                                                     \
    REQUIRE_GPU();                                                                         \
    using ::cucascade::io::cufile::cufile_api;                                             \
    if (cufile_api::get() == nullptr || !cufile_api::open_driver() ||                      \
        !cufile_api::get()->has_async_read || !cufile_api::get()->has_async_write) {       \
      CUCASCADE_SKIP_MISSING_HARDWARE("libcufile with asynchronous calls is unavailable"); \
    }                                                                                      \
  } while (false)

/// A scratch file registered with libcufile.
struct registered_file {
  explicit registered_file(std::size_t bytes) : file(bytes, O_RDWR | O_DIRECT)
  {
    CUfileDescr_t description{};
    description.handle.fd = file.fd;
    description.type      = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
    auto const status     = cufile_api::get()->handle_register(&handle, &description);
    REQUIRE(status.err == CU_FILE_SUCCESS);
  }
  ~registered_file() { cufile_api::get()->handle_deregister(handle); }
  registered_file(registered_file const&)            = delete;
  registered_file& operator=(registered_file const&) = delete;

  scratch_file file;
  CUfileHandle_t handle{};
};

[[nodiscard]] inline CUfileError_t cufile_status(CUfileOpError error)
{
  CUfileError_t status{};
  status.err = error;
  return status;
}

/// One asynchronous cuFile call a driver made.
struct transfer {
  bool write;
  void* base;
  off_t buffer_offset;
  off_t file_offset;
  std::size_t size;
  CUstream stream;
};

/// A cuFile whose asynchronous calls move the bytes themselves, between the buffer and the
/// @c scratch_file the handle points at, before they return; installed for a scope.  Declare it
/// before the drivers that use it.
class fake_cufile {
 public:
  fake_cufile()
  {
    calls.clear();
    registered.clear();
    deregistered.clear();
    buffers.clear();
    refuse_buffers    = false;
    results_to_fail   = 0;
    failing_result    = -1;
    submits_to_refuse = 0;
    transfer_cap      = 0;
    hold_lanes        = false;
    busy.fill(false);
    void* host = nullptr;
    REQUIRE(cudaMallocHost(&host, regions * region_bytes) == cudaSuccess);
    pinned            = static_cast<std::byte*>(host);
    table.driver_open = []() -> CUfileError_t { return cufile_status(CU_FILE_SUCCESS); };
    table.read_async  = [](CUfileHandle_t file,
                          void* base,
                          std::size_t* size,
                          off_t* file_offset,
                          off_t* buffer_offset,
                          ssize_t* moved,
                          CUstream stream) -> CUfileError_t {
      return move(false, file, base, size, file_offset, buffer_offset, moved, stream);
    };
    table.write_async = [](CUfileHandle_t file,
                           void* base,
                           std::size_t* size,
                           off_t* file_offset,
                           off_t* buffer_offset,
                           ssize_t* moved,
                           CUstream stream) -> CUfileError_t {
      return move(true, file, base, size, file_offset, buffer_offset, moved, stream);
    };
    table.stream_register = [](CUstream stream, unsigned flags) -> CUfileError_t {
      std::lock_guard const lock(mutex);
      registered.emplace_back(stream, flags);
      return cufile_status(CU_FILE_SUCCESS);
    };
    table.stream_deregister = [](CUstream stream) -> CUfileError_t {
      std::lock_guard const lock(mutex);
      // A stream must still be there when cuFile lets go of it.
      deregistered.emplace_back(stream, cudaStreamQuery(static_cast<cudaStream_t>(stream)));
      return cufile_status(CU_FILE_SUCCESS);
    };
    table.buf_register = [](void const* base, std::size_t size, int) -> CUfileError_t {
      if (refuse_buffers.load()) { return cufile_status(CU_FILE_IO_NOT_SUPPORTED); }
      std::lock_guard const lock(mutex);
      buffers.emplace_back(base, size);
      return cufile_status(CU_FILE_SUCCESS);
    };
    table.buf_deregister = [](void const* base) -> CUfileError_t {
      std::lock_guard const lock(mutex);
      auto const known =
        std::erase_if(buffers, [base](auto const& buffer) { return buffer.first == base; });
      return cufile_status(known == 1 ? CU_FILE_SUCCESS : CU_FILE_IO_NOT_SUPPORTED);
    };
    table.has_async_read      = true;
    table.has_async_write     = true;
    table.has_stream_register = true;
    cucascade::io::cufile::detail::set_cufile_api_for_testing(&table);
  }
  ~fake_cufile()
  {
    hold_lanes = false;
    cucascade::io::cufile::detail::set_cufile_api_for_testing(nullptr);
    std::ignore = cudaFreeHost(pinned);
  }
  fake_cufile(fake_cufile const&)            = delete;
  fake_cufile& operator=(fake_cufile const&) = delete;

  [[nodiscard]] static std::vector<transfer> made()
  {
    std::lock_guard const lock(mutex);
    return calls;
  }
  [[nodiscard]] static std::size_t count()
  {
    std::lock_guard const lock(mutex);
    return calls.size();
  }

  /// The next transfers report this instead of the bytes they moved, and move none.
  static inline std::atomic<int> results_to_fail{0};
  static inline std::atomic<ssize_t> failing_result{-1};
  /// The next calls are refused.
  static inline std::atomic<int> submits_to_refuse{0};
  /// The most bytes one transfer moves (0: all it is asked for).
  static inline std::atomic<std::size_t> transfer_cap{0};
  /// While set, a transfer leaves its lane's stream busy until this is cleared.
  static inline std::atomic<bool> hold_lanes{false};

  static inline std::mutex mutex;
  static inline std::vector<transfer> calls;
  static inline std::vector<std::pair<CUstream, unsigned>> registered;
  static inline std::vector<std::pair<CUstream, cudaError_t>> deregistered;
  /// The buffers registered (base, bytes) and not deregistered since.
  static inline std::vector<std::pair<void const*, std::size_t>> buffers;
  /// While set, no buffer is registered.
  static inline std::atomic<bool> refuse_buffers{false};

 private:
  /// Host memory a transfer goes through: one region a call, as many as drivers call at once.
  static constexpr std::size_t region_bytes = 4UL << 20;
  static constexpr std::size_t regions      = 4;
  static inline std::byte* pinned{nullptr};
  static inline std::array<bool, regions> busy{};

  static CUfileError_t move(bool write,
                            CUfileHandle_t file,
                            void* base,
                            std::size_t const* size,
                            off_t const* file_offset,
                            off_t const* buffer_offset,
                            ssize_t* moved,
                            CUstream stream)
  {
    {
      std::lock_guard const lock(mutex);
      calls.push_back({write, base, *buffer_offset, *file_offset, *size, stream});
    }
    if (submits_to_refuse.load() > 0) {
      --submits_to_refuse;
      return cufile_status(CU_FILE_IO_NOT_SUPPORTED);
    }
    if (results_to_fail.load() > 0) {
      --results_to_fail;
      *moved = failing_result.load();
    } else {
      auto const cap     = transfer_cap.load();
      auto const bytes   = cap == 0 ? *size : std::min(*size, cap);
      auto const fd      = static_cast<scratch_file const*>(file)->fd;
      auto* const device = static_cast<std::byte*>(base) + *buffer_offset;
      // The copies run on the transfer's stream and are waited for.  Not on the default stream:
      // a small cudaMemcpy returns before the bytes are in device memory, and work on another
      // non-blocking stream would not wait for them.  Through pinned memory the fake already
      // has: pageable copies and pinned allocations wait while a host function runs, and the
      // tests hold streams with one.
      if (bytes > region_bytes) { return cufile_status(CU_FILE_IO_NOT_SUPPORTED); }
      std::size_t region = regions;
      while (region == regions) {
        std::lock_guard const lock(mutex);
        region = static_cast<std::size_t>(std::ranges::find(busy, false) - busy.begin());
        if (region != regions) { busy[region] = true; }
      }
      auto* const host  = pinned + region * region_bytes;
      auto const on     = static_cast<cudaStream_t>(stream);
      auto const copied = [on](void* to, void const* from, std::size_t count, cudaMemcpyKind kind) {
        return cudaMemcpyAsync(to, from, count, kind, on) == cudaSuccess &&
               cudaStreamSynchronize(on) == cudaSuccess;
      };
      bool ok = true;
      if (write) {
        ok = copied(host, device, bytes, cudaMemcpyDeviceToHost);
        if (ok) { *moved = ::pwrite(fd, host, bytes, *file_offset); }
      } else {
        *moved = ::pread(fd, host, bytes, *file_offset);
        ok     = *moved <= 0 ||
             copied(device, host, static_cast<std::size_t>(*moved), cudaMemcpyHostToDevice);
      }
      {
        std::lock_guard const lock(mutex);
        busy[region] = false;
      }
      if (!ok) { return cufile_status(CU_FILE_IO_NOT_SUPPORTED); }
    }
    if (hold_lanes.load()) {
      auto const queued = cudaLaunchHostFunc(
        static_cast<cudaStream_t>(stream),
        [](void*) {
          auto const limit = std::chrono::steady_clock::now() + std::chrono::seconds{30};
          while (hold_lanes.load() && std::chrono::steady_clock::now() < limit) {
            std::this_thread::sleep_for(std::chrono::microseconds{100});
          }
        },
        nullptr);
      if (queued != cudaSuccess) { return cufile_status(CU_FILE_IO_NOT_SUPPORTED); }
    }
    return cufile_status(CU_FILE_SUCCESS);
  }

  cufile_api table{};
};

/// The file a fake_cufile handle points at: buffered, so that the fake can use any host memory.
struct fake_file {
  explicit fake_file(std::size_t bytes) : file(bytes, O_RDWR) {}
  [[nodiscard]] void* handle() { return &file; }
  scratch_file file;
};

}  // namespace cucascade::test::driver
