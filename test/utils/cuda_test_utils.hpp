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

#include "cuda_device_utils.hpp"

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace cucascade::test {

/// Parks a stream in a host callback until released or the callback times out.
/// The destructor releases the gate and drains the stream so no callback outlives it.
class stream_gate {
 public:
  explicit stream_gate(cudaStream_t stream) : _stream(stream) {}
  ~stream_gate()
  {
    release();
    if (_timer.joinable()) { _timer.join(); }
    (void)cudaStreamSynchronize(_stream);
  }

  stream_gate(stream_gate const&)            = delete;
  stream_gate& operator=(stream_gate const&) = delete;

  void arm()
  {
    REQUIRE(cudaLaunchHostFunc(
              _stream,
              [](void* opaque) {
                auto& gate = *static_cast<stream_gate*>(opaque);
                std::unique_lock lock{gate._mutex};
                gate._entered = true;
                gate._cv.notify_all();
                // The test thread may itself be waiting for this stream to synchronize.
                constexpr auto timeout = std::chrono::seconds{30};
                if (!gate._cv.wait_for(lock, timeout, [&] { return gate._released; })) {
                  gate._timed_out = true;
                  gate._released  = true;
                  gate._cv.notify_all();
                }
              },
              this) == cudaSuccess);
  }

  /// True once the stream has reached the gate.
  bool wait_entered(std::chrono::milliseconds timeout)
  {
    std::unique_lock lock{_mutex};
    return _cv.wait_for(lock, timeout, [&] { return _entered; });
  }

  void release_after(std::chrono::milliseconds delay)
  {
    _timer = std::jthread([this, delay] {
      std::unique_lock lock{_mutex};
      _cv.wait_for(lock, delay, [&] { return _released; });
      _released = true;
      lock.unlock();
      _cv.notify_all();
    });
  }

  void release()
  {
    {
      std::scoped_lock lock{_mutex};
      _released = true;
    }
    _cv.notify_all();
  }

  /// Check after release() on the test thread, where Catch2 assertions are safe.
  [[nodiscard]] bool timed_out()
  {
    std::scoped_lock lock{_mutex};
    return _timed_out;
  }

 private:
  cudaStream_t _stream;
  std::mutex _mutex;
  std::condition_variable _cv;
  bool _entered{false};
  bool _released{false};
  bool _timed_out{false};
  std::jthread _timer;
};

/// Captures what is enqueued on a stream into a CUDA graph instead of running it, for as long
/// as the object lives. The destructor ends the capture and discards the graph.
class stream_capture {
 public:
  explicit stream_capture(cudaStream_t stream) : _stream(stream)
  {
    // Relaxed mode: the capture does not make CUDA refuse this thread's other calls.
    REQUIRE(cudaStreamBeginCapture(_stream, cudaStreamCaptureModeRelaxed) == cudaSuccess);
  }
  ~stream_capture()
  {
    cudaGraph_t graph{nullptr};
    (void)cudaStreamEndCapture(_stream, &graph);
    if (graph != nullptr) { (void)cudaGraphDestroy(graph); }
    // Ending a capture that CUDA invalidated fails. That failure is ignored here, so it must not
    // stay behind as the thread's last CUDA error for a later check to find.
    (void)cudaGetLastError();
  }

  stream_capture(stream_capture const&)            = delete;
  stream_capture& operator=(stream_capture const&) = delete;

 private:
  cudaStream_t _stream;
};

}  // namespace cucascade::test
