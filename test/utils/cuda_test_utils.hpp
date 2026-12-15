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
#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace cucascade::test {

/// Parks a stream in a host callback until released, so work queued behind it
/// (a read's H2D copy, a kernel) cannot run until then. The destructor releases
/// the gate and drains the stream so no callback outlives the gate.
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
                gate._cv.wait(lock, [&] { return gate._released; });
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

 private:
  cudaStream_t _stream;
  std::mutex _mutex;
  std::condition_variable _cv;
  bool _entered{false};
  bool _released{false};
  std::jthread _timer;
};

/// A CUDA stream created with the given flags (cudaStreamDefault for a blocking stream,
/// cudaStreamNonBlocking for a non-blocking one) and destroyed with the object.
class raw_stream {
 public:
  explicit raw_stream(unsigned int flags)
  {
    REQUIRE(cudaStreamCreateWithFlags(&_stream, flags) == cudaSuccess);
  }
  ~raw_stream() { (void)cudaStreamDestroy(_stream); }

  raw_stream(raw_stream const&)            = delete;
  raw_stream& operator=(raw_stream const&) = delete;

  [[nodiscard]] cudaStream_t get() const noexcept { return _stream; }

 private:
  cudaStream_t _stream{nullptr};
};

/// Captures what is enqueued on a stream into a CUDA graph instead of running it, until end() or
/// destruction. The destructor ends a capture that is still open and destroys the graph, so a
/// failed assertion does not leave the stream capturing.
class stream_capture {
 public:
  /// Relaxed mode by default: the capture does not make CUDA refuse this thread's other calls.
  explicit stream_capture(cudaStream_t stream,
                          cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed)
    : _stream(stream)
  {
    REQUIRE(cudaStreamBeginCapture(_stream, mode) == cudaSuccess);
    _capturing = true;
  }
  ~stream_capture()
  {
    if (_capturing) { (void)cudaStreamEndCapture(_stream, &_graph); }
    if (_graph != nullptr) { (void)cudaGraphDestroy(_graph); }
    // Ending a capture that CUDA invalidated fails. That failure is ignored here, so it must not
    // stay behind as the thread's last CUDA error for a later check to find.
    (void)cudaGetLastError();
  }

  stream_capture(stream_capture const&)            = delete;
  stream_capture& operator=(stream_capture const&) = delete;

  /// End the capture and return the number of nodes the graph holds. Fails the test when CUDA
  /// has invalidated the capture.
  std::size_t end()
  {
    _capturing = false;
    REQUIRE(cudaStreamEndCapture(_stream, &_graph) == cudaSuccess);
    std::size_t nodes = 0;
    REQUIRE(cudaGraphGetNodes(_graph, nullptr, &nodes) == cudaSuccess);
    return nodes;
  }

  /// Run the captured graph once on the stream it was captured from and wait for it. After end().
  void launch()
  {
    cudaGraphExec_t exec{};
    REQUIRE(cudaGraphInstantiate(&exec, _graph, 0) == cudaSuccess);
    cudaError_t const launched = cudaGraphLaunch(exec, _stream);
    cudaError_t const finished = cudaStreamSynchronize(_stream);
    (void)cudaGraphExecDestroy(exec);
    REQUIRE(launched == cudaSuccess);
    REQUIRE(finished == cudaSuccess);
  }

 private:
  cudaStream_t _stream;
  cudaGraph_t _graph{nullptr};
  bool _capturing{false};
};

/// Device memory that starts as zeros and that fill() overwrites on a stream: tells whether the
/// work a test captured before a refused call still runs when the graph is launched.
class capture_witness {
 public:
  capture_witness()
  {
    REQUIRE(cudaMalloc(&_data, bytes) == cudaSuccess);
    REQUIRE(cudaMemset(_data, 0, bytes) == cudaSuccess);
  }
  ~capture_witness() { (void)cudaFree(_data); }

  capture_witness(capture_witness const&)            = delete;
  capture_witness& operator=(capture_witness const&) = delete;

  /// Enqueue the overwrite on @p stream.
  void fill(cudaStream_t stream)
  {
    REQUIRE(cudaMemsetAsync(_data, fill_byte, bytes, stream) == cudaSuccess);
  }

  /// True when the overwrite has run.
  [[nodiscard]] bool filled() const
  {
    std::vector<unsigned char> host(bytes);
    REQUIRE(cudaMemcpy(host.data(), _data, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (unsigned char const byte : host) {
      if (byte != fill_byte) { return false; }
    }
    return true;
  }

 private:
  static constexpr std::size_t bytes = 4096;
  static constexpr int fill_byte     = 0x5A;
  void* _data{nullptr};
};

/// Check that @p read is refused on a capturing stream without harm to the capture: capture a
/// memset on @p stream, call @p read, which must throw std::invalid_argument and leave no CUDA
/// error behind, then end the capture and launch the graph. The graph must hold the memset and
/// nothing of the read, and the memset must run.
template <typename Read>
void require_refused_and_capture_usable(cudaStream_t stream,
                                        Read&& read,
                                        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed)
{
  capture_witness witness;
  {
    stream_capture capture{stream, mode};
    witness.fill(stream);
    (void)cudaGetLastError();
    REQUIRE_THROWS_AS(read(), std::invalid_argument);
    REQUIRE(cudaGetLastError() == cudaSuccess);
    REQUIRE(capture.end() == 1);
    REQUIRE_FALSE(witness.filled());
    capture.launch();
  }
  REQUIRE(witness.filled());
}

}  // namespace cucascade::test
