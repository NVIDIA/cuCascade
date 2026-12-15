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

#include <cucascade/data/row_range_read.hpp>
#include <cucascade/error.hpp>
#include <cucascade/log/logging.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda_runtime_api.h>

#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <typeinfo>

namespace cucascade {

// =============================================================================
// row_range_reader_registry implementation
//
// cuCascade core ships no built-in readers; only the registry machinery lives here.
// Concrete GPU/HOST/DISK readers are provided by the cucascade-cudf layer.
// =============================================================================

void row_range_reader_registry::register_reader_impl(std::type_index type, row_range_read_fn fn)
{
  if (!fn) {
    std::ostringstream oss;
    oss << "Cannot register an empty row-range reader for source type '" << type.name() << "'";
    throw std::invalid_argument(oss.str());
  }

  std::unique_lock lock(_mutex);

  if (_readers.find(type) != _readers.end()) {
    std::ostringstream oss;
    oss << "Row-range reader already registered for source type '" << type.name() << "'";
    throw std::invalid_argument(oss.str());
  }

  _readers.emplace(type, std::move(fn));
}

bool row_range_reader_registry::has_reader(const idata_representation& source) const
{
  return has_reader_impl(std::type_index(typeid(source)));
}

bool row_range_reader_registry::has_reader_impl(std::type_index type) const
{
  std::shared_lock lock(_mutex);
  return _readers.find(type) != _readers.end();
}

namespace {

/// True when @p stream is capturing a CUDA graph.
///
/// Asked before the stream is asked for its device: some drivers refuse that query for a
/// capturing stream, and a read on one is to be refused in one way everywhere.
bool is_capturing(::cuda::stream_ref stream)
{
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  if (::cudaStreamIsCapturing(stream.get(), &status) != cudaSuccess) {
    // CUDA did not take the stream as it is: it may belong to another device than the current
    // one. Asked again with its own device current. The failed call is cleared, so the next
    // check of CUDA's last error does not find it.
    std::ignore       = ::cudaGetLastError();
    int stream_device = -1;
    CUCASCADE_CUDA_TRY(::cudaStreamGetDevice(stream.get(), &stream_device));
    rmm::cuda_set_device_raii const stream_device_guard{rmm::cuda_device_id{stream_device}};
    CUCASCADE_CUDA_TRY(::cudaStreamIsCapturing(stream.get(), &status));
  }
  return status != cudaStreamCaptureStatusNone;
}

}  // namespace

row_range_result row_range_reader_registry::read(
  const idata_representation& source,
  const row_range_request& request,
  std::span<column_destination> dst,
  ::cuda::stream_ref stream,
  memory::reservation* scratch,
  std::unique_ptr<row_range_reader_state>* state) const
{
  bool dispatched = false;
  return read_reporting_dispatch(source, request, dst, stream, scratch, state, dispatched);
}

row_range_result row_range_reader_registry::read_reporting_dispatch(
  const idata_representation& source,
  const row_range_request& request,
  std::span<column_destination> dst,
  ::cuda::stream_ref stream,
  memory::reservation* scratch,
  std::unique_ptr<row_range_reader_state>* state,
  bool& dispatched) const
{
  if (dst.size() != request.columns.size()) {
    std::ostringstream oss;
    oss << "Row-range read needs one destination per requested column: got " << dst.size()
        << " destinations for " << request.columns.size() << " columns";
    throw std::invalid_argument(oss.str());
  }

  // Copy the reader out so it runs without the registry lock held.
  row_range_read_fn reader;
  {
    std::shared_lock lock(_mutex);

    auto it = _readers.find(std::type_index(typeid(source)));
    if (it == _readers.end()) {
      std::ostringstream oss;
      oss << "No row-range reader registered for source type '" << typeid(source).name() << "'";
      throw row_range_unsupported_error(oss.str());
    }

    reader = it->second;
  }

  // CUDA graph capture is not supported. A read is ordered after work outside the graph, and
  // the readers use callbacks, temporaries and waits that belong to one run of the stream.
  if (is_capturing(stream)) {
    throw std::invalid_argument(
      "row-range read: the stream is capturing a CUDA graph, which row-range reads do not "
      "support");
  }

  // CUDA accepts `stream` only while the stream's device is current, in the wait below as in
  // everything the reader enqueues. The caller may have another device current; it is restored
  // when this function returns.
  int stream_device = -1;
  CUCASCADE_CUDA_TRY(::cudaStreamGetDevice(stream.get(), &stream_device));
  rmm::cuda_set_device_raii const stream_device_guard{rmm::cuda_device_id{stream_device}};

  if (cudaEvent_t writer_event = source.get_writer_event(); writer_event != nullptr) {
    CUCASCADE_CUDA_TRY(::cudaStreamWaitEvent(stream.get(), writer_event, 0));
    // A writer event that was recorded on a capturing stream stands for work that has not run,
    // and CUDA puts a stream that waits on such an event into the same capture. Whatever the
    // reader enqueued now would be captured, not run. Refused like a stream that was capturing
    // to begin with.
    if (is_capturing(stream)) {
      throw std::invalid_argument(
        "row-range read: the wait on the source's writer event has put the stream into a CUDA "
        "graph capture, which row-range reads do not support");
    }
  } else if (source.get_current_tier() == memory::Tier::GPU) {
    // A GPU representation without a writer event has an unknown writer (see
    // idata_representation::get_writer_event()): its producing work may still be running on
    // another stream, so the only safe ordering is to wait for the whole device.
    const int device_id = source.get_device_id();
    CUCASCADE_LOG_WARN(
      "No writer event found for the GPU source of a row-range read on device {};"
      " syncing the entire device, stalling all streams.",
      device_id);
    rmm::cuda_set_device_raii const device_guard{rmm::cuda_device_id{device_id}};
    CUCASCADE_CUDA_TRY(::cudaDeviceSynchronize());
  }

  dispatched = true;
  return reader(source, request, dst, stream, scratch, state);
}

namespace {

/// Register the work a read enqueued on @p stream with the batch, so that the next mutable
/// accessor waits for it. A HOST source needs the any-tier form: its reader enqueues copies out of
/// the batch's host memory, and a writer that waits for GPU reads only could change that memory
/// before the copies run. A DISK source has been read when its reader returns, so
/// record_reader_event() rightly skips it.
void record_read(const read_only_data_batch& batch, ::cuda::stream_ref stream)
{
  if (batch.get_current_tier() == memory::Tier::HOST) {
    batch.record_reader_event_any_tier(stream);
  } else {
    batch.record_reader_event(stream);
  }
}

}  // namespace

row_range_result read_rows_into(const row_range_reader_registry& registry,
                                const read_only_data_batch& batch,
                                const row_range_request& request,
                                std::span<column_destination> dst,
                                ::cuda::stream_ref stream,
                                memory::reservation* scratch,
                                std::unique_ptr<row_range_reader_state>* state)
{
  const idata_representation* source = batch.get_data();
  if (source == nullptr) { throw std::logic_error("read_rows_into: the batch has no data"); }

  // A reader event is recorded when the reader was called, and only then. A call that failed
  // before that enqueued nothing on the stream: arguments the registry refuses, no reader for
  // the source, a stream in a graph capture.
  bool dispatched = false;
  row_range_result result;
  try {
    result =
      registry.read_reporting_dispatch(*source, request, dst, stream, scratch, state, dispatched);
  } catch (...) {
    if (dispatched) {
      // The reader threw. It may have enqueued copies that read the source before it failed on a
      // later column, and without an event a later writer of the batch could free or change the
      // source under them. If recording fails, wait for the stream instead (best effort) and
      // propagate the reader's error.
      try {
        record_read(batch, stream);
      } catch (...) {
        // Both calls may fail; neither failure may stay behind as CUDA's last error.
        std::ignore = ::cudaStreamSynchronize(stream.get());
        std::ignore = ::cudaGetLastError();
      }
    }
    throw;
  }
  record_read(batch, stream);
  return result;
}

}  // namespace cucascade
