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

#include <cucascade/data/data_batch.hpp>
#include <cucascade/error.hpp>

#include <rmm/cuda_device.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace cucascade {
namespace {

using nvtx_range = nvtx3::scoped_range_in<libcucascade_domain>;

struct wait_reader_events_message {
  static constexpr char const* message{"wait:reader_events"};
};

struct wait_batch_write_lock_message {
  static constexpr char const* message{"wait:batch_write_lock"};
};

struct wait_batch_read_lock_message {
  static constexpr char const* message{"wait:batch_read_lock"};
};

std::unique_lock<std::shared_mutex> acquire_batch_write_lock(std::shared_mutex& mutex)
{
  std::unique_lock<std::shared_mutex> lock{mutex, std::try_to_lock};
  if (!lock.owns_lock()) {
    auto const& message =
      nvtx3::registered_string_in<libcucascade_domain>::get<wait_batch_write_lock_message>();
    nvtx_range const wait_range{message};
    lock.lock();
  }
  return lock;
}

std::shared_lock<std::shared_mutex> acquire_batch_read_lock(std::shared_mutex& mutex)
{
  std::shared_lock<std::shared_mutex> lock{mutex, std::try_to_lock};
  if (!lock.owns_lock()) {
    auto const& message =
      nvtx3::registered_string_in<libcucascade_domain>::get<wait_batch_read_lock_message>();
    nvtx_range const wait_range{message};
    lock.lock();
  }
  return lock;
}

}  // namespace

// ========== data_batch implementation ==========

std::shared_ptr<data_batch> data_batch::make(
  uint64_t batch_id,
  std::unique_ptr<idata_representation> data,
  std::unique_ptr<idata_batch_probe> probe,
  std::shared_ptr<const idata_batch_properties> properties)
{
  if (data == nullptr) { throw std::runtime_error("data is null in data_batch factory"); }
  if (probe == nullptr) { throw std::runtime_error("probe is null in data_batch factory"); }
  return std::shared_ptr<data_batch>(
    new data_batch(batch_id, std::move(data), std::move(probe), std::move(properties)));
}

std::shared_ptr<data_batch> data_batch::make_converted(
  uint64_t batch_id,
  std::unique_ptr<idata_representation> data,
  std::unique_ptr<idata_batch_probe> probe,
  std::shared_ptr<const idata_batch_properties> properties,
  ::cuda::stream_ref stream)
{
  try {
    if (data == nullptr) { throw std::runtime_error("data is null in data_batch factory"); }
    if (probe == nullptr) { throw std::runtime_error("probe is null in data_batch factory"); }
    return std::shared_ptr<data_batch>(
      new data_batch(batch_id, std::move(data), std::move(probe), std::move(properties)));
  } catch (...) {
    // The constructor takes `data` only on success, so it is still alive here. Best effort drain:
    // a second failure must neither replace the original exception nor stay pending for later
    // CUDA calls on this thread.
    if (::cudaStreamSynchronize(stream.get()) != cudaSuccess) {
      static_cast<void>(::cudaGetLastError());
    }
    throw;
  }
}

data_batch::data_batch(uint64_t batch_id,
                       std::unique_ptr<idata_representation>&& data,
                       std::unique_ptr<idata_batch_probe> probe,
                       std::shared_ptr<const idata_batch_properties> properties)
  : _batch_id(batch_id), _probe(std::move(probe)), _properties(std::move(properties))
{
  install_data(std::move(data));
  _probe->created(get_batch_id(), *get_data());
}

data_batch::~data_batch()
{
  // Usually the cache/repository retains the batch and mutable acquisition performs this wait.
  // This fallback is load-bearing when the final read-only accessor owns the last shared_ptr: the
  // representation must remain alive until its registered device reads finish.
  _reader_event_pools.synchronize_reader_events_no_throw();
}

uint64_t data_batch::get_batch_id() const { return _batch_id; }

void data_batch::subscribe() const { _subscriber_count.fetch_add(1, std::memory_order_relaxed); }

void data_batch::unsubscribe() const
{
  size_t current = _subscriber_count.load(std::memory_order_relaxed);
  while (true) {
    if (current == 0) {
      throw std::runtime_error("Cannot unsubscribe: subscriber count is already zero");
    }
    if (_subscriber_count.compare_exchange_weak(
          current, current - 1, std::memory_order_relaxed, std::memory_order_relaxed)) {
      return;
    }
  }
}

size_t data_batch::get_subscriber_count() const
{
  return _subscriber_count.load(std::memory_order_relaxed);
}

// ========== data_batch private data accessors ==========

memory::Tier data_batch::get_current_tier() const { return _data->get_current_tier(); }

idata_representation* data_batch::get_data() const { return _data.get(); }

memory::memory_space* data_batch::get_memory_space() const
{
  if (_data == nullptr) { return nullptr; }
  return &_data->get_memory_space();
}

void data_batch::set_data(std::unique_ptr<idata_representation> data)
{
  if (data == nullptr) { throw std::runtime_error("data is null in data_batch::set_data"); }
  install_data(std::move(data));
  _probe->data_replaced(*_data);
}

void data_batch::install_data(std::unique_ptr<idata_representation>&& data)
{
  if (!data) { throw std::runtime_error("cannot install a null representation"); }
  // A virtual getter can throw. Leave the source and both sizes intact until both reads succeed.
  auto const stored       = data->get_size_in_bytes();
  auto const uncompressed = data->get_uncompressed_data_size_in_bytes();
  _data                   = std::move(data);
  _last_known_size.store(stored, std::memory_order_relaxed);
  _last_known_uncompressed_size.store(uncompressed, std::memory_order_relaxed);
}

void data_batch::reader_event_pool_map::recycle_completed_reader_events(
  reader_event_pool& pool) const
{
  std::size_t index = 0;
  while (index < pool.pending_event_count) {
    cudaError_t const status = pool.events[index].query_raw_status();
    if (status == cudaErrorNotReady) {
      ++index;
      continue;
    }
    CUCASCADE_CUDA_TRY(status);

    --pool.pending_event_count;
    if (index != pool.pending_event_count) {
      std::swap(pool.events[index], pool.events[pool.pending_event_count]);
    }
  }
}

void data_batch::reader_event_pool_map::record_reader_event(::cuda::stream_ref reader_stream)
{
  int reader_device = -1;
  try {
    CUCASCADE_CUDA_TRY(::cudaStreamGetDevice(reader_stream.get(), &reader_device));
    rmm::cuda_set_device_raii device_guard{rmm::cuda_device_id{reader_device}};
    std::lock_guard<std::mutex> lock(reader_events_mutex);
    auto& pool = reader_event_pools[reader_device];
    recycle_completed_reader_events(pool);

    if (pool.pending_event_count == pool.events.size()) {
      pool.events.emplace_back(cudaEventDisableTiming);
    }
    pool.events[pool.pending_event_count].record(reader_stream);
    ++pool.pending_event_count;
  } catch (...) {
    // The read was already enqueued before registration. If allocating, pooling, or recording its
    // event fails, synchronizing the reader stream is the only safe fallback before propagating:
    // otherwise the caller could release the shared lock with an untracked read still in flight.
    if (reader_device >= 0) {
      rmm::cuda_set_device_raii device_guard{rmm::cuda_device_id{reader_device}};
      CUCASCADE_CUDA_TRY(::cudaStreamSynchronize(reader_stream.get()));
    } else {
      CUCASCADE_CUDA_TRY(::cudaStreamSynchronize(reader_stream.get()));
    }
    throw;
  }
}

void data_batch::reader_event_pool_map::synchronize_reader_events()
{
  std::lock_guard<std::mutex> lock(reader_events_mutex);
  std::size_t pending_event_count = 0;
  for (auto const& entry : reader_event_pools) {
    pending_event_count += entry.second.pending_event_count;
  }
  if (pending_event_count == 0) { return; }

  auto const& message =
    nvtx3::registered_string_in<libcucascade_domain>::get<wait_reader_events_message>();
  nvtx_range const wait_range{message,
                              nvtx3::payload{static_cast<std::uint64_t>(pending_event_count)}};
  for (auto& [device_id, pool] : reader_event_pools) {
    rmm::cuda_set_device_raii device_guard{rmm::cuda_device_id{device_id}};
    for (std::size_t index = 0; index < pool.pending_event_count; ++index) {
      pool.events[index].synchronize();
    }
    pool.pending_event_count = 0;
  }
}

bool data_batch::reader_event_pool_map::reader_events_complete()
{
  std::lock_guard<std::mutex> lock(reader_events_mutex);
  for (auto& [device_id, pool] : reader_event_pools) {
    rmm::cuda_set_device_raii device_guard{rmm::cuda_device_id{device_id}};
    recycle_completed_reader_events(pool);
    if (pool.pending_event_count != 0) { return false; }
  }
  return true;
}

void data_batch::reader_event_pool_map::synchronize_reader_events_no_throw() noexcept
{
  std::lock_guard<std::mutex> lock(reader_events_mutex);
  if (reader_event_pools.empty()) { return; }

  int original_device                 = -1;
  cudaError_t const get_device_status = ::cudaGetDevice(&original_device);
  bool const restore_original_device  = get_device_status == cudaSuccess;

  // Destroy every event under the device where it was created. Clearing the pools here also makes
  // the unordered_map's later member destruction independent of the caller's current device.
  for (auto& [device_id, pool] : reader_event_pools) {
    CUCASCADE_ASSERT_CUDA_SUCCESS(::cudaSetDevice(device_id));
    for (std::size_t index = 0; index < pool.pending_event_count; ++index) {
      CUCASCADE_ASSERT_CUDA_SUCCESS(::cudaEventSynchronize(pool.events[index].get()));
    }
    pool.pending_event_count = 0;
    pool.events.clear();
  }
  reader_event_pools.clear();

  if (restore_original_device) { CUCASCADE_ASSERT_CUDA_SUCCESS(::cudaSetDevice(original_device)); }
}

// ========== Static transition methods ==========

std::shared_ptr<const data_batch> data_batch::to_idle(read_only_data_batch&& accessor)
{
  std::shared_ptr<const data_batch> ptr = accessor._batch;
  {
    auto _ = std::move(accessor);
  }  // destroy accessor, releasing shared lock
  return ptr;
}

std::shared_ptr<data_batch> data_batch::to_idle(mutable_data_batch&& accessor)
{
  auto ptr = accessor._batch;
  {
    auto _ = std::move(accessor);
  }  // destroy accessor, releasing exclusive lock
  return ptr;
}

// ========== Non-static transition methods ==========

read_only_data_batch data_batch::to_read_only() const
{
  std::shared_ptr<const data_batch> self = shared_from_this();
  auto lock                              = acquire_batch_read_lock(_rw_mutex);
  return read_only_data_batch(std::move(self), std::move(lock));
}

mutable_data_batch data_batch::to_mutable()
{
  auto self = shared_from_this();
  // Drain reader events before taking the exclusive lock: a registered read may only retire
  // after CPU work that itself needs a lock on this batch, so waiting while holding the lock
  // could deadlock. Readers may record again between the drain and the acquisition, so re-check
  // under the lock and retry.
  while (true) {
    _reader_event_pools.synchronize_reader_events();
    auto lock = acquire_batch_write_lock(_rw_mutex);
    if (_reader_event_pools.reader_events_complete()) {
      return mutable_data_batch(std::move(self), std::move(lock));
    }
  }
}

std::optional<read_only_data_batch> data_batch::try_to_read_only() const
{
  std::shared_lock lock(_rw_mutex, std::try_to_lock);
  if (!lock.owns_lock()) { return std::nullopt; }
  std::shared_ptr<const data_batch> self = shared_from_this();
  return read_only_data_batch(std::move(self), std::move(lock));
}

std::optional<mutable_data_batch> data_batch::try_to_mutable()
{
  std::unique_lock lock(_rw_mutex, std::try_to_lock);
  if (!lock.owns_lock()) { return std::nullopt; }
  if (!_reader_event_pools.reader_events_complete()) { return std::nullopt; }
  auto self = shared_from_this();
  return mutable_data_batch(std::move(self), std::move(lock));
}

// ========== read_only_data_batch ==========

read_only_data_batch::read_only_data_batch(std::shared_ptr<const data_batch> parent,
                                           std::shared_lock<std::shared_mutex> lock)
  : _batch(std::move(parent)), _lock(std::move(lock))
{
  _batch->_read_only_count.fetch_add(1);
  _batch->_state.store(batch_state::read_only);
}

read_only_data_batch::read_only_data_batch(read_only_data_batch&& other) noexcept
  : _batch(std::move(other._batch)), _lock(std::move(other._lock))
{
  // other._batch is now nullptr — other's destructor will be a no-op.
  // The read_only_count does NOT change: ownership was transferred, not a new reader created.
}

read_only_data_batch::read_only_data_batch(const read_only_data_batch& other)
  : _batch(other._batch),
    _lock(other._batch ? std::shared_lock<std::shared_mutex>(other._batch->_rw_mutex)
                       : std::shared_lock<std::shared_mutex>())
{
  if (_batch) { _batch->_read_only_count.fetch_add(1); }
}

read_only_data_batch& read_only_data_batch::operator=(read_only_data_batch&& other) noexcept
{
  if (this != &other) {
    // Release the current state (same logic as destructor)
    if (_batch) {
      size_t prev = _batch->_read_only_count.fetch_sub(1);
      if (prev == 1) { _batch->_state.store(batch_state::idle); }
      // _lock will be replaced below; its destructor fires when the old _lock is overwritten,
      // releasing the shared lock. We release _lock explicitly here so the sequence is:
      // decrement count -> set state (if last) -> release lock.
      _lock.unlock();
    }
    _batch = std::move(other._batch);
    _lock  = std::move(other._lock);
  }
  return *this;
}

read_only_data_batch& read_only_data_batch::operator=(const read_only_data_batch& other)
{
  if (this != &other) {
    if (_batch) {
      size_t prev = _batch->_read_only_count.fetch_sub(1);
      if (prev == 1) { _batch->_state.store(batch_state::idle); }
      _lock.unlock();
    }
    _batch = other._batch;
    if (_batch) {
      _lock = std::shared_lock<std::shared_mutex>(_batch->_rw_mutex);
      _batch->_read_only_count.fetch_add(1);
      _batch->_state.store(batch_state::read_only);
    } else {
      _lock = std::shared_lock<std::shared_mutex>();
    }
  }
  return *this;
}

read_only_data_batch::~read_only_data_batch()
{
  if (_batch) {
    // Decrement the reader count. If we were the last reader, transition to idle.
    // NOTE: Do NOT call _lock.unlock() here — the _lock member destructor handles that.
    // The destructor body runs before member destructors, so _batch is still valid here.
    // After this function returns, _lock destructor fires first (declared after _batch,
    // destroyed in reverse order), releasing the shared lock. Then _batch destructor fires.
    size_t prev = _batch->_read_only_count.fetch_sub(1);
    if (prev == 1) { _batch->_state.store(batch_state::idle); }
  }
}

std::shared_ptr<data_batch> read_only_data_batch::clone(
  uint64_t new_batch_id, ::cuda::stream_ref stream, std::unique_ptr<idata_batch_probe> probe) const
{
  if (_batch->_data == nullptr) { throw std::runtime_error("Cannot clone: data is null"); }
  auto cloned_data = _batch->_data->clone(stream);
  return data_batch::make(
    new_batch_id, std::move(cloned_data), std::move(probe), _batch->get_properties());
}

// ========== mutable_data_batch ==========

mutable_data_batch::mutable_data_batch(std::shared_ptr<data_batch> parent,
                                       std::unique_lock<std::shared_mutex> lock)
  : _batch(std::move(parent)), _lock(std::move(lock))
{
  _batch->_state.store(batch_state::mutable_locked);
}

mutable_data_batch::mutable_data_batch(mutable_data_batch&& other) noexcept
  : _batch(std::move(other._batch)), _lock(std::move(other._lock))
{
  // other._batch is now nullptr — other's destructor will be a no-op.
}

mutable_data_batch& mutable_data_batch::operator=(mutable_data_batch&& other) noexcept
{
  if (this != &other) {
    // Release the current state (same logic as destructor)
    if (_batch) {
      _batch->_state.store(batch_state::idle);
      // Release the exclusive lock explicitly before taking ownership of the new one.
      _lock.unlock();
    }
    _batch = std::move(other._batch);
    _lock  = std::move(other._lock);
  }
  return *this;
}

mutable_data_batch::~mutable_data_batch()
{
  if (_batch) {
    // Transition state to idle. The _lock member destructor handles releasing the exclusive lock.
    _batch->_state.store(batch_state::idle);
  }
}

void mutable_data_batch::rebind_stream(::cuda::stream_ref stream)
{
  if (auto* repr = _batch->get_data()) { repr->rebind_stream(stream); }
}

std::shared_ptr<data_batch> mutable_data_batch::clone(
  uint64_t new_batch_id, ::cuda::stream_ref stream, std::unique_ptr<idata_batch_probe> probe) const
{
  if (_batch->_data == nullptr) { throw std::runtime_error("Cannot clone: data is null"); }
  auto cloned_data = _batch->_data->clone(stream);
  return data_batch::make(
    new_batch_id, std::move(cloned_data), std::move(probe), _batch->get_properties());
}

}  // namespace cucascade
