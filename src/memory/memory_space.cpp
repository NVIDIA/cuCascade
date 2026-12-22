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

#include <cucascade/cuda/stream.hpp>
#include <cucascade/error.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/disk_access_limiter.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/null_device_memory_resource.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <cucascade/utils/overloaded.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream_pool.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/cuda_async_view_memory_resource.hpp>

#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <variant>

namespace cucascade {

namespace memory {
namespace {

using nvtx_range = nvtx3::scoped_range_in<libcucascade_domain>;

struct wait_reservation_message {
  static constexpr char const* message{"wait:reservation"};
};

class fixed_size_host_resource_ref {
 public:
  explicit fixed_size_host_resource_ref(fixed_size_host_memory_resource& resource)
    : resource_(&resource)
  {
  }

  void* allocate(::cuda::stream_ref stream,
                 std::size_t bytes,
                 std::size_t alignment = alignof(std::max_align_t))
  {
    return resource_->allocate(stream, bytes, alignment);
  }

  void deallocate(::cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = alignof(std::max_align_t)) noexcept
  {
    resource_->deallocate(stream, ptr, bytes, alignment);
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment = alignof(std::max_align_t))
  {
    return resource_->allocate_sync(bytes, alignment);
  }

  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = alignof(std::max_align_t)) noexcept
  {
    resource_->deallocate_sync(ptr, bytes, alignment);
  }

  bool operator==(fixed_size_host_resource_ref const& other) const noexcept
  {
    return resource_ == other.resource_;
  }

  friend void get_property(fixed_size_host_resource_ref const&,
                           cuda::mr::device_accessible) noexcept
  {
  }

 private:
  fixed_size_host_memory_resource* resource_;
};

}  // namespace

//===----------------------------------------------------------------------===//
// memory_space Implementation
//===----------------------------------------------------------------------===//

memory_space::memory_space(const gpu_memory_space_config& config)
  : _id(config.tier(), config.device_id),
    _capacity(config.memory_capacity),
    _memory_limit(config.reservation_limit()),
    _start_downgrading_memory_threshold(config.downgrade_trigger_threshold()),
    _stop_downgrading_memory_threshold(config.downgrade_stop_threshold()),
    _stream_pool{[&]() -> std::unique_ptr<rmm::cuda_stream_pool> {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id(config.device_id)};
      return std::make_unique<rmm::cuda_stream_pool>(16, rmm::cuda_stream::flags::non_blocking);
    }()}
{
  if (config.mr_factory_fn) {
    _allocator = config.mr_factory_fn(config.device_id, config.memory_capacity);
  } else {
    rmm::cuda_set_device_raii set_device(rmm::cuda_device_id{config.device_id});
    _allocator = cuda::mr::any_resource<cuda::mr::device_accessible>(
      rmm::mr::cuda_async_memory_resource(config.memory_capacity));
  }

  // The reservation adaptor recovers the CUDA memory pool handle (used for OOM
  // diagnostics) from the upstream resource itself, so it works regardless of
  // whether the allocator came from a factory or the default path above.
  _reservation_allocator = std::make_unique<reservation_aware_resource_adaptor>(
    _id,
    rmm::device_async_resource_ref(_allocator),
    _memory_limit,
    _capacity,
    nullptr,
    nullptr,
    config.per_stream_reservation
      ? reservation_aware_resource_adaptor::AllocationTrackingScope::PER_STREAM
      : reservation_aware_resource_adaptor::AllocationTrackingScope::PER_THREAD);
}

memory_space::memory_space(const host_memory_space_config& config)
  : _id(config.tier(), config.numa_id),
    _capacity(config.memory_capacity),
    _memory_limit(config.reservation_limit()),
    _start_downgrading_memory_threshold(config.downgrade_trigger_threshold()),
    _stop_downgrading_memory_threshold(config.downgrade_stop_threshold()),
    _allocator(config.mr_factory_fn
                 ? config.mr_factory_fn(config.numa_id, config.memory_capacity)
                 : make_default_host_memory_resource(
                     config.numa_id, config.memory_capacity, config.make_portable))
{
  _reservation_allocator =
    std::make_unique<fixed_size_host_memory_resource>(_id.device_id,
                                                      rmm::device_async_resource_ref(_allocator),
                                                      _memory_limit,
                                                      _capacity,
                                                      config.block_size,
                                                      config.pool_size,
                                                      config.initial_number_pools,
                                                      config.initial_pool_threads);
  auto& host_allocator =
    std::get<std::unique_ptr<fixed_size_host_memory_resource>>(_reservation_allocator);
  _reservation_allocator_resource.emplace(fixed_size_host_resource_ref{*host_allocator});
  // Register so cross-tier code paths (e.g. representation_converter's
  // peer-DMA-broken host-staging branch) can borrow blocks from this pool
  // instead of calling cudaHostAlloc per transfer.
  register_host_pool(config.numa_id, host_allocator.get());
}

memory_space::memory_space(const disk_memory_space_config& config)
  : _id(config.tier(), config.disk_id),
    _capacity(config.memory_capacity),
    _memory_limit(config.reservation_limit()),
    _start_downgrading_memory_threshold(config.downgrade_trigger_threshold()),
    _stop_downgrading_memory_threshold(config.downgrade_stop_threshold()),
    _allocator(null_device_memory_resource{}),
    _allow_gds(config.allow_gds),
    _io_context(config.io_context)
{
  if (config.mount_paths.empty()) {
    throw std::invalid_argument("Mount path must be provided for disk memory space");
  }
  _reservation_allocator =
    std::make_unique<disk_access_limiter>(_id, _memory_limit, _capacity, config.mount_paths);
}

memory_space::memory_space(const remote_memory_space_config& config)
  : _id(config.tier(), config.remote_id),
    _capacity(config.memory_capacity),
    _memory_limit(config.reservation_limit()),
    _start_downgrading_memory_threshold(config.downgrade_trigger_threshold()),
    _stop_downgrading_memory_threshold(config.downgrade_stop_threshold()),
    _allocator(null_device_memory_resource{}),
    _io_context(config.io_context)
{
  // Like DISK, the limiter only counts the bytes of reservations in flight; its "mount path"
  // holds the object prefix.
  _reservation_allocator = std::make_unique<disk_access_limiter>(
    _id, _memory_limit, _capacity, validate_remote_uri_prefix(config.uri_prefix));
}

memory_space::~memory_space()
{
  // Unregister this memory_space's HOST pool from the cross-tier registry.
  // No-op for non-HOST tiers and for any partially-constructed instance whose
  // _reservation_allocator never received a fixed_size_host_memory_resource.
  if (_id.tier == Tier::HOST) {
    if (auto* host_alloc =
          std::get_if<std::unique_ptr<fixed_size_host_memory_resource>>(&_reservation_allocator)) {
      unregister_host_pool(_id.device_id, host_alloc->get());
    }
  }
}

bool memory_space::operator==(const memory_space& other) const { return _id == other.get_id(); }

bool memory_space::operator!=(const memory_space& other) const { return !(*this == other); }

memory_space_id memory_space::get_id() const noexcept { return _id; }

Tier memory_space::get_tier() const noexcept { return _id.tier; }

int memory_space::get_device_id() const noexcept { return _id.device_id; }

std::unique_ptr<reservation> memory_space::make_reservation_or_null(
  size_t size, std::optional<size_t> expected_residual)
{
  std::unique_ptr<reserved_arena> arena = std::visit(
    utils::overloaded{
      [&](std::unique_ptr<disk_access_limiter>& mr) {
        return mr->reserve(size, _notification_channel->get_notifier(), expected_residual);
      },
      [&](std::unique_ptr<reservation_aware_resource_adaptor>& mr) {
        return mr->reserve(size, _notification_channel->get_notifier(), expected_residual);
      },
      [&](std::unique_ptr<fixed_size_host_memory_resource>& mr) {
        return mr->reserve(size, _notification_channel->get_notifier(), expected_residual);
      }},
    _reservation_allocator);
  if (arena == nullptr) return nullptr;
  return reservation::create(*this, std::move(arena));
}

std::unique_ptr<reservation> memory_space::make_reservation_upto(
  size_t size, std::optional<size_t> expected_residual)
{
  std::unique_ptr<reserved_arena> arena = std::visit(
    utils::overloaded{
      [&](std::unique_ptr<disk_access_limiter>& mr) {
        return mr->reserve_upto(size, _notification_channel->get_notifier(), expected_residual);
      },
      [&](std::unique_ptr<reservation_aware_resource_adaptor>& mr) {
        return mr->reserve_upto(size, _notification_channel->get_notifier(), expected_residual);
      },
      [&](std::unique_ptr<fixed_size_host_memory_resource>& mr) {
        return mr->reserve_upto(size, _notification_channel->get_notifier(), expected_residual);
      }},
    _reservation_allocator);
  return reservation::create(*this, std::move(arena));
}

std::unique_ptr<reservation> memory_space::make_reservation(size_t size,
                                                            std::optional<size_t> expected_residual)
{
  std::unique_ptr<reservation> res = make_reservation_or_null(size, expected_residual);
  if (res) { return res; }

  auto const& message =
    nvtx3::registered_string_in<libcucascade_domain>::get<wait_reservation_message>();
  nvtx_range const wait_range{message, nvtx3::payload{static_cast<std::uint64_t>(size)}};
  // Retry once the waiter exists, so a release after the first attempt is not missed.
  notification_channel::scoped_waiter waiter(*_notification_channel);
  res = make_reservation_or_null(size, expected_residual);
  while (!res) {
    auto status = waiter.wait();
    if (status == notification_channel::wait_status::SHUTDOWN) { return nullptr; }
    if (status == notification_channel::wait_status::IDLE) {
      return make_reservation_upto(size, expected_residual);
    }
    res = make_reservation_or_null(size, expected_residual);
  }
  return res;
}

::cuda::stream_ref memory_space::acquire_stream() const
{
  if (!_stream_pool) {
    throw std::runtime_error("Stream pool is not available for non-GPU memory spaces");
  }
  return _stream_pool->get_stream();
}

std::size_t memory_space::get_active_reservation_count() const
{
  return std::visit(
    utils::overloaded{[&](const std::unique_ptr<disk_access_limiter>& mr) {
                        return mr->get_active_reservation_count();
                      },
                      [&](const std::unique_ptr<reservation_aware_resource_adaptor>& mr) {
                        return mr->get_active_reservation_count();
                      },
                      [&](const std::unique_ptr<fixed_size_host_memory_resource>& mr) {
                        return mr->get_active_reservation_count();
                      }},
    _reservation_allocator);
}

// Downgrade decisions measure projected persistent memory: unclaimed resident bytes plus the
// residual bytes active reservations are expected to leave alive after release. Transient scratch
// inside active reservations is excluded so large task working-set reservations do not cause the
// periodic monitor to evict unrelated resident data.
bool memory_space::should_downgrade_memory() const
{
  auto const unclaimed = get_total_unclaimed_bytes();
  auto const residual  = get_expected_residual_reserved_bytes();
  auto const pressure  = (std::numeric_limits<size_t>::max() - unclaimed < residual)
                           ? std::numeric_limits<size_t>::max()
                           : unclaimed + residual;
  return pressure >= _start_downgrading_memory_threshold;
}

bool memory_space::should_stop_downgrading_memory() const
{
  auto const unclaimed = get_total_unclaimed_bytes();
  auto const residual  = get_expected_residual_reserved_bytes();
  auto const pressure  = (std::numeric_limits<size_t>::max() - unclaimed < residual)
                           ? std::numeric_limits<size_t>::max()
                           : unclaimed + residual;
  return pressure <= _stop_downgrading_memory_threshold;
}

size_t memory_space::get_amount_to_downgrade() const
{
  auto const unclaimed = get_total_unclaimed_bytes();
  auto const residual  = get_expected_residual_reserved_bytes();
  auto const pressure  = (std::numeric_limits<size_t>::max() - unclaimed < residual)
                           ? std::numeric_limits<size_t>::max()
                           : unclaimed + residual;
  if (pressure <= _stop_downgrading_memory_threshold) { return 0; }
  return pressure - _stop_downgrading_memory_threshold;
}

size_t memory_space::get_available_memory(::cuda::stream_ref stream) const
{
  return std::visit(
    utils::overloaded{
      [&](const std::unique_ptr<disk_access_limiter>& mr) { return mr->get_available_memory(); },
      [&](const std::unique_ptr<reservation_aware_resource_adaptor>& mr) {
        return mr->get_available_memory(stream);
      },
      [&](const std::unique_ptr<fixed_size_host_memory_resource>& mr) {
        return mr->get_available_memory();
      }},
    _reservation_allocator);
}

size_t memory_space::get_available_memory() const
{
  return std::visit(
    utils::overloaded{
      [&](const std::unique_ptr<disk_access_limiter>& mr) { return mr->get_available_memory(); },
      [](const std::unique_ptr<reservation_aware_resource_adaptor>& mr) {
        return mr->get_available_memory();
      },
      [](const std::unique_ptr<fixed_size_host_memory_resource>& mr) {
        return mr->get_available_memory();
      }},
    _reservation_allocator);
}

size_t memory_space::get_total_reserved_memory() const
{
  return std::visit(
    utils::overloaded{[&](const std::unique_ptr<disk_access_limiter>& mr) {
                        return mr->get_total_reserved_bytes();
                      },
                      [](const std::unique_ptr<reservation_aware_resource_adaptor>& mr) {
                        return mr->get_total_reserved_bytes();
                      },
                      [](const std::unique_ptr<fixed_size_host_memory_resource>& mr) {
                        return mr->get_total_reserved_bytes();
                      }},
    _reservation_allocator);
}

size_t memory_space::get_total_allocated_bytes() const
{
  return std::visit(
    utils::overloaded{[](const std::unique_ptr<disk_access_limiter>& mr) {
                        return mr->get_total_allocated_bytes();
                      },
                      [](const std::unique_ptr<reservation_aware_resource_adaptor>& mr) {
                        return mr->get_total_allocated_bytes();
                      },
                      [](const std::unique_ptr<fixed_size_host_memory_resource>& mr) {
                        return mr->get_total_allocated_bytes();
                      }},
    _reservation_allocator);
}

size_t memory_space::get_total_materialized_bytes() const
{
  return std::visit(
    utils::overloaded{[](const std::unique_ptr<disk_access_limiter>& mr) {
                        return mr->get_total_materialized_bytes();
                      },
                      [](const std::unique_ptr<reservation_aware_resource_adaptor>& mr) {
                        return mr->get_total_materialized_bytes();
                      },
                      [](const std::unique_ptr<fixed_size_host_memory_resource>& mr) {
                        return mr->get_total_materialized_bytes();
                      }},
    _reservation_allocator);
}

size_t memory_space::get_total_unclaimed_bytes() const
{
  return std::visit(
    utils::overloaded{[](const std::unique_ptr<disk_access_limiter>& mr) {
                        return mr->get_total_unclaimed_bytes();
                      },
                      [](const std::unique_ptr<reservation_aware_resource_adaptor>& mr) {
                        return mr->get_total_unclaimed_bytes();
                      },
                      [](const std::unique_ptr<fixed_size_host_memory_resource>& mr) {
                        return mr->get_total_unclaimed_bytes();
                      }},
    _reservation_allocator);
}

size_t memory_space::get_expected_residual_reserved_bytes() const
{
  return std::visit(
    utils::overloaded{[](const std::unique_ptr<disk_access_limiter>& mr) {
                        return mr->get_expected_residual_reserved_bytes();
                      },
                      [](const std::unique_ptr<reservation_aware_resource_adaptor>& mr) {
                        return mr->get_expected_residual_reserved_bytes();
                      },
                      [](const std::unique_ptr<fixed_size_host_memory_resource>& mr) {
                        return mr->get_expected_residual_reserved_bytes();
                      }},
    _reservation_allocator);
}

size_t memory_space::get_max_memory() const noexcept { return _memory_limit; }

rmm::device_async_resource_ref memory_space::get_default_allocator() const noexcept
{
  return std::visit(
    utils::overloaded{
      [&](const std::unique_ptr<reservation_aware_resource_adaptor>& mr) {
        return rmm::device_async_resource_ref{const_cast<reservation_aware_resource_adaptor&>(*mr)};
      },
      [&](const std::unique_ptr<fixed_size_host_memory_resource>&) {
        return rmm::device_async_resource_ref{
          const_cast<cuda::mr::any_resource<cuda::mr::device_accessible>&>(
            *_reservation_allocator_resource)};
      },
      [&](const std::unique_ptr<disk_access_limiter>&) {
        return rmm::device_async_resource_ref{
          const_cast<cuda::mr::any_resource<cuda::mr::device_accessible>&>(_allocator)};
      }},
    _reservation_allocator);
}

const chunked_resource_info* memory_space::get_chunked_resource_info() const noexcept
{
  const chunked_resource_info* result = nullptr;
  std::visit(
    [&result](const auto& ptr) {
      using held_type = std::remove_reference_t<decltype(*ptr)>;
      if constexpr (std::is_base_of_v<chunked_resource_info, held_type>) {
        if (ptr != nullptr) { result = static_cast<const chunked_resource_info*>(ptr.get()); }
      }
    },
    _reservation_allocator);
  return result;
}

std::string_view memory_space::get_disk_mount_path() const
{
  if (_id.tier != Tier::DISK) {
    throw std::logic_error("get_disk_mount_path called on non-DISK memory space");
  }
  auto& limiter = std::get<std::unique_ptr<disk_access_limiter>>(_reservation_allocator);
  return limiter->get_mount_path();
}

bool memory_space::allow_gds() const
{
  if (_id.tier != Tier::DISK) {
    throw std::logic_error("allow_gds called on non-DISK memory space");
  }
  return _allow_gds;
}

std::string_view memory_space::get_remote_uri_prefix() const
{
  if (_id.tier != Tier::REMOTE) {
    throw std::logic_error("get_remote_uri_prefix called on non-REMOTE memory space");
  }
  auto& limiter = std::get<std::unique_ptr<disk_access_limiter>>(_reservation_allocator);
  return limiter->get_mount_path();
}

namespace {

/// The tiers whose spaces are served by an io context.
[[nodiscard]] bool has_io_context(Tier tier) noexcept
{
  return tier == Tier::DISK || tier == Tier::REMOTE;
}

}  // namespace

std::shared_ptr<io::ioctx> memory_space::get_io_context() const
{
  if (!has_io_context(_id.tier)) {
    throw std::logic_error(
      "get_io_context called on a memory space that is neither DISK nor REMOTE");
  }
  std::lock_guard<std::mutex> lock(_io_context_mutex);
  return _io_context;
}

void memory_space::set_io_context(std::shared_ptr<io::ioctx> context)
{
  if (!has_io_context(_id.tier)) {
    throw std::logic_error(
      "set_io_context called on a memory space that is neither DISK nor REMOTE");
  }
  if (!context) { throw std::invalid_argument("io context must not be null"); }
  std::shared_ptr<io::ioctx> previous;
  {
    std::lock_guard<std::mutex> lock(_io_context_mutex);
    previous = std::exchange(_io_context, std::move(context));
  }
  // `previous` is released here, outside the lock: if this was its last reference, tearing it
  // down joins its reactor threads, which must not happen while holding the space's lock.
}

void memory_space::set_io_executor(io::file::io_executor* executor, int store, bool gds)
{
  if (!has_io_context(_id.tier)) {
    throw std::logic_error(
      "set_io_executor called on a memory space that is neither DISK nor REMOTE");
  }
  _io_store.store(store, std::memory_order_release);
  _io_gds.store(gds, std::memory_order_release);
  _io_executor.store(executor, std::memory_order_release);
}

std::shared_ptr<io::ioctx> memory_space::get_or_init_io_context(
  const std::function<std::shared_ptr<io::ioctx>()>& make_default) const
{
  if (!has_io_context(_id.tier)) {
    throw std::logic_error(
      "get_or_init_io_context called on a memory space that is neither DISK nor REMOTE");
  }
  std::lock_guard<std::mutex> lock(_io_context_mutex);
  if (!_io_context) {
    auto context = make_default ? make_default() : nullptr;
    if (!context) {
      throw std::runtime_error(
        "get_or_init_io_context: the default io context factory returned null");
    }
    _io_context = std::move(context);
  }
  return _io_context;
}

std::string memory_space::to_string() const
{
  std::ostringstream oss;
  oss << "memory_space(tier=";
  switch (_id.tier) {
    case Tier::GPU: oss << "GPU"; break;
    case Tier::HOST: oss << "HOST"; break;
    case Tier::DISK: oss << "DISK"; break;
    case Tier::REMOTE: oss << "REMOTE"; break;
    default: oss << "UNKNOWN"; break;
  }
  oss << ", device_id=" << _id.device_id << ", limit=" << _memory_limit << ")";
  return oss.str();
}

void memory_space::shutdown()
{
  if (_notification_channel) { _notification_channel->shutdown(); }
}

//===----------------------------------------------------------------------===//
// memory_space_hash Implementation
//===----------------------------------------------------------------------===//

size_t memory_space_hash::operator()(const memory_space& ms) const
{
  return std::hash<int>{}(static_cast<int>(ms.get_tier())) ^
         (std::hash<size_t>{}(static_cast<size_t>(ms.get_device_id())) << 1);
}

}  // namespace memory
}  // namespace cucascade
