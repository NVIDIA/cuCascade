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

#include "cross_gpu_copy.hpp"

#include "batch_copy.hpp"
#include "chunk_plan.hpp"

#include <cucascade/cuda/event.hpp>
#include <cucascade/error.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/error.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/nvtx.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/aligned.hpp>
#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/cmath>
#include <cuda_runtime_api.h>
#include <nvtx3/nvtx3.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cucascade {
namespace {

using detail::source_span;
using nvtx_scope = nvtx3::scoped_range_in<libcucascade_domain>;

enum class copy_route { PEER, HOST_STAGED };

/**
 * @brief The two GPUs of a host-staged pipeline and the stream each of its legs runs on.
 */
struct copy_endpoints {
  int source_device;
  int destination_device;
  ::cuda::stream_ref source_stream;  ///< Source-to-host leg; ordered after the source's writer
  ::cuda::stream_ref target_stream;  ///< Host-to-destination leg
};

[[nodiscard]] copy_route select_route(copy_route_selection selection,
                                      int src_device,
                                      int dst_device)
{
  switch (selection) {
    case copy_route_selection::host_staged: return copy_route::HOST_STAGED;
    case copy_route_selection::peer:
      if (!memory::probe_peer_dma_works(src_device, dst_device)) {
        CUCASCADE_FAIL("peer route forced, but peer DMA from GPU " + std::to_string(src_device) +
                       " to GPU " + std::to_string(dst_device) + " failed verification");
      }
      return copy_route::PEER;
    case copy_route_selection::automatic: break;
  }
  return memory::probe_peer_dma_works(src_device, dst_device) ? copy_route::PEER
                                                              : copy_route::HOST_STAGED;
}

/**
 * @brief Drain @p stream on its owning @p device_id during unwinding so in-flight copies complete
 * before buffers or staging blocks are released.
 */
void drain_after_failure(int device_id, ::cuda::stream_ref stream) noexcept
{
  int previous_device = -1;
  bool const switched = cudaGetDevice(&previous_device) == cudaSuccess &&
                        previous_device != device_id && cudaSetDevice(device_id) == cudaSuccess;
  cudaError_t const status = cudaStreamSynchronize(stream.get());
  if (status != cudaSuccess) { std::ignore = cudaGetLastError(); }
  CUCASCADE_ASSERT_CUDA_SUCCESS(status);
  if (switched) { CUCASCADE_ASSERT_CUDA_SUCCESS(cudaSetDevice(previous_device)); }
}

/**
 * @brief Whether @p col is a childless STRING or DICTIONARY32 column (`cudf::make_empty_column`
 * produces these with 0 rows; `cudf::empty_like` in cudf 26.10 also produces childless empty
 * DICTIONARY32 columns). Non-empty ones are rejected during validation.
 */
[[nodiscard]] bool is_childless_compound(cudf::column_view const& col) noexcept
{
  cudf::type_id const id = col.type().id();
  return (id == cudf::type_id::STRING || id == cudf::type_id::DICTIONARY32) &&
         col.num_children() == 0;
}

[[nodiscard]] bool has_chars(cudf::column_view const& col) noexcept
{
  return col.type().id() == cudf::type_id::STRING && col.num_children() == 1 && col.size() > 0 &&
         col.head() != nullptr;
}

[[nodiscard]] std::size_t null_mask_bytes(cudf::column_view const& col) noexcept
{
  return col.nullable() ? static_cast<std::size_t>(cudf::num_bitmask_words(col.size())) *
                            sizeof(cudf::bitmask_type)
                        : 0;
}

[[nodiscard]] std::size_t fixed_width_bytes(cudf::column_view const& col)
{
  return (col.head() == nullptr || col.size() <= 0)
           ? 0
           : static_cast<std::size_t>(col.size()) * cudf::size_of(col.type());
}

[[nodiscard]] bool copies_children(cudf::column_view const& col) noexcept
{
  switch (col.type().id()) {
    case cudf::type_id::STRING:
    case cudf::type_id::LIST:
    case cudf::type_id::STRUCT:
    case cudf::type_id::DICTIONARY32: return true;
    default: return false;
  }
}

/**
 * @brief Pending last-offset read for a STRING column whose chars buffer size is learned on GPU.
 */
struct pending_chars_span {
  std::size_t span_index;       ///< Placeholder index in `source_table_plan::spans`
  std::byte const* offset_ptr;  ///< Device address of `offsets[col.size()]`
  std::size_t offset_width;     ///< `sizeof(int32_t)` or `sizeof(int64_t)`
};

/**
 * @brief Result of the single pre-allocation walk over the source table view.
 */
struct source_table_plan {
  std::vector<source_span> spans;
  std::vector<pending_chars_span> pending;
  std::vector<std::size_t> chars_sizes;
  std::size_t total_bytes{0};
};

/**
 * @brief Validate @p col and append its leaf buffers in the exact order `table_builder` visits
 * them.
 */
void validate_and_plan_column(cudf::column_view const& col, source_table_plan& plan)
{
  if (col.offset() != 0) {
    CUCASCADE_FAIL("copy_table_to_gpu: a sliced column view (non-zero offset) is not supported",
                   std::invalid_argument);
  }
  if (col.size() < 0) {
    CUCASCADE_FAIL("copy_table_to_gpu: negative column size", std::invalid_argument);
  }

  auto add_span = [&plan](void const* src, std::size_t size) {
    if (size > 0 && src != nullptr) {
      plan.spans.push_back({static_cast<std::byte const*>(src), size});
      plan.total_bytes += size;
    }
  };

  if (is_childless_compound(col)) {
    if (col.size() > 0) {
      CUCASCADE_FAIL(
        "copy_table_to_gpu: non-empty STRING or DICTIONARY32 column must have children",
        std::invalid_argument);
    }
    return;
  }

  switch (col.type().id()) {
    case cudf::type_id::STRING: {
      if (col.num_children() != 1) {
        CUCASCADE_FAIL("copy_table_to_gpu: STRING column must have exactly one child (offsets)",
                       std::invalid_argument);
      }
      cudf::column_view const offsets = col.child(0);
      if (offsets.offset() != 0) {
        CUCASCADE_FAIL("copy_table_to_gpu: a sliced column view (non-zero offset) is not supported",
                       std::invalid_argument);
      }
      cudf::type_id const offset_type = offsets.type().id();
      if (offset_type != cudf::type_id::INT32 && offset_type != cudf::type_id::INT64) {
        CUCASCADE_FAIL("copy_table_to_gpu: STRING offsets child must be INT32 or INT64",
                       std::invalid_argument);
      }
      if (col.size() > 0) {
        if (static_cast<std::int64_t>(offsets.size()) !=
              static_cast<std::int64_t>(col.size()) + 1 ||
            offsets.head() == nullptr) {
          CUCASCADE_FAIL(
            "copy_table_to_gpu: STRING offsets child must have size + 1 elements and non-null data",
            std::invalid_argument);
        }
      } else if (offsets.size() < 0 || offsets.size() > 1 ||
                 (offsets.size() == 1 && offsets.head() == nullptr)) {
        CUCASCADE_FAIL("copy_table_to_gpu: empty STRING offsets child must have 0 or 1 element",
                       std::invalid_argument);
      }
      break;
    }
    case cudf::type_id::LIST:
      if (col.num_children() != 2) {
        CUCASCADE_FAIL("copy_table_to_gpu: LIST column must have two children (offsets, values)",
                       std::invalid_argument);
      }
      break;
    case cudf::type_id::DICTIONARY32:
      if (col.num_children() != 2) {
        CUCASCADE_FAIL(
          "copy_table_to_gpu: DICTIONARY32 column must have two children (indices, keys)",
          std::invalid_argument);
      }
      break;
    default: break;
  }

  add_span(col.null_mask(), null_mask_bytes(col));

  if (!copies_children(col)) {
    add_span(col.head(), fixed_width_bytes(col));
    return;
  }

  if (has_chars(col)) {
    auto const offsets = col.child(0);
    auto const width =
      offsets.type().id() == cudf::type_id::INT32 ? sizeof(std::int32_t) : sizeof(std::int64_t);
    auto const last_idx  = static_cast<std::size_t>(col.size());
    auto const span_slot = plan.spans.size();
    plan.spans.push_back({static_cast<std::byte const*>(col.head()), 0});
    plan.pending.push_back(
      {.span_index   = span_slot,
       .offset_ptr   = static_cast<std::byte const*>(offsets.head()) + last_idx * width,
       .offset_width = width});
  }

  for (cudf::size_type i = 0; i < col.num_children(); ++i) {
    validate_and_plan_column(col.child(i), plan);
  }
}

[[nodiscard]] source_table_plan plan_source_table(cudf::table_view const& view)
{
  source_table_plan plan;
  for (cudf::column_view const& col : view) {
    validate_and_plan_column(col, plan);
  }
  return plan;
}

/**
 * @brief Stream on the source GPU that reads the source table, ordered after its writer once on
 * first use.
 */
class source_reader {
 public:
  explicit source_reader(gpu_table_representation const& source)
    : _source{source}, _stream{source.get_memory_space().acquire_stream()}
  {
  }

  source_reader(source_reader const&)            = delete;
  source_reader& operator=(source_reader const&) = delete;

  [[nodiscard]] gpu_table_representation const& get_source() const noexcept { return _source; }

  [[nodiscard]] ::cuda::stream_ref get_stream_without_ordering() const noexcept { return _stream; }

  [[nodiscard]] ::cuda::stream_ref get_ordered_stream()
  {
    if (!_ordered) {
      rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{_source.get_device_id()}};
      _source.wait_for_writer(_stream);
      _ordered = true;
    }
    return _stream;
  }

 private:
  gpu_table_representation const& _source;
  ::cuda::stream_ref _stream;
  bool _ordered{false};
};

/**
 * @brief Issue one batched D2H read of every pending STRING last-offset into caller-provided
 * 8-byte pinned scratch slots, then patch `plan.chars_sizes`, `plan.spans`, and `plan.total_bytes`.
 */
template <typename SlotAt>
void read_offsets_into_plan(source_reader& reader, SlotAt&& slot_at, source_table_plan& plan)
{
  std::size_t const count = plan.pending.size();
  plan.chars_sizes.reserve(count);

  batch_copy_accumulator batch;
  batch.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    batch.add(slot_at(i), plan.pending[i].offset_ptr, plan.pending[i].offset_width);
  }

  ::cuda::stream_ref const stream = reader.get_ordered_stream();
  int const src_device            = reader.get_source().get_device_id();
  try {
    rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{src_device}};
    batch.flush(stream, cudaMemcpySrcAccessOrderStream);
    stream.sync();
  } catch (...) {
    drain_after_failure(src_device, stream);
    throw;
  }

  for (std::size_t i = 0; i < count; ++i) {
    std::int64_t value       = 0;
    std::byte const* scratch = slot_at(i);
    if (plan.pending[i].offset_width == sizeof(std::int32_t)) {
      std::int32_t narrow = 0;
      std::memcpy(&narrow, scratch, sizeof(narrow));
      value = narrow;
    } else {
      std::memcpy(&value, scratch, sizeof(value));
    }
    if (value < 0) {
      CUCASCADE_FAIL("copy_table_to_gpu: STRING column has negative chars offset",
                     std::invalid_argument);
    }
    auto const chars_bytes = static_cast<std::size_t>(value);
    plan.chars_sizes.push_back(chars_bytes);
    plan.spans[plan.pending[i].span_index].size = chars_bytes;
    plan.total_bytes += chars_bytes;
  }
  std::erase_if(plan.spans, [](source_span const& span) { return span.size == 0; });
}

/**
 * @brief Peer-route chars-size readback: allocates pinned scratch on the source GPU context so
 * HOST memory_spaces are untouched and no cross-context pinned mapping is needed.
 */
void resolve_chars_sizes_on_peer(source_reader& reader, source_table_plan& plan)
{
  if (plan.pending.empty()) { return; }

  constexpr std::size_t entry_bytes = sizeof(std::int64_t);
  std::size_t const bytes           = plan.pending.size() * entry_bytes;

  // Guard outlives `scratch` so both allocation and deallocation run on the source GPU context.
  rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{reader.get_source().get_device_id()}};
  rmm::host_device_async_resource_ref pinned_mr = cudf::get_pinned_memory_resource();
  auto release                                  = [pinned_mr, bytes](void* p) mutable noexcept {
    pinned_mr.deallocate_sync(p, bytes, entry_bytes);
  };
  std::unique_ptr<void, decltype(release)> scratch{pinned_mr.allocate_sync(bytes, entry_bytes),
                                                   release};
  auto* const host = static_cast<std::byte*>(scratch.get());
  read_offsets_into_plan(
    reader, [host](std::size_t i) noexcept { return host + i * entry_bytes; }, plan);
}

/**
 * @brief Host-staged chars-size readback: stages offsets through reserved blocks from @p
 * host_space, avoiding cudf's global unreserved pinned resource.
 */
void resolve_chars_sizes_on_host_staged(source_reader& reader,
                                        memory::memory_space& host_space,
                                        source_table_plan& plan)
{
  if (plan.pending.empty()) { return; }

  auto* const pool = host_space.get_memory_resource_of<memory::Tier::HOST>();
  if (pool == nullptr) { CUCASCADE_FAIL("host-staged route needs a HOST-tier memory_space"); }

  constexpr std::size_t entry_bytes   = sizeof(std::int64_t);
  std::size_t const block_size        = pool->get_block_size();
  std::size_t const entries_per_block = block_size / entry_bytes;
  if (entries_per_block == 0) {
    CUCASCADE_FAIL("host-staged route: HOST block size is smaller than an 8-byte offset");
  }
  std::size_t const needed_blocks = ::cuda::ceil_div(plan.pending.size(), entries_per_block);
  std::size_t const reserve_bytes = needed_blocks * block_size;

  // Declared before `blocks` so `blocks` returns to `reservation` before `reservation` releases.
  std::unique_ptr<memory::reservation> reservation;
  memory::fixed_multiple_blocks_allocation blocks;
  if (reserve_bytes <= host_space.get_max_memory()) {
    reservation = host_space.make_reservation_or_null(reserve_bytes);
    if (reservation) {
      try {
        blocks = pool->allocate_multiple_blocks(reserve_bytes, reservation.get());
      } catch (std::bad_alloc const&) {
        reservation.reset();
      }
    }
  }
  if (!reservation) {
    throw memory::cucascade_out_of_memory(
      "host-staged route: HOST memory_space cannot reserve scratch for strings offsets",
      memory::MemoryError::LIMIT_EXCEEDED,
      reserve_bytes,
      pool->get_total_allocated_bytes(),
      nullptr);
  }

  read_offsets_into_plan(
    reader,
    [&blocks, entries_per_block](std::size_t i) noexcept {
      return blocks->at(i / entries_per_block).data() + (i % entries_per_block) * entry_bytes;
    },
    plan);
}

struct built_table {
  std::vector<std::unique_ptr<cudf::column>> columns;
  std::vector<std::byte*> destinations;
};

/**
 * @brief Alternates destination allocations on the peer route with `cudaMemcpyPeerAsync` into
 * already-owned columns so copies overlap later allocations without writing into an unowned column.
 */
class peer_copy_scheduler {
 public:
  peer_copy_scheduler(std::span<source_span const> spans,
                      std::vector<std::byte*> const& destinations,
                      int src_device,
                      int dst_device,
                      ::cuda::stream_ref stream) noexcept
    : _spans{spans},
      _destinations{destinations},
      _src_device{src_device},
      _dst_device{dst_device},
      _stream{stream}
  {
  }

  void mark_owned_up_to(std::size_t count) noexcept { _startable = count; }

  void on_destination_recorded()
  {
    if (_started < _startable) { start_next(); }
  }

  void flush_remaining()
  {
    while (_started < _destinations.size()) {
      start_next();
    }
  }

 private:
  void start_next()
  {
    source_span const& span = _spans[_started];
    CUCASCADE_CUDA_TRY(cudaMemcpyPeerAsync(
      _destinations[_started], _dst_device, span.src, _src_device, span.size, _stream.get()));
    ++_started;
  }

  std::span<source_span const> _spans;
  std::vector<std::byte*> const& _destinations;
  int _src_device;
  int _dst_device;
  ::cuda::stream_ref _stream;
  std::size_t _started{0};
  std::size_t _startable{0};
};

/**
 * @brief Allocates destination columns on the destination GPU without launching GPU kernels,
 * recording each non-empty destination buffer address alongside `source_table_plan::spans`.
 */
class table_builder {
 public:
  table_builder(source_table_plan const& plan,
                ::cuda::stream_ref stream,
                rmm::device_async_resource_ref mr,
                std::vector<std::byte*>& destinations,
                peer_copy_scheduler* peer_scheduler = nullptr) noexcept
    : _plan{plan},
      _stream{stream},
      _mr{mr},
      _destinations{destinations},
      _peer_scheduler{peer_scheduler}
  {
  }

  [[nodiscard]] std::unique_ptr<cudf::column> build_column(cudf::column_view const& src)
  {
    if (is_childless_compound(src)) { return cudf::make_empty_column(src.type()); }

    auto null_mask = cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, _stream, _mr);
    if (src.nullable()) {
      null_mask = cudf::create_null_mask(src.size(), cudf::mask_state::UNINITIALIZED, _stream, _mr);
      record_destination(src.null_mask(), null_mask.data(), null_mask_bytes(src));
    }
    cudf::size_type const null_count = src.nullable() ? src.null_count() : 0;

    if (!copies_children(src)) {
      rmm::device_buffer data = allocate_leaf(src.head(), fixed_width_bytes(src));
      return std::make_unique<cudf::column>(
        src.type(), src.size(), std::move(data), std::move(null_mask), null_count);
    }

    switch (src.type().id()) {
      case cudf::type_id::STRING: {
        std::size_t const chars_size = has_chars(src) ? next_chars_size() : 0;
        rmm::device_buffer chars     = allocate_leaf(src.head(), chars_size);
        auto offsets                 = build_column(src.child(0));
        return cudf::make_strings_column(
          src.size(), std::move(offsets), std::move(chars), null_count, std::move(null_mask));
      }
      case cudf::type_id::LIST: {
        auto offsets = build_column(src.child(0));
        auto values  = build_column(src.child(1));
        return cudf::make_lists_column(
          src.size(), std::move(offsets), std::move(values), null_count, std::move(null_mask));
      }
      case cudf::type_id::STRUCT: {
        std::vector<std::unique_ptr<cudf::column>> fields;
        fields.reserve(static_cast<std::size_t>(src.num_children()));
        for (cudf::size_type i = 0; i < src.num_children(); ++i) {
          fields.push_back(build_column(src.child(i)));
        }
        return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::STRUCT},
                                              src.size(),
                                              rmm::device_buffer{},
                                              std::move(null_mask),
                                              null_count,
                                              std::move(fields));
      }
      case cudf::type_id::DICTIONARY32: {
        // Child order is [0] = indices, [1] = keys; make_dictionary_column takes keys first.
        auto indices = build_column(src.child(0));
        auto keys    = build_column(src.child(1));
        return cudf::make_dictionary_column(
          std::move(keys), std::move(indices), std::move(null_mask), null_count);
      }
      default:
        CUCASCADE_FAIL(
          "copy_table_to_gpu: no rule to rebuild a column type whose children are copied");
    }
  }

 private:
  [[nodiscard]] std::size_t next_chars_size()
  {
    if (_next_chars >= _plan.chars_sizes.size()) {
      CUCASCADE_FAIL("copy_table_to_gpu: strings column without a planned chars size");
    }
    return _plan.chars_sizes[_next_chars++];
  }

  void record_destination(void const* src, void* dst, std::size_t size)
  {
    if (size == 0 || src == nullptr) { return; }
    std::size_t const i = _destinations.size();
    if (i >= _plan.spans.size() || _plan.spans[i].src != src || _plan.spans[i].size != size) {
      CUCASCADE_FAIL("copy_table_to_gpu: destination buffers do not match the planned byte stream");
    }
    _destinations.push_back(static_cast<std::byte*>(dst));
    if (_peer_scheduler != nullptr) { _peer_scheduler->on_destination_recorded(); }
  }

  [[nodiscard]] rmm::device_buffer allocate_leaf(void const* src, std::size_t size)
  {
    rmm::device_buffer buffer{size, _stream, _mr};
    record_destination(src, buffer.data(), size);
    return buffer;
  }

  source_table_plan const& _plan;
  std::size_t _next_chars{0};
  ::cuda::stream_ref _stream;
  rmm::device_async_resource_ref _mr;
  std::vector<std::byte*>& _destinations;
  peer_copy_scheduler* _peer_scheduler{nullptr};
};

[[nodiscard]] built_table build_table(cudf::table_view const& view,
                                      source_table_plan const& plan,
                                      memory::memory_space const& target,
                                      ::cuda::stream_ref target_stream)
{
  built_table out;
  out.columns.reserve(static_cast<std::size_t>(view.num_columns()));
  out.destinations.reserve(plan.spans.size());

  table_builder builder{plan, target_stream, target.get_default_allocator(), out.destinations};
  for (cudf::column_view const& col : view) {
    out.columns.push_back(builder.build_column(col));
  }
  if (out.destinations.size() != plan.spans.size()) {
    CUCASCADE_FAIL("copy_table_to_gpu: destination buffers do not match the planned byte stream");
  }
  return out;
}

/**
 * @brief Pinned HOST memory that holds the staging slots of one host-staged pipeline.
 */
class staging_memory {
 public:
  staging_memory(memory::memory_space& host_space, std::size_t slot_bytes, std::size_t max_depth)
  {
    nvtx_scope const range{"convert:gpu_to_gpu:acquire_staging"};
    auto* const pool = host_space.get_memory_resource_of<memory::Tier::HOST>();
    if (pool == nullptr) { CUCASCADE_FAIL("host-staged route needs a HOST-tier memory_space"); }
    std::size_t const block_size = pool->get_block_size();

    std::size_t held_depth = 0;
    for (std::size_t depth = max_depth; depth > 0 && !_reservation; --depth) {
      std::size_t const raw_bytes = depth * slot_bytes;
      if (raw_bytes > host_space.get_max_memory()) { continue; }
      std::size_t const bytes = rmm::align_up(raw_bytes, block_size);
      if (bytes > host_space.get_max_memory()) { continue; }
      _reservation = host_space.make_reservation_or_null(bytes);
      if (!_reservation) { continue; }
      try {
        _blocks    = pool->allocate_multiple_blocks(bytes, _reservation.get());
        held_depth = depth;
      } catch (std::bad_alloc const&) {
        _reservation.reset();
      }
    }
    if (!_reservation) {
      std::size_t const min_bytes = slot_bytes <= host_space.get_max_memory()
                                      ? rmm::align_up(slot_bytes, block_size)
                                      : slot_bytes;
      throw memory::cucascade_out_of_memory(
        "host-staged route: HOST memory_space cannot reserve and allocate one staging slot",
        memory::MemoryError::LIMIT_EXCEEDED,
        min_bytes,
        pool->get_total_allocated_bytes(),
        nullptr);
    }
    _layout =
      detail::staging_slot_layout{_blocks->get_blocks(), block_size, slot_bytes, held_depth};
  }

  [[nodiscard]] detail::staging_slot_layout const& get_layout() const noexcept { return _layout; }

 private:
  // Declared before _blocks so the blocks return to the reservation before it is released.
  std::unique_ptr<memory::reservation> _reservation;
  memory::fixed_multiple_blocks_allocation _blocks;
  detail::staging_slot_layout _layout;
};

/**
 * @brief Host-staged pipeline over a table's leaf buffers taken as one byte stream.
 */
class host_staged_pipeline {
 public:
  host_staged_pipeline(std::span<source_span const> spans,
                       detail::staging_slot_layout const& slots,
                       copy_endpoints const& endpoints)
    : _spans{spans}, _plan{spans, slots}, _depth{slots.get_depth()}, _endpoints{endpoints}
  {
    std::size_t max_pieces = 0;
    for (std::size_t c = 0; c < _plan.get_chunk_count(); ++c) {
      max_pieces = std::max(max_pieces, _plan.get_pieces(c).size());
    }
    // Pre-allocate before any async copy is submitted so fill_next / drain_next never allocate.
    _batch.reserve(max_pieces);

    _filled.reserve(_depth);
    _drained.reserve(_depth);
    {
      rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{endpoints.source_device}};
      for (std::size_t i = 0; i < _depth; ++i) {
        _filled.emplace_back();
      }
    }
    rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{endpoints.destination_device}};
    for (std::size_t i = 0; i < _depth; ++i) {
      _drained.emplace_back();
    }
  }

  [[nodiscard]] std::size_t get_chunk_count() const noexcept { return _plan.get_chunk_count(); }

  void prefill()
  {
    while (_filled_chunks < std::min(_depth, get_chunk_count())) {
      fill_next();
    }
  }

  void finish(std::span<std::byte* const> destinations)
  {
    std::size_t const chunks = get_chunk_count();
    while (_drained_chunks < chunks) {
      if (_filled_chunks == _drained_chunks) { fill_next(); }
      drain_next(destinations);
      if (_filled_chunks < chunks) { fill_next(); }
    }
    if (chunks > 0) { _drained[(chunks - 1) % _depth].synchronize(); }
  }

 private:
  void fill_next()
  {
    std::size_t const slot = _filled_chunks % _depth;
    for (detail::piece const& p : _plan.get_pieces(_filled_chunks)) {
      _batch.add(p.host, _spans[p.span].src + p.offset, p.size);
    }

    rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{_endpoints.source_device}};
    if (_filled_chunks >= _depth) { _drained[slot].wait(_endpoints.source_stream); }
    _batch.flush(_endpoints.source_stream, cudaMemcpySrcAccessOrderStream);
    _filled[slot].record(_endpoints.source_stream);
    ++_filled_chunks;
  }

  void drain_next(std::span<std::byte* const> destinations)
  {
    std::size_t const slot = _drained_chunks % _depth;
    for (detail::piece const& p : _plan.get_pieces(_drained_chunks)) {
      _batch.add(destinations[p.span] + p.offset, p.host, p.size);
    }
    _filled[slot].wait(_endpoints.target_stream);
    _batch.flush(_endpoints.target_stream, cudaMemcpySrcAccessOrderStream);
    _drained[slot].record(_endpoints.target_stream);
    ++_drained_chunks;
  }

  std::span<source_span const> _spans;
  detail::chunk_plan _plan;
  std::size_t _depth;
  copy_endpoints _endpoints;
  std::vector<cuda::cuda_event> _filled;   ///< Per slot, on the source GPU
  std::vector<cuda::cuda_event> _drained;  ///< Per slot, on the destination GPU
  batch_copy_accumulator _batch;
  std::size_t _filled_chunks{0};
  std::size_t _drained_chunks{0};
};

[[nodiscard]] memory::memory_space& find_staging_space(
  memory::memory_reservation_manager* reservation_manager, int dst_device)
{
  memory::memory_space* const host_space =
    reservation_manager != nullptr ? reservation_manager->get_host_memory_space_near_gpu(dst_device)
                                   : nullptr;
  if (host_space == nullptr) {
    CUCASCADE_FAIL("host-staged route needs a memory_reservation_manager with a HOST memory_space");
  }
  return *host_space;
}

//===----------PEER ROUTE----------===//
[[nodiscard]] std::unique_ptr<cudf::table> copy_over_peer_route(source_reader& reader,
                                                                cudf::table_view const& view,
                                                                source_table_plan& plan,
                                                                memory::memory_space const& target,
                                                                ::cuda::stream_ref target_stream)
{
  nvtx_scope const range{"convert:gpu_to_gpu:peer_route"};
  gpu_table_representation const& source = reader.get_source();
  int const src_device                   = source.get_device_id();
  int const dst_device                   = target.get_device_id();

  std::optional<nvtx_scope> plan_range{std::in_place, "convert:gpu_to_gpu:plan"};
  resolve_chars_sizes_on_peer(reader, plan);

  if (plan.spans.empty()) {
    built_table built = build_table(view, plan, target, target_stream);
    return std::make_unique<cudf::table>(std::move(built.columns));
  }

  std::vector<std::byte*> destinations;
  destinations.reserve(plan.spans.size());
  peer_copy_scheduler scheduler{plan.spans, destinations, src_device, dst_device, target_stream};
  table_builder builder{
    plan, target_stream, target.get_default_allocator(), destinations, &scheduler};

  std::vector<std::unique_ptr<cudf::column>> columns;  // Owned, finished columns
  columns.reserve(static_cast<std::size_t>(view.num_columns()));
  try {
    source.wait_for_writer(target_stream);
    for (cudf::column_view const& col : view) {
      columns.push_back(builder.build_column(col));
      scheduler.mark_owned_up_to(destinations.size());
    }
    if (destinations.size() != plan.spans.size()) {
      CUCASCADE_FAIL("copy_table_to_gpu: destination buffers do not match the planned byte stream");
    }
    plan_range.reset();
    scheduler.flush_remaining();
    target_stream.sync();
  } catch (...) {
    drain_after_failure(dst_device, target_stream);
    throw;
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

//===----------HOST-STAGED ROUTE----------===//
[[nodiscard]] std::unique_ptr<cudf::table> copy_over_host_staged_route(
  source_reader& reader,
  cudf::table_view const& view,
  source_table_plan& plan,
  memory::memory_space const& target,
  ::cuda::stream_ref target_stream,
  cross_gpu_copy_config const& config,
  memory::memory_reservation_manager* reservation_manager)
{
  nvtx_scope const range{"convert:gpu_to_gpu:host_staged_route"};
  memory::memory_space& host_space =
    find_staging_space(reservation_manager, target.get_device_id());

  {
    nvtx_scope const plan_range{"convert:gpu_to_gpu:plan"};
    resolve_chars_sizes_on_host_staged(reader, host_space, plan);
  }

  if (plan.total_bytes == 0) {
    built_table built = build_table(view, plan, target, target_stream);
    return std::make_unique<cudf::table>(std::move(built.columns));
  }

  std::size_t const staged_bytes = plan.total_bytes + detail::alignment_padding_bound(plan.spans);
  std::size_t const slot_bytes   = std::min(config.chunk_size_bytes, staged_bytes);
  std::size_t const max_chunks   = ::cuda::ceil_div(staged_bytes, slot_bytes);
  staging_memory const staging{host_space, slot_bytes, std::min(config.pipeline_depth, max_chunks)};

  built_table built;
  try {
    copy_endpoints const endpoints{.source_device      = reader.get_source().get_device_id(),
                                   .destination_device = target.get_device_id(),
                                   .source_stream      = reader.get_ordered_stream(),
                                   .target_stream      = target_stream};
    host_staged_pipeline pipeline{plan.spans, staging.get_layout(), endpoints};

    // A single chunk is filled and drained back to back in finish(): prefilling it before
    // build_table lets the fill complete early so the multi-piece drain is submitted onto an idle
    // target stream piece by piece, which runs slower on small tables.
    if (pipeline.get_chunk_count() > 1) { pipeline.prefill(); }
    built = build_table(view, plan, target, target_stream);

    nvtx_scope const pipeline_range{"convert:gpu_to_gpu:host_staged_pipeline"};
    pipeline.finish(built.destinations);
  } catch (...) {
    // Drain both legs before `built` frees destination buffers and `staging` returns HOST blocks.
    drain_after_failure(reader.get_source().get_device_id(), reader.get_stream_without_ordering());
    drain_after_failure(target.get_device_id(), target_stream);
    throw;
  }
  return std::make_unique<cudf::table>(std::move(built.columns));
}

}  // namespace

void validate_cross_gpu_copy_config(cross_gpu_copy_config const& config)
{
  if (config.chunk_size_bytes == 0) {
    CUCASCADE_FAIL("cross_gpu_copy_config: chunk_size_bytes must be positive",
                   std::invalid_argument);
  }
  if (config.pipeline_depth == 0) {
    CUCASCADE_FAIL("cross_gpu_copy_config: pipeline_depth must be at least 1",
                   std::invalid_argument);
  }
  if (config.pipeline_depth > std::numeric_limits<std::size_t>::max() / config.chunk_size_bytes) {
    CUCASCADE_FAIL("cross_gpu_copy_config: chunk_size_bytes x pipeline_depth overflows",
                   std::invalid_argument);
  }
}

std::unique_ptr<cudf::table> copy_table_to_gpu(
  gpu_table_representation const& source,
  memory::memory_space const& target,
  ::cuda::stream_ref target_stream,
  cross_gpu_copy_config const& config,
  memory::memory_reservation_manager* reservation_manager)
{
  cudf::table_view const view = source.get_table_view();
  source_table_plan plan      = plan_source_table(view);

  int const dst_device   = target.get_device_id();
  copy_route const route = select_route(config.route, source.get_device_id(), dst_device);

  source_reader reader{source};
  rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{dst_device}};
  if (route == copy_route::PEER) {
    return copy_over_peer_route(reader, view, plan, target, target_stream);
  }
  return copy_over_host_staged_route(
    reader, view, plan, target, target_stream, config, reservation_manager);
}

}  // namespace cucascade
