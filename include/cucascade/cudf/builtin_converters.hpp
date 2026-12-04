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

#pragma once

#include <cucascade/data/representation_converter.hpp>

#include <cstddef>

namespace cucascade {

namespace memory {
class memory_reservation_manager;
}  // namespace memory

/**
 * @brief Which copy route the cross-GPU converter uses to move a gpu_table_representation to
 * another GPU.
 */
enum class copy_route_selection {
  /**
   * @brief Use the peer route when cucascade::memory::probe_peer_dma_works() verifies the
   * source-to-destination direction, and the host-staged route otherwise.
   */
  automatic,
  /**
   * @brief Always use the peer route; a conversion between GPUs whose peer DMA fails verification
   * throws cucascade::logic_error instead of copying.
   */
  peer,
  /**
   * @brief Always use the host-staged pipeline, even between GPUs with working peer DMA.
   */
  host_staged,
};

/**
 * @brief Tuning for the cross-GPU (GPU -> GPU) converter registered by
 * register_builtin_converters().
 *
 * The host-staged pipeline moves a table's leaf buffers as one byte stream cut into chunks of
 * chunk_size_bytes across pipeline_depth pinned staging slots, overlapping source-to-host and
 * host-to-destination transfers. Each host-staged conversion reserves its staging slots from the
 * HOST memory_space paired with the destination GPU in the memory_reservation_manager supplied to
 * register_builtin_converters() (falling back to the first configured HOST space when no local HOST
 * space exists). When the reservation or backing allocation fails, the conversion retries with
 * fewer slots down to one and throws cucascade::memory::cucascade_out_of_memory without waiting if
 * even one slot does not fit. A host-staged conversion registered without a
 * memory_reservation_manager, or whose manager has no HOST memory_space, throws
 * cucascade::logic_error.
 *
 * chunk_size_bytes and pipeline_depth must both be positive and their product must not overflow
 * std::size_t.
 */
struct cross_gpu_copy_config {
  static constexpr std::size_t default_chunk_size_bytes = 8ULL << 20;  ///< Default chunk size
  static constexpr std::size_t default_pipeline_depth   = 4;           ///< Default staging slots

  std::size_t chunk_size_bytes{default_chunk_size_bytes};       ///< Bytes per chunk
  std::size_t pipeline_depth{default_pipeline_depth};           ///< Staging slots per conversion
  copy_route_selection route{copy_route_selection::automatic};  ///< Copy route override
};

/**
 * @brief Initialize the cudf-backed built-in representation converters without a reservation
 * manager for host-staged cross-GPU copies.
 *
 * Registers converters between all supported cudf-backed representation types (GPU, HOST, DISK).
 * Disk converters perform their I/O through the io context of the DISK memory_space
 * (memory_space::get_io_context()), resolved at conversion time, so each disk memory_space can use
 * a different io stack; a space without one adopts a process-shared default, cuFile on a mount
 * that supports GPUDirect Storage and uring otherwise (see resolve_disk_io_context() in
 * cucascade/cudf/disk_io_context.hpp).
 *
 * Ordering: a converter reading a GPU source orders its reads after the source's writer event
 * (idata_representation::get_writer_event()); callers must not rely on the caller's stream for
 * that ordering. Writes enqueued after the last record_writer_event() are not covered, on any
 * stream, so a writer must record before converting. Without a writer event the converter
 * synchronizes the source device. A GPU result carries its own writer event, which readers on
 * other streams wait on.
 *
 * The cross-GPU converter uses a default-constructed cross_gpu_copy_config and rejects sliced
 * source column views (non-zero offset) with std::invalid_argument. Because no
 * memory_reservation_manager is supplied, cross-GPU conversions succeed over the peer route and
 * throw cucascade::logic_error if the host-staged route is needed. Prefer the overload accepting a
 * memory_reservation_manager when multi-GPU host staging may be used.
 *
 * @param registry The converter registry to register converters with.
 */
void register_builtin_converters(representation_converter_registry& registry);

/**
 * @brief Initialize the cudf-backed built-in representation converters with @p config and without a
 * reservation manager for host-staged cross-GPU copies.
 *
 * Same as register_builtin_converters(representation_converter_registry&), using @p config for the
 * cross-GPU converter. Any conversion that selects the host-staged route throws
 * cucascade::logic_error because no `memory_reservation_manager` is supplied.
 *
 * @param registry The converter registry to register converters with.
 * @param config Copy route and host-staged pipeline settings for the cross-GPU converter.
 * @throws std::invalid_argument if @p config is invalid (see cross_gpu_copy_config).
 */
void register_builtin_converters(representation_converter_registry& registry,
                                 cross_gpu_copy_config const& config);

/**
 * @brief Initialize the cudf-backed built-in representation converters, supplying @p
 * reservation_manager for host-staged cross-GPU copies.
 *
 * Same as register_builtin_converters(representation_converter_registry&), using @p config and
 * borrowing @p reservation_manager so host-staged cross-GPU conversions reserve staging memory from
 * the HOST memory_space paired with the destination GPU. @p reservation_manager must outlive any
 * cross-GPU conversion performed through @p registry.
 *
 * @param registry The converter registry to register converters with.
 * @param reservation_manager Manager providing HOST staging spaces; borrowed by @p registry.
 * @param config Copy route and host-staged pipeline settings for the cross-GPU converter.
 * @throws std::invalid_argument if @p config is invalid (see cross_gpu_copy_config).
 */
void register_builtin_converters(representation_converter_registry& registry,
                                 memory::memory_reservation_manager& reservation_manager,
                                 cross_gpu_copy_config const& config = {});

}  // namespace cucascade
