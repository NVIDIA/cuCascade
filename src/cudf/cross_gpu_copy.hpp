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

#pragma once

/**
 * @file cross_gpu_copy.hpp
 * @brief Copies a gpu_table_representation's table to another GPU over the peer route or the
 * host-staged pipeline.
 *
 * Used by the GPU -> GPU converter that register_builtin_converters() registers.
 */

#include <cucascade/cuda/stream.hpp>
#include <cucascade/cudf/builtin_converters.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <cudf/table/table.hpp>

#include <memory>

namespace cucascade {

namespace memory {
class memory_reservation_manager;
}  // namespace memory

/**
 * @brief Throw std::invalid_argument unless @p config is usable, as cross_gpu_copy_config defines.
 *
 * @param config Settings to check
 */
void validate_cross_gpu_copy_config(cross_gpu_copy_config const& config);

/**
 * @brief Copy @p source's table into new buffers on @p target's GPU.
 *
 * Validates the entire source column tree in a single pass before any GPU read, allocation, or copy
 * is issued. Strings chars sizes are learned through one batched device-to-host read followed by a
 * single planning sync; on the host-staged route that read uses reserved pinned scratch from the
 * selected HOST memory_space, and on the peer route it allocates under the source GPU context so
 * HOST tier reservations stay untouched.
 *
 * Every copy has completed when this returns, so the caller may free @p source immediately. On any
 * exception no copy remains in flight when the exception leaves, and destination buffers and HOST
 * staging blocks are freed only after the streams touching them have been drained.
 *
 * @param source Table to copy; must live on a different GPU than @p target.
 * @param target GPU memory_space whose default allocator provides the destination buffers.
 * @param target_stream Stream on @p target's device that allocates and writes the destination
 * buffers.
 * @param config Copy route and host-staged pipeline settings, already validated.
 * @param reservation_manager Optional manager providing HOST staging spaces for the host-staged
 * route; may be nullptr when the peer route is used.
 * @return The copied table on @p target's device.
 * @throws std::invalid_argument if @p source contains a sliced column view (non-zero offset) or a
 * malformed STRING, LIST, or DICTIONARY32 column.
 * @throws cucascade::logic_error if the peer route is forced and peer DMA fails verification, or if
 * the host-staged route is selected and @p reservation_manager is nullptr or has no HOST
 * memory_space.
 * @throws cucascade::memory::cucascade_out_of_memory if HOST staging or destination GPU memory
 * cannot be reserved and allocated.
 * @throws cucascade::cuda_error if a CUDA runtime call fails.
 */
[[nodiscard]] std::unique_ptr<cudf::table> copy_table_to_gpu(
  gpu_table_representation const& source,
  memory::memory_space const& target,
  ::cuda::stream_ref target_stream,
  cross_gpu_copy_config const& config,
  memory::memory_reservation_manager* reservation_manager);

}  // namespace cucascade
