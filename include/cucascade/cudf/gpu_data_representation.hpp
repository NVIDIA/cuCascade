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

#include <cucascade/cuda/stream.hpp>
#include <cucascade/data/common.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <cuda_runtime.h>

#include <any>
#include <cstddef>
#include <memory>
#include <optional>
#include <variant>

namespace cucascade {

/**
 * @brief Data representation for a table being stored in GPU memory.
 *
 * This class currently represents a table just as a cuDF table along with the allocation where the
 * cudf's table data actually resides. The primary purpose for this is that the table can be
 * directly passed to cuDF APIs for processing without any additional copying while the underlying
 * memory is still owned/tracked by our memory allocator.
 *
 * The constructors, make_written_on(), copy_written_on(), and record_writer_event() record a
 * writer event (see get_writer_event()) on the stream that last wrote the table. A constructor
 * given a null writer stream handle records none because the writer is unknown, and until
 * record_writer_event() is called, wait_for_writer() synchronizes the whole device returned by
 * get_device_id(). Every reader in this class and in the converters registered by
 * register_builtin_converters() calls wait_for_writer() before reading, so they all synchronize the
 * device with an unknown writer. That synchronization waits for all work on the device, including
 * unrelated work and work that itself waits on the calling thread, so a caller holding up such work
 * deadlocks. Callers should therefore pass the actual writer stream, which avoids both the stall
 * and the hang, and pass the legacy default stream (`cudaStreamLegacy`) only when the writes really
 * were enqueued on it: an event recorded there does not cover work on *non-blocking* streams, and
 * it makes every later reader wait for all work on the *blocking* streams of that device.
 *
 * Except for the reader stream of wait_for_writer(), every stream that a member function records
 * an event on, waits on, copies on, or binds buffers to must belong to the device returned by
 * get_device_id(), and a null stream handle names the default stream of the calling thread's
 * current device. On a mismatch, the member function throws cucascade::logic_error before it
 * enqueues work or changes state. Member functions that allocate do so on that device, whichever
 * device is current.
 *
 * TODO: Once the GPU memory resource is implemented, replace the allocation type from
 * IAllocatedMemory to the concrete type returned by the GPU memory allocator.
 */
class gpu_table_representation : public idata_representation {
 public:
  /**
   * @brief Construct a new gpu_table_representation object.
   *
   * @pre Every allocation in @p table lives on the device of @p memory_space.
   *
   * @param table Unique pointer to the cuDF table with the data (ownership is transferred only on
   * success)
   * @param memory_space The memory space where the GPU table resides
   * @param writer_stream The stream on which @p table's data was last written, or a null handle if
   * the writer is unknown
   * @throws cucascade::logic_error if @p table is null
   * @throws cucascade::logic_error if @p writer_stream is not null and belongs to a different CUDA
   * device, in which case @p table is left untouched
   * @throws cucascade::cuda_error if a CUDA runtime call fails
   */
  gpu_table_representation(std::unique_ptr<cudf::table>&& table,
                           cucascade::memory::memory_space& memory_space,
                           ::cuda::stream_ref writer_stream);

  /**
   * @brief Construct a new gpu_table_representation object from a cudf::table_view.
   *
   * @pre Every allocation viewed by @p table_view lives on the device of @p memory_space.
   *
   * @param table_view View of the cuDF table (data ownership lives in @p owner)
   * @tparam Owner The type of the owner of the cuDF table (e.g., a specific operator or component)
   * @param owner Owner of the underlying data (transferred via std::any storage)
   * @param alloc_size Allocation size in bytes for the data
   * @param memory_space The memory space where the GPU table resides
   * @param writer_stream The stream on which @p table_view's data was last written, or a null
   * handle if the writer is unknown
   * @throws cucascade::logic_error if @p writer_stream is not null and belongs to a different CUDA
   * device, in which case @p owner is left untouched
   * @throws cucascade::cuda_error if a CUDA runtime call fails
   */
  template <typename Owner>
  gpu_table_representation(cudf::table_view table_view,
                           Owner&& owner,
                           std::size_t alloc_size,
                           cucascade::memory::memory_space& memory_space,
                           ::cuda::stream_ref writer_stream);

  /**
   * @brief Make a representation of @p table, which was last written on @p writer_stream.
   *
   * Unlike the constructors, this treats a null @p writer_stream as the default stream, as
   * record_writer_event() does, so the writer is always known. Use it when the stream that wrote
   * the table may be the default stream.
   *
   * @pre Every allocation in @p table lives on the device of @p memory_space.
   *
   * @param table The cuDF table with the data (ownership is transferred only on success)
   * @param memory_space The memory space where the GPU table resides
   * @param writer_stream The stream on which @p table's data was last written
   * @return std::unique_ptr<gpu_table_representation> The new representation
   * @throws cucascade::logic_error if @p writer_stream belongs to a different CUDA device, in which
   * case @p table is left untouched
   * @throws cucascade::cuda_error if a CUDA runtime call fails
   */
  [[nodiscard]] static std::unique_ptr<gpu_table_representation> make_written_on(
    std::unique_ptr<cudf::table>&& table,
    cucascade::memory::memory_space& memory_space,
    ::cuda::stream_ref writer_stream);

  /**
   * @brief Deep-copy @p view with @p memory_space's default allocator and record its writer.
   *
   * The view must reside on the target device and be ready to read on @p stream.
   * A successful call may return with reads still in flight. The caller must keep the source
   * buffers alive and unmodified until the work enqueued on @p stream completes. On failure,
   * the stream is drained before the exception propagates.
   *
   * @throws cucascade::logic_error if @p memory_space is not GPU-tier or @p stream belongs to
   * a different device
   */
  [[nodiscard]] static std::unique_ptr<gpu_table_representation> copy_written_on(
    cudf::table_view const& view,
    cucascade::memory::memory_space& memory_space,
    ::cuda::stream_ref stream);

  /// True when this representation still owns the table made by copy_written_on().
  [[nodiscard]] bool owns_default_allocator_copy() const noexcept
  {
    return _default_allocator_copy;
  }

  /**
   * @brief Destructor — destroys the writer-event if one was recorded.
   *
   * STREAM-LINEAGE: events recorded on a writer stream via record_writer_event() are
   * owned by the representation and released on destruction.
   */
  ~gpu_table_representation() override;

  // Non-copyable / non-movable: the representation owns a CUDA event handle whose
  // lifetime must be unique. Move semantics could be added but are not needed by
  // any in-tree caller.
  gpu_table_representation(const gpu_table_representation&)            = delete;
  gpu_table_representation(gpu_table_representation&&)                 = delete;
  gpu_table_representation& operator=(const gpu_table_representation&) = delete;
  gpu_table_representation& operator=(gpu_table_representation&&)      = delete;

  /**
   * @brief Get the size of the data representation in bytes
   *
   * @return std::size_t The number of bytes used to store this representation
   * @throws cucascade::logic_error if release_table() has taken the table
   */
  std::size_t get_size_in_bytes() const override;

  /**
   * @brief Return the cuDF allocation size of a column in an owned table.
   *
   * Reads host-side allocation metadata, including the column's null mask and children.
   * Sizes exclude any additional rounding applied by the memory-space allocator.
   * This does not enqueue CUDA work or transfer or change ownership. A view-backed or
   * released table has no owned allocation to report.
   *
   * @param column_index Zero-based index into the owned table.
   * @return cuDF's allocation size in bytes, or std::nullopt without an owned table.
   * @throws std::out_of_range if the index is outside the owned table.
   */
  [[nodiscard]] std::optional<std::size_t> get_column_alloc_size(
    cudf::size_type column_index) const;

  /**
   * @copydoc idata_representation::get_logical_data_size_in_bytes
   */
  std::size_t get_uncompressed_data_size_in_bytes() const override;

  /**
   * @brief Create a deep copy of this GPU table representation.
   *
   * The cloned representation will have its own copy of the underlying cuDF table,
   * residing in the same memory space as the original.
   *
   * The copy is enqueued on @p stream after the writer of this representation, and @p stream
   * becomes the writer of the clone, also when it is a null handle. This method does not wait for
   * the copy to complete.
   *
   * @pre This representation and its contents remain alive and unmodified until the work enqueued
   * on @p stream completes.
   *
   * @param stream CUDA stream for memory operations
   * @return std::unique_ptr<idata_representation> A new gpu_table_representation with copied data
   * @throws cucascade::logic_error if @p stream belongs to a different CUDA device
   * @throws rmm::bad_alloc if allocating the copy fails
   * @throws cucascade::cuda_error if a CUDA runtime call fails
   */
  std::unique_ptr<idata_representation> clone(::cuda::stream_ref stream) const override;

  /**
   * @brief Get the underlying cuDF table view
   *
   * @return cudf::table_view A view of the cuDF table
   */
  cudf::table_view get_table_view() const;

  /**
   * @brief Release ownership of the underlying cuDF table
   *
   * After calling this method, this representation no longer owns the table.
   *
   * Work enqueued on @p stream after this call is ordered after the writer of this representation.
   * An owned table is returned without synchronizing @p stream. A view-backed table is first copied
   * on @p stream, and this method then blocks until @p stream has finished all of its work,
   * including work enqueued before this call, because releasing the view destroys its owner and
   * possibly the viewed memory with it.
   *
   * @note Afterwards the representation holds no table. get_table_view() and clone() must not be
   * called, and neither may the built-in converters, because they would dereference the missing
   * table. get_size_in_bytes() and get_uncompressed_data_size_in_bytes() throw
   * cucascade::logic_error, so a data_batch refuses to take the representation. A second
   * release_table() returns nullptr without checking @p stream or waiting for the writer, and
   * destroying the representation remains valid.
   *
   * @pre Apart from the writer, no stream other than @p stream may have in-flight work touching the
   * table's device memory, because this method orders nothing else before that memory is bound to
   * @p stream (owned table) or released with its owner (view-backed table).
   *
   * @param stream Stream that will own deallocation ordering of the returned table's buffers
   *               (also used to materialize the table from a view path before release)
   * @return std::unique_ptr<cudf::table> The cuDF table
   * @throws cucascade::logic_error if @p stream belongs to a different CUDA device
   * @throws rmm::bad_alloc if allocating the copy of a view-backed table fails
   * @throws cucascade::cuda_error if a CUDA runtime call fails
   */
  std::unique_ptr<cudf::table> release_table(::cuda::stream_ref stream);

  /**
   * @brief Whether this representation owns its table, so that release_table() hands it over
   * without copying it.
   */
  [[nodiscard]] bool owns_table() const noexcept
  {
    return std::holds_alternative<std::unique_ptr<cudf::table>>(_table);
  }

  /**
   * @brief Rebind the owned table's device buffers to use @p stream for future deallocation.
   *
   * Applies cudf::rebind_stream to every column (recursively rebinding data buffers, null
   * masks, and nested children) so that the buffers are freed on @p stream rather than on the
   * stream they were originally allocated on. No device memory is copied and no kernels are
   * launched.
   *
   * No-op when this representation holds an owning_table_view: that alternative references
   * memory owned by an external (type-erased) owner, which is responsible for its own
   * deallocation stream.
   *
   * @note This does NOT insert cross-stream ordering. The caller must ensure a happens-before
   * relationship from any stream with in-flight work touching this table's memory to @p stream
   * before the rebound memory is reused or freed. See cudf::rebind_stream.
   *
   * @p stream is checked only when the rebind takes effect (owned, non-empty table), because the
   * no-op cases above bind nothing.
   *
   * @param stream Stream used for future asynchronous deallocation of the table's buffers.
   * @throws cucascade::logic_error if @p stream belongs to a different CUDA device
   * @throws cucascade::cuda_error if a CUDA runtime call fails
   */
  void rebind_stream(::cuda::stream_ref stream) override;

  /**
   * @brief Record a CUDA event on @p writer_stream and store it as the writer event.
   *
   * Call this after enqueueing new writes to the table so that later readers order themselves after
   * them. The representation owns a single event, created on the device returned by get_device_id()
   * at the first call and re-recorded by later calls. If the event cannot be created or recorded,
   * the representation is left without one, so the writer becomes unknown. Unlike the constructors,
   * this method treats a null @p writer_stream as the default stream rather than as an unknown
   * writer.
   *
   * @param writer_stream The stream on which the most recent writes to this
   *                      representation's memory were enqueued.
   * @throws cucascade::logic_error if @p writer_stream belongs to a different CUDA device
   * @throws cucascade::cuda_error if a CUDA runtime call fails
   */
  void record_writer_event(::cuda::stream_ref writer_stream) override;

  /**
   * @brief Get the writer event, or nullptr if the writer is unknown.
   *
   * Readers handle both results as idata_representation::get_writer_event() describes. A returned
   * event stays valid until this representation is destroyed or a later record_writer_event()
   * fails, because that failure destroys the event and leaves the writer unknown.
   *
   * @return cudaEvent_t The writer event, or nullptr if the writer is unknown
   */
  [[nodiscard]] cudaEvent_t get_writer_event() const override;

  /**
   * @brief Order work enqueued next on @p reader_stream after the most recent writer of the table.
   *
   * With a writer event, @p reader_stream waits for it without blocking the calling thread.
   * Without one the writer is unknown, so the calling thread synchronizes the whole device returned
   * by get_device_id() instead, as the class documentation describes. Unlike the streams of the
   * other member functions, @p reader_stream may belong to any device, so that a reader on another
   * device can order itself after the writer.
   *
   * @param reader_stream The stream on which the reads will be enqueued
   * @throws cucascade::cuda_error if a CUDA runtime call fails
   */
  void wait_for_writer(::cuda::stream_ref reader_stream) const;

 private:
  struct owning_table_view {
    std::any owner;  ///< The owner of the cuDF table
    std::size_t alloc_size{0};
    cudf::table_view view;  ///< A view of the owned table for easy access
  };

  /**
   * @brief Throw cucascade::logic_error unless @p writer_stream is null or belongs to the device of
   * @p memory_space.
   */
  static void validate_writer_stream(::cuda::stream_ref writer_stream,
                                     cucascade::memory::memory_space const& memory_space);

  /**
   * @brief Check @p writer_stream via @ref validate_writer_stream, then take @p owner.
   *
   * Checking first means a rejected stream leaves @p owner with the caller, rather than destroying
   * it while the writer may still be writing the viewed memory.
   */
  template <typename Owner>
  static owning_table_view make_owning_view(cudf::table_view table_view,
                                            Owner&& owner,
                                            std::size_t alloc_size,
                                            cucascade::memory::memory_space const& memory_space,
                                            ::cuda::stream_ref writer_stream)
  {
    validate_writer_stream(writer_stream, memory_space);
    return owning_table_view{
      std::make_any<Owner>(std::forward<Owner>(owner)), alloc_size, table_view};
  }

  /**
   * @brief Check @p writer_stream via @ref validate_writer_stream, then take @p table.
   *
   * Checking first means a rejected stream leaves @p table with the caller, rather than destroying
   * it while the writer may still be writing it.
   */
  static std::unique_ptr<cudf::table> take_owned_table(
    std::unique_ptr<cudf::table>&& table,
    cucascade::memory::memory_space const& memory_space,
    ::cuda::stream_ref writer_stream);

  /**
   * @brief record_writer_event() without checking @p writer_stream, for callers that already did.
   */
  void record_writer_event_unchecked(::cuda::stream_ref writer_stream);

  std::variant<std::unique_ptr<cudf::table>, owning_table_view>
    _table;  ///< cudf::table is the underlying representation of the data

  /// Event recorded on the most recent writer stream and created on the device returned by
  /// get_device_id(); null while the writer is unknown.
  cudaEvent_t _writer_event{nullptr};
  bool _default_allocator_copy{false};
};

template <typename Owner>
gpu_table_representation::gpu_table_representation(cudf::table_view table_view,
                                                   Owner&& owner,
                                                   std::size_t alloc_size,
                                                   cucascade::memory::memory_space& memory_space,
                                                   ::cuda::stream_ref writer_stream)
  : idata_representation(memory_space),
    _table(make_owning_view(
      table_view, std::forward<Owner>(owner), alloc_size, memory_space, writer_stream))
{
  // A null handle means the writer is unknown, so there is nothing to record. make_owning_view()
  // has already checked the stream.
  if (writer_stream.get() != nullptr) { record_writer_event_unchecked(writer_stream); }
}

}  // namespace cucascade
