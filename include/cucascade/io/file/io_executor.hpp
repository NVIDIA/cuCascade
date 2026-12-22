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

#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/driver/rest_driver.hpp>
#include <cucascade/io/file/hints.hpp>
#include <cucascade/io/file/io_context.hpp>
#include <cucascade/io/file/staging.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/net_topology.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

/**
 * @file io_executor.hpp
 * @brief Sells the I/O of a process: a job asks for a ticket, and the ticket buys the context
 *        the job reads through.
 *
 * The executor owns the driver sets, one per thread that runs tasks on a GPU and one shared by
 * everything else on a GPU or a NUMA node, and makes each on its first ticket.  It accounts for
 * the staging the jobs are promised (see staging.hpp).
 */

namespace cucascade::io::file {

class local_driver_set;
class s3_driver_set;
class gds_driver_set;
class shared_rest_reader;

struct io_executor_options {
  /// A NUMA node: where the staging blocks of its GPUs' driver sets come from (it outlives the
  /// executor; a node without a GPU needs none), and how much staging the jobs on it may be
  /// promised in all.
  struct host_node {
    int numa{0};
    memory::fixed_size_host_memory_resource* staging{nullptr};
    std::size_t ticket_bytes{0};
  };
  /// A GPU and the NUMA node its driver sets stage on.
  struct gpu {
    int device{0};
    int numa{0};
  };
  std::vector<host_node> nodes;  ///< one at least
  std::vector<gpu> gpus;
  /// Of every local driver set (see local_set_options).
  unsigned ring_depth{128};
  std::size_t staging_slots{8};
  std::size_t chunk_bytes{8UL << 20};
  /// An S3 store, as every driver set of it is made with it (see s3_set_options):
  /// `config.max_connections` are those of one set.  With an authorizer it is store 0; more
  /// are added with io_executor::add_store.
  driver::rest_options object_store{};
  /// Of every S3 driver set, whatever its store (see s3_set_options).  A set that idles holds
  /// `object_staging_slots` (0: its connections) times `object_staging_keep_bytes` (0: one
  /// block) of its node, outside of what tickets reserve.
  std::size_t object_chunk_bytes{16UL << 20};
  std::size_t object_staging_slots{0};
  std::size_t object_staging_keep_bytes{0};
  /// With a store's `config.topology_nic_binding` (and no `config.interface` or source address):
  /// the S3 drivers (readers: a worker, a ring, `config.max_connections` connections) made for
  /// every routed NIC, each leaving from that NIC and running on the CPUs of its NUMA node but
  /// the NICs' queue-IRQ CPUs.  Every driver set of a GPU or a NUMA node reads through a driver
  /// of a NIC on its node: the least used one, the node's NICs in turn.  0, or no binding: each
  /// set reads through a driver of its own, leaving through the system's routing.
  std::size_t object_drivers_per_nic{8};
  /// The CPUs those NIC drivers run on (their workers and io-wq): of a NIC's drivers, those of
  /// these CPUs that are on the NIC's NUMA node.  Empty, or none on the node: the node's CPUs
  /// but the NICs' queue-IRQ CPUs.
  std::vector<int> object_driver_cpus{};
  /// Of every cuFile driver set (see gds_set_options).  A set holds `cufile_slots` (0: two for
  /// every lane) times `cufile_slot_bytes` of its GPU's memory from its first read on.
  unsigned cufile_lanes{16};
  std::size_t cufile_slots{0};
  std::size_t cufile_slot_bytes{1UL << 20};
};

class io_executor;

/**
 * @brief Deletes objects through an executor for owners that may outlive it: what an executor
 *        hands out with io_executor::remover(), and nothing once that executor is gone.
 */
class object_remover : public std::enable_shared_from_this<object_remover> {
 public:
  /// Queue the deletion of @p uri, an object of the executor's store @p store.  Never blocks
  /// for the store and never throws: a deletion that cannot be queued, or fails, is logged,
  /// and the object is the bucket's lifecycle rule's to collect.  Any thread.
  void remove(std::string const& uri, int store) noexcept;

  /// Wait until every deletion queued so far is over, for @p timeout at most.
  /// @return whether they all are
  [[nodiscard]] bool drain(std::chrono::milliseconds timeout);

 private:
  friend class io_executor;
  void settled() noexcept;
  std::mutex _lock;
  std::condition_variable _idle;
  io_executor* _io{nullptr};  ///< under `_lock`; null once the executor is gone
  std::size_t _pending{0};    ///< under `_lock`: deletions queued and not over
};

class io_executor {
 public:
  /// @throws std::invalid_argument for no node, or a GPU on a node that is not listed or has
  ///         no staging
  explicit io_executor(io_executor_options options);
  /// Finishes every read in flight, then stops the drivers.  No ticket, context, file or
  /// pending future of the executor is alive by then, and the calling thread is not a
  /// driver's worker.
  ~io_executor();

  io_executor(io_executor const&)            = delete;
  io_executor& operator=(io_executor const&) = delete;

  /**
   * @brief Say that the calling thread runs tasks on @p gpu, as thread @p index of those that
   *        do.
   *
   * Its TASK tickets on that GPU are then served by a driver set of its own.  A thread that
   * does not say shares one set per GPU or NUMA node with the others.
   */
  static void register_thread(int gpu, int index) noexcept;

  /**
   * @brief Set aside what a job needs: the drivers that serve it and its staging.  Any thread.
   *
   * A PREFETCHING ticket waits until the staging the job wants is free.  Every other ticket is
   * returned at once, with the staging that is free, possibly none: its job is slowed, never
   * stopped.
   *
   * @param byte_size Bytes the job moves, and @p n_request in how many ranges: for the staging.
   * @param where The job's GPU, NUMA node and store; what is left out is the calling thread's.
   *              Kind gds is kind local whose device reads go through cuFile where cuFile and
   *              the file allow, and through io_uring and the ticket's staging where not.
   * @param stop Ends the wait of a PREFETCHING ticket.
   * @throws std::invalid_argument for device memory without a GPU, a GPU or node the executor
   *         was not made with, or an S3 job without a store; std::system_error
   *         (operation_canceled) when @p stop ended the wait
   */
  [[nodiscard]] io_handle acquire_ticket(io_capabilities capabilities,
                                         io_intent intent,
                                         io_priority priority,
                                         std::size_t byte_size,
                                         std::size_t n_request,
                                         placement where      = {},
                                         std::stop_token stop = {});

  /// Add an S3 store.  Any thread.
  /// @return what `placement::store` names it by
  /// @throws std::invalid_argument without an authorizer
  [[nodiscard]] int add_store(driver::rest_options store);

  /**
   * @brief The reader of store @p store that jobs of host memory on NUMA node @p numa share
   *        (-1: the calling thread's node, or the first): for requests that are no ticket's,
   *        like the pages of a listing (`rest::object_store_lister{io.object_reader(store)}`).
   *
   * It lives as long as the executor.  Any thread.
   * @throws std::invalid_argument for a store or a node that is not the executor's
   */
  [[nodiscard]] driver::rest_reader& object_reader(int store = 0, int numa = -1);

  /**
   * @brief Say that @p path is about to be read, and learn how: call it with the first path
   *        of a scan.  Any thread; never blocks for the store.
   *
   * An `s3://` object is kind s3.  The connections of store @p store are then opened ahead
   * of the reads (`rest_driver::warm`): those of every NUMA node's shared reader, which the
   * footers and listings go through, and of every driver set of the store that a thread
   * already has.  A set made later opens its connections with its first read.
   *
   * A local file is kind gds when the host's GDS setup (`memory::gds_setup_info`: the
   * nvidia-fs driver, the file system's client, cufile.json's denylists) and the file's
   * storage (`topology_discovery::discover_storage_for_path`) say that cuFile can read it
   * without going through host memory, and kind local otherwise.  That is a prediction from
   * procfs and sysfs: libcufile is not loaded for it, and cuFile may still serve the file in
   * compatibility mode.
   *
   * @param path An `s3://bucket/key` URI, or the path of a regular file (`file://` allowed).
   * @throws std::invalid_argument for another scheme, an S3 URI without a bucket, or a store
   *         that is not the executor's
   */
  [[nodiscard]] store_kind warmup(std::string const& path, int store = 0);

  /// The context of @p ticket's job.
  [[nodiscard]] std::unique_ptr<io_context> acquire_io_context(io_handle ticket);

  /// Delete the object @p uri of store @p store; one that is already gone counts as deleted.
  /// Never blocks.  Any thread.
  /// @throws std::invalid_argument for a URI that is not an object's, or a store that is not
  ///         the executor's
  [[nodiscard]] exec::semi_future<void> remove(std::string const& uri, int store = 0);

  /// What deletes objects through this executor while it lives: for the owner of an object
  /// that may be destroyed after the executor.
  [[nodiscard]] std::shared_ptr<object_remover> const& remover() const noexcept { return _remover; }

  /// The staging accounts, to set a policy or ask what is promised.
  [[nodiscard]] staging_arena_manager& staging() noexcept { return _staging; }

  /// The NUMA node the jobs of @p gpu run on: where a job of host memory for that GPU, like
  /// a read-ahead, is placed (`placement::numa`).
  /// @throws std::invalid_argument for a GPU the executor was not made with
  [[nodiscard]] int numa_of_gpu(int gpu) const;

 private:
  using set_key = std::tuple<int, int, int>;  ///< GPU or -1, NUMA node, thread index or -1

  /// A driver of a NIC: which of `_nics`, its lane, and how many sets read through it.
  struct nic_driver_slot {
    std::size_t nic{0};
    std::size_t lane{0};
    std::shared_ptr<shared_rest_reader> reader;
    std::size_t sets{0};
  };

  [[nodiscard]] io_executor_options::host_node const& node(int numa) const;
  [[nodiscard]] std::atomic<std::uint64_t>* pressure(int numa) noexcept;
  [[nodiscard]] local_driver_set* local_set(set_key const& key);
  [[nodiscard]] s3_driver_set* s3_set(set_key const& key, int store);
  [[nodiscard]] gds_driver_set* gds_set(set_key const& key);
  /// The NIC driver the S3 set of @p key reads through (see
  /// io_executor_options::object_drivers_per_nic), making the store's drivers with its first
  /// set; null when the store does not bind to NICs.  Under `_sets_lock`.
  [[nodiscard]] std::shared_ptr<shared_rest_reader> nic_driver(set_key const& key, int store);
  /// The NIC drivers of @p store, made the first time it is asked for (empty when the store
  /// does not bind to NICs).  Under `_sets_lock`.
  [[nodiscard]] std::vector<nic_driver_slot>& nic_pool(int store);
  /// The NIC drivers of @p store for NUMA node @p numa (those of its NICs, or all when it has
  /// none), the node's NICs in turn: lane 0 of each, then lane 1, ...  Under `_sets_lock`.
  [[nodiscard]] std::vector<nic_driver_slot*> node_drivers(int store, int numa);

  io_executor_options const _options;
  staging_arena_manager _staging;  ///< outlives the sets: their reads give staging back
  /// One per node, as `nodes` has them: what the sets staging there tell each other (see
  /// local_set_options::pressure).  Outlives the sets.
  std::deque<std::atomic<std::uint64_t>> _pressure;
  std::mutex _sets_lock;
  /// The sets live as long as the executor.  Under `_sets_lock`.
  std::map<set_key, std::unique_ptr<local_driver_set>> _local;
  std::deque<driver::rest_options> _stores;  ///< under `_sets_lock`
  /// By set and store; under `_sets_lock`.
  std::map<std::pair<set_key, int>, std::unique_ptr<s3_driver_set>> _s3;
  std::map<set_key, std::unique_ptr<gds_driver_set>> _gds;  ///< under `_sets_lock`
  /// The routed NICs, discovered when the first store binds to them; under `_sets_lock`.
  std::optional<std::vector<memory::routed_nic>> _nics;
  /// By store: its NIC drivers, `object_drivers_per_nic` per NIC; under `_sets_lock`.  Empty
  /// for a store that does not bind (with an entry, so it is not asked again).
  std::map<int, std::vector<nic_driver_slot>> _nic_drivers;
  /// Turns of the jobs of host memory over the NIC drivers of their node (see acquire_ticket).
  std::atomic<std::uint64_t> _host_turn{0};
  std::shared_ptr<object_remover> _remover{std::make_shared<object_remover>()};
};

}  // namespace cucascade::io::file
