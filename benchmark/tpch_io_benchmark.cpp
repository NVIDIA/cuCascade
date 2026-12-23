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

// TPC-H scans from S3 to GPU through the io_executor (the driver path of Sirius), in isolation:
// the Parquet scan tasks of Sirius's GPU pipeline executor, and its read-ahead into the pinned
// cache, with nothing else running.
//
//   1. The profile names the columns each query reads of each table.  The tables' files are
//      listed in the bucket and their footers read (METADATA tickets).
//   2. A query's tables are cut into tasks (task descriptors): whole row groups of one table,
//      about --scan_size_chunk uncompressed bytes of the needed columns each, from one file or
//      several.  hybrid_scan_reader(_multifile) gives each task's column-chunk byte ranges.
//   3. All tasks are published before anything runs: round-robin over the GPUs, each onto its
//      GPU's queue; with a cache, each task names its chunks (fs_cache::fadvise).
//   4. Per GPU, --pipeline threads (on the GPU, pinned to its NUMA node's CPUs but the NICs'
//      IRQ CPUs, each with its own driver set: io_executor::register_thread) pull tasks.  A
//      task allocates one device buffer from the GPU's memory space, takes a TASK ticket, reads
//      its files (device_readv_async, through the cache when there is one), materializes the
//      table (materialize_all_columns) and drops it.
//   5. With --max_ahead_scans, a read-ahead thread fills the cache chunks of the tasks ahead
//      (PREFETCHING tickets of host memory on the task GPU's NUMA node), as Sirius's read-ahead
//      scan manager does.  A task the read-ahead is filling waits for the fill; a task it has not
//      reached yet is read by its thread, and the read-ahead skips it.
//
// Each query is timed from the moment the threads start pulling to the moment the last task is
// done.  See --help.

#include "tpch_s3_common.hpp"

#include <cucascade/exec/invocable.hpp>
#include <cucascade/exec/try.hpp>
#include <cucascade/io/cache/config.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/concurrent_queue.hpp>
#include <cucascade/io/range.hpp>
#include <cucascade/memory/topology_index.hpp>

#include <condition_variable>
#include <latch>

namespace tpch_io {
namespace {

namespace drv   = cucascade::io::driver;
namespace cfile = cucascade::io::file;
namespace cache = cucascade::io::cache;
namespace cmem  = cucascade::memory;
namespace s3    = cucascade::io::rest::s3;
namespace pq    = cudf::io::parquet;
namespace hs    = cudf::io::parquet::experimental;

using tpch_s3::clock_type;
using tpch_s3::format_bytes;
using tpch_s3::GiB;
using tpch_s3::MiB;
using tpch_s3::seconds_between;
using tpch_s3::to_gib;

//===----------------------------------------------------------------------===//
// Options
//===----------------------------------------------------------------------===//

constexpr char const* usage =
  R"(tpch_io_benchmark: TPC-H scans from S3 to GPU through the io_executor

  --bucket=s3://BUCKET/PREFIX  the dataset: PREFIX/<table>/*.parquet (required)
  --profile=FILE               {"queries": {"1": {"lineitem": ["l_quantity", ...]}, ...}} (required)
  --queries=1,3,6              queries to run, one after the other (default: all of the profile)
  --gpus=0,1,...               GPUs to read into (default 0)
  --pipeline=N                 task threads per GPU (default 8)
  --connections=N              connections of each REST driver (default 128)
  --n_drivers=N                REST drivers per NIC, each a worker, a ring and --connections
                               connections; 0: every driver set (task thread) its own (default 8)
  --cache=none|lru|prefetch    the pinned cache: none; lru (idle chunks kept for reuse, evicted
                               least recently used); prefetch (a chunk is dropped once idle: a
                               staging area for the read-ahead) (default none)
  --max_ahead_scans=N          tasks the read-ahead fills at once; 0: no read-ahead (default 0)
  --min_max=MIN,MAX            physical GET size range (default 4,16 MiB)
  --staging_per_driver=SIZE    pinned staging of a task's read, for its bytes the cache does not
                               hold (the ticket's), and what a driver set keeps (default 256)
  --h2d_chunk=SIZE             bytes of one host-to-device copy of staging (default 16)
  --host_capacity=SIZE         pinned host memory per NUMA node: staging and cache (default 64GiB)
  --scan_size_chunk=SIZE       uncompressed bytes of the needed columns per task (default 1GiB)
  --host_block=SIZE            pinned host block: the cache chunk and the staging unit (default 1)
  --verify=0|1                 hash the column chunks as read into device memory, and print the
                               sum: equal for equal reads (slow; default 0)
  --iterations=N               runs of each query (default 1; with lru, later runs hit the cache)
  --decode=0|1                 materialize the tables (default 1); 0 times the reads alone

 REST transport (cuCascade's rest::config defaults unless given):
  --receive_buffer=SIZE        bytes per receive of a connection
  --recv_iovecs=N              iovecs per direct body recvmsg
  --recv_waitall=0|1           MSG_WAITALL on body receives
  --so_rcvbuf=SIZE             SO_RCVBUF (0: autotuned)
  --min_mtu=BYTES              reject connections of a smaller MTU (0: off)
  --dns_max_addresses=N        S3 front-end addresses kept per host
  --conn_max_age_s=N           idle cutoff of a pooled connection
  --merge_gap=SIZE             ranges this close are one cache request / GET
  --fuse_cache_reads=0|1       let a run of adjacent cache chunks go as one GET
  --metadata_connections=N     connections of a driver kept for metadata (footers, opens)
  --queue_depth=N              io_uring SQ entries of a driver (at least 2 x connections + 64)
  --sqpoll=0|1                 IORING_SETUP_SQPOLL
  --single_issuer=0|1          IORING_SETUP_SINGLE_ISSUER
  --defer_taskrun=0|1          IORING_SETUP_DEFER_TASKRUN
  --register_ring_fd=0|1       io_uring_register_ring_fd
  --busy_poll_us=N             SO_BUSY_POLL (0: off)
  --hold_slot_during_copy=0|1  keep a connection until its host-to-device copy landed
  --copy_poll_us=N             poll period of outstanding host-to-device copies
  --dns_ttl_s=N                DNS answer lifetime
  --dns_accumulate=0|1         union fresh DNS answers with the previous ones
  --connect_timeout_ms=N       TCP connect + TLS handshake bound
  --tcp_user_timeout_ms=N      TCP_USER_TIMEOUT (0: kernel default)
  --keepalive_idle_s=N         TCP keepalive idle seconds
  --close_with_rst=0|1         close sockets with an RST
  --max_retry_attempts=N       retries of a failed request

 CPUs:
  --cpu_layout=shared|exclusive  shared: task threads and NIC drivers on the node's CPUs but the
                               NICs' IRQ CPUs; exclusive: the IRQ CPUs' physical cores (siblings
                               too) left out, and drivers and task threads on separate cores
                               (default shared)
  --driver_cores=N             exclusive: physical cores per NUMA node for its NIC drivers
                               (default: one per driver, at most half the node's)

 io_executor and cache:
  --staging_keep=SIZE          staging a driver set keeps per slot while idle (default one block)
  --ticket_fraction=F          share of a node's host memory tickets may be promised (default 0.5)
  --eviction_threshold=F       lru: evict once the pool is this full (default 0.8)
  --eviction_batch=F           lru: share of the chunks one eviction pass frees (default 0.25)
  --min_prefetch_fraction=F    pressure never takes the cache below this share (default 0.05)

 Other:
  --region=NAME                default $AWS_REGION, else eu-west-2
  --endpoint=URL               default https://s3.<region>.amazonaws.com
  --cuda_sync=blocking|spin|auto   how a thread waits for its stream (default blocking)
  --json=FILE                  append one JSON line per run
  --log_level=LEVEL            cuCascade's: trace..off (default error)

SIZE takes a unit (KiB, MiB, GiB; k, m, g); a bare number is MiB.
)";

struct options {
  std::string bucket;
  std::string profile;
  std::vector<int> queries;  ///< empty: all of the profile
  std::vector<int> gpus{0};
  std::size_t pipeline{8};
  std::size_t connections{128};
  std::size_t n_drivers{8};
  std::string cache{"none"};
  std::size_t max_ahead_scans{0};
  std::size_t min_io{4 * MiB};
  std::size_t max_io{16 * MiB};
  std::size_t staging_per_driver{256 * MiB};
  std::size_t h2d_chunk{16 * MiB};
  std::size_t host_capacity{64 * GiB};
  std::size_t scan_size_chunk{1 * GiB};
  std::size_t host_block{1 * MiB};
  int iterations{1};
  bool decode{true};
  std::size_t staging_keep{0};
  std::string cpu_layout{"shared"};
  std::size_t driver_cores{0};  ///< per NUMA node, exclusive layout; 0: one per driver
  double ticket_fraction{0.5};
  cucascade::io::cache::config cache_config;  ///< mode and eviction set from --cache
  cucascade::io::rest::config rest;  ///< the transport knobs; the rest is set from the above
  std::string region;
  std::string endpoint;
  std::string cuda_sync{"blocking"};
  std::string json;
  bool verify{false};
  std::string log_level{"error"};
  std::vector<std::pair<std::string, std::string>> given;  ///< as passed, for the JSON line
};

/// A size: with a unit, as written; a bare number is MiB.
[[nodiscard]] std::size_t parse_size(std::string const& text)
{
  bool const bare = !text.empty() && std::all_of(text.begin(), text.end(), [](unsigned char c) {
    return std::isdigit(c) != 0;
  });
  return bare ? std::stoull(text) * MiB : tpch_s3::parse_bytes(text);
}

[[nodiscard]] options parse_options(int argc, char** argv)
{
  options o;
  for (int i = 1; i < argc; ++i) {
    std::string arg{argv[i]};
    if (arg == "-h" || arg == "--help") {
      std::cout << usage;
      std::exit(0);
    }
    if (arg.rfind("--", 0) != 0) { throw std::invalid_argument("unexpected argument " + arg); }
    auto const eq = arg.find('=');
    auto const k  = arg.substr(2, eq == std::string::npos ? std::string::npos : eq - 2);
    auto const v  = eq == std::string::npos ? std::string{"1"} : arg.substr(eq + 1);
    o.given.emplace_back(k, v);
    auto& r = o.rest;
    if (k == "bucket") {
      o.bucket = v;
    } else if (k == "profile") {
      o.profile = v;
    } else if (k == "queries") {
      o.queries = tpch_s3::parse_int_list(v);
    } else if (k == "gpus") {
      o.gpus = tpch_s3::parse_int_list(v);
    } else if (k == "pipeline") {
      o.pipeline = std::stoull(v);
    } else if (k == "connections") {
      o.connections = std::stoull(v);
    } else if (k == "n_drivers") {
      o.n_drivers = std::stoull(v);
    } else if (k == "cache") {
      o.cache = v;
    } else if (k == "max_ahead_scans") {
      o.max_ahead_scans = std::stoull(v);
    } else if (k == "min_max") {
      auto const comma = v.find(',');
      if (comma == std::string::npos) { throw std::invalid_argument("--min_max=MIN,MAX"); }
      o.min_io = parse_size(v.substr(0, comma));
      o.max_io = parse_size(v.substr(comma + 1));
    } else if (k == "staging_per_driver") {
      o.staging_per_driver = parse_size(v);
    } else if (k == "h2d_chunk") {
      o.h2d_chunk = parse_size(v);
    } else if (k == "host_capacity") {
      o.host_capacity = parse_size(v);
    } else if (k == "scan_size_chunk") {
      o.scan_size_chunk = parse_size(v);
    } else if (k == "host_block") {
      o.host_block = parse_size(v);
    } else if (k == "iterations") {
      o.iterations = std::stoi(v);
    } else if (k == "decode") {
      o.decode = v != "0";
    } else if (k == "receive_buffer") {
      r.receive_buffer_bytes = parse_size(v);
    } else if (k == "recv_iovecs") {
      r.max_recv_iovecs = std::stoull(v);
    } else if (k == "recv_waitall") {
      r.recv_waitall = v != "0";
    } else if (k == "so_rcvbuf") {
      r.so_rcvbuf = static_cast<int>(parse_size(v));
    } else if (k == "min_mtu") {
      r.min_mtu = std::stoull(v);
    } else if (k == "dns_max_addresses") {
      r.dns_max_addresses = std::stoull(v);
    } else if (k == "conn_max_age_s") {
      r.conn_max_age = std::chrono::seconds{std::stoll(v)};
    } else if (k == "merge_gap") {
      r.merge_max_gap = parse_size(v);
    } else if (k == "fuse_cache_reads") {
      r.fuse_cache_reads = v != "0";
    } else if (k == "metadata_connections") {
      r.metadata_connections = std::stoull(v);
    } else if (k == "queue_depth") {
      r.queue_depth = std::stoull(v);
    } else if (k == "sqpoll") {
      r.sqpoll = v != "0";
    } else if (k == "single_issuer") {
      r.single_issuer = v != "0";
    } else if (k == "defer_taskrun") {
      r.defer_taskrun = v != "0";
    } else if (k == "register_ring_fd") {
      r.register_ring_fd = v != "0";
    } else if (k == "busy_poll_us") {
      r.busy_poll_us = std::stoi(v);
    } else if (k == "hold_slot_during_copy") {
      r.hold_slot_during_copy = v != "0";
    } else if (k == "copy_poll_us") {
      r.copy_poll_interval = std::chrono::microseconds{std::stoll(v)};
    } else if (k == "dns_ttl_s") {
      r.dns_ttl = std::chrono::seconds{std::stoll(v)};
    } else if (k == "dns_accumulate") {
      r.dns_accumulate = v != "0";
    } else if (k == "connect_timeout_ms") {
      r.connect_timeout = std::chrono::milliseconds{std::stoll(v)};
    } else if (k == "tcp_user_timeout_ms") {
      r.tcp_user_timeout_ms = static_cast<unsigned>(std::stoul(v));
    } else if (k == "keepalive_idle_s") {
      r.keepalive_idle_s = std::stoi(v);
    } else if (k == "close_with_rst") {
      r.close_with_rst = v != "0";
    } else if (k == "max_retry_attempts") {
      r.max_retry_attempts = std::stoull(v);
    } else if (k == "cpu_layout") {
      o.cpu_layout = v;
    } else if (k == "driver_cores") {
      o.driver_cores = std::stoull(v);
    } else if (k == "staging_keep") {
      o.staging_keep = parse_size(v);
    } else if (k == "ticket_fraction") {
      o.ticket_fraction = std::stod(v);
    } else if (k == "eviction_threshold") {
      o.cache_config.eviction_threshold_fraction = std::stod(v);
    } else if (k == "eviction_batch") {
      o.cache_config.eviction_batch_fraction = std::stod(v);
    } else if (k == "min_prefetch_fraction") {
      o.cache_config.min_prefetching_budget_fraction = std::stod(v);
    } else if (k == "region") {
      o.region = v;
    } else if (k == "endpoint") {
      o.endpoint = v;
    } else if (k == "cuda_sync") {
      o.cuda_sync = v;
    } else if (k == "verify") {
      o.verify = v != "0";
    } else if (k == "json") {
      o.json = v;
    } else if (k == "log_level") {
      o.log_level = v;
    } else {
      throw std::invalid_argument("unknown option --" + k + " (see --help)");
    }
  }
  if (o.bucket.empty() || o.profile.empty()) {
    throw std::invalid_argument("--bucket and --profile are required (see --help)");
  }
  if (o.cache != "none" && o.cache != "lru" && o.cache != "prefetch") {
    throw std::invalid_argument("--cache: none, lru or prefetch");
  }
  if (o.max_ahead_scans != 0 && o.cache == "none") {
    throw std::invalid_argument("--max_ahead_scans reads ahead into the cache: give --cache");
  }
  if (o.cpu_layout != "shared" && o.cpu_layout != "exclusive") {
    throw std::invalid_argument("--cpu_layout: shared or exclusive");
  }
  if (o.gpus.empty() || o.pipeline == 0 || o.iterations < 1) {
    throw std::invalid_argument("--gpus, --pipeline and --iterations must not be empty or 0");
  }
  if (o.region.empty()) {
    auto const* env = std::getenv("AWS_REGION");
    o.region        = env != nullptr && *env != '\0' ? env : "eu-west-2";
  }
  if (o.endpoint.empty()) { o.endpoint = "https://s3." + o.region + ".amazonaws.com"; }

  auto& r                = o.rest;
  r.max_connections      = o.connections;
  r.queue_depth          = std::max<std::size_t>(r.queue_depth, 2 * o.connections + 64);
  r.min_segment_bytes    = o.min_io;
  r.max_segment_bytes    = o.max_io;
  r.topology_nic_binding = o.n_drivers != 0;  // drivers per routed NIC (io_executor_options)
  r.validate();
  return o;
}

//===----------------------------------------------------------------------===//
// The profile: the columns of each table a query reads.
//===----------------------------------------------------------------------===//

using query_columns = std::vector<tpch_s3::table_columns>;

[[nodiscard]] std::map<int, query_columns> load_profile(std::string const& path)
{
  auto const text = tpch_s3::read_text(path);
  if (text.empty()) { throw std::runtime_error("cannot read the profile " + path); }
  auto const root = tpch_s3::json_reader(text).parse();
  std::map<int, query_columns> out;
  for (auto const& [query, tables] : root.at("queries").obj()) {
    auto& list = out[std::stoi(query)];
    for (auto const& [table, columns] : tables.obj()) {
      tpch_s3::table_columns entry{table, {}};
      for (auto const& c : columns.arr()) {
        entry.columns.push_back(c.str());
      }
      list.push_back(std::move(entry));
    }
  }
  return out;
}

//===----------------------------------------------------------------------===//
// The runtime: memory spaces, the I/O executor, the cache, the CPUs of each GPU's threads.
//===----------------------------------------------------------------------===//

struct runtime {
  std::unique_ptr<cmem::memory_reservation_manager> memory;  // outlives everything below
  std::unique_ptr<cfile::io_executor> io;
  std::unique_ptr<cache::fs_cache> cache;   // null with --cache=none
  std::map<int, int> numa_of;               ///< by GPU
  std::map<int, std::vector<int>> cpus_of;  ///< by GPU: where its task threads run
};

/// The hyperthreads of @p cpu's physical core, @p cpu among them.
[[nodiscard]] std::vector<int> siblings_of(int cpu)
{
  auto const text = tpch_s3::read_text("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                                       "/topology/thread_siblings_list");
  auto list       = text.empty() ? std::vector<int>{} : cmem::parse_cpu_list(text);
  if (list.empty()) { list.push_back(cpu); }
  return list;
}

[[nodiscard]] runtime build_runtime(options const& o, s3::static_credentials const& credentials)
{
  runtime rt;
  cmem::topology_discovery discovery;
  if (!discovery.discover()) { throw std::runtime_error("topology discovery failed"); }
  auto const& topology = discovery.get_topology();

  // Where the threads run (--cpu_layout).  shared: task threads and NIC drivers alike on the
  // node's CPUs but the NICs' queue-IRQ CPUs (Sirius's default).  exclusive: the node's
  // physical cores but those of the IRQ CPUs (siblings too), the first --driver_cores of them
  // the drivers', the rest the task threads'.
  auto const nics = cmem::discover_routed_nics();
  std::set<int> irq_cpus;
  std::set<int> irq_cores;             ///< the IRQ CPUs and their hyperthread siblings
  std::map<int, std::size_t> nics_on;  ///< by NUMA node
  for (auto const& nic : nics) {
    irq_cpus.insert(nic.topology.irq_cpus.begin(), nic.topology.irq_cpus.end());
    for (auto const c : nic.topology.irq_cpus) {
      for (auto const s : siblings_of(c)) {
        irq_cores.insert(s);
      }
    }
    ++nics_on[nic.topology.numa_node];
    std::cout << "NIC " << nic.topology.interface << ": NUMA " << nic.topology.numa_node
              << ", IRQ CPUs " << cmem::format_cpu_list(nic.topology.irq_cpus) << ", source "
              << (nic.source_ipv4.empty() ? nic.source_ipv6 : nic.source_ipv4) << "\n";
  }
  std::map<int, std::vector<int>> task_cpus_of;  ///< by NUMA node, exclusive layout
  std::vector<int> driver_cpus;
  for (auto const g : o.gpus) {
    auto const found = std::find_if(topology.gpus.begin(), topology.gpus.end(), [g](auto const& t) {
      return static_cast<int>(t.id) == g;
    });
    if (found == topology.gpus.end()) { throw std::runtime_error("no GPU " + std::to_string(g)); }
    auto const numa = std::max(found->numa_node, 0);
    rt.numa_of[g]   = numa;
    if (o.cpu_layout == "shared") {
      std::vector<int> cpus;
      for (auto const c : found->cpu_cores) {
        if (irq_cpus.count(c) == 0) { cpus.push_back(c); }
      }
      rt.cpus_of[g] = cpus.empty() ? found->cpu_cores : cpus;
    } else {
      if (task_cpus_of.count(numa) == 0) {
        // The node's physical cores without IRQs, each as its hyperthreads, in order.
        std::map<int, std::vector<int>> cores;
        for (auto const c : found->cpu_cores) {
          if (irq_cores.count(c) != 0) { continue; }
          auto const s = siblings_of(c);
          cores[*std::min_element(s.begin(), s.end())].push_back(c);
        }
        auto const drivers = o.n_drivers * nics_on[numa];
        auto want          = o.driver_cores != 0 ? o.driver_cores : drivers;
        want = std::min(want, cores.size() / 2);  // half the cores at least are the tasks'
        if (want == 0) { throw std::runtime_error("--cpu_layout=exclusive: too few cores"); }
        std::vector<int> mine;
        std::vector<int> tasks;
        std::size_t k = 0;
        for (auto const& [first, cpus] : cores) {
          auto& to = k++ < want ? mine : tasks;
          to.insert(to.end(), cpus.begin(), cpus.end());
        }
        std::sort(mine.begin(), mine.end());
        std::sort(tasks.begin(), tasks.end());
        std::cout << "NUMA " << numa << ": " << want << " cores for " << drivers
                  << " NIC drivers, CPUs " << cmem::format_cpu_list(mine) << "\n";
        driver_cpus.insert(driver_cpus.end(), mine.begin(), mine.end());
        task_cpus_of[numa] = std::move(tasks);
      }
      rt.cpus_of[g] = task_cpus_of[numa];
    }
    std::cout << "GPU " << g << ": NUMA " << numa << ", task threads on CPUs "
              << cmem::format_cpu_list(rt.cpus_of[g]) << "\n";
  }

  // A GPU space per GPU; a HOST space per NUMA node of --host_capacity, in --host_block blocks.
  // Up front: the staging every task thread may hold, and with a cache all of it.
  constexpr std::size_t pool_blocks = 256;
  auto const pool_bytes             = pool_blocks * o.host_block;
  auto const staging                = o.gpus.size() * o.pipeline * o.staging_per_driver;
  auto const upfront = o.cache == "none" ? std::min(staging, o.host_capacity) : o.host_capacity;
  cmem::reservation_manager_configurator builder;
  builder.set_gpu_ids(o.gpus)
    .set_usage_limit_ratio_per_gpu(0.85)
    .use_numa_id_as_host_id()
    .set_per_numa_region_capacity(o.host_capacity)
    .set_host_pool_features(
      o.host_block, pool_blocks, std::max<std::size_t>(1, (upfront + pool_bytes - 1) / pool_bytes));
  rt.memory = std::make_unique<cmem::memory_reservation_manager>(builder.build(topology));

  // The executor: a node per HOST space (half of it may be promised to tickets, as in Sirius),
  // the GPUs on their nodes, and the store.
  cfile::io_executor_options eo;
  for (auto* space : rt.memory->get_memory_spaces_for_tier(cmem::Tier::HOST)) {
    auto* staging_mr = space->get_memory_resource_as<cmem::fixed_size_host_memory_resource>();
    if (staging_mr == nullptr) { continue; }
    eo.nodes.push_back(
      {space->get_device_id(),
       staging_mr,
       static_cast<std::size_t>(static_cast<double>(space->get_max_memory()) * o.ticket_fraction)});
  }
  if (eo.nodes.empty()) { throw std::runtime_error("no HOST space with pinned blocks"); }
  for (auto const g : o.gpus) {
    eo.gpus.push_back({g, rt.numa_of[g]});
  }
  eo.object_chunk_bytes        = o.h2d_chunk;
  eo.object_staging_slots      = std::max<std::size_t>(1, o.staging_per_driver / o.h2d_chunk);
  eo.object_drivers_per_nic    = o.n_drivers;
  eo.object_staging_keep_bytes = o.staging_keep;
  eo.object_driver_cpus        = driver_cpus;  // empty (shared): the executor's own choice
  eo.object_store.authorizer =
    std::make_shared<s3::sigv4_presigned_authorizer>(credentials, o.region, o.endpoint);
  eo.object_store.config = o.rest;
  rt.io                  = std::make_unique<cfile::io_executor>(std::move(eo));
  // A task's ticket stages what the cache does not hold, up to --staging_per_driver.  Reads of
  // host memory (read-ahead fills, footers) go straight to where they are wanted.
  rt.io->staging().set_policy(
    cfile::store_kind::s3, [cap = o.staging_per_driver](cfile::staging_request const& r) {
      if (r.capabilities == cfile::io_capabilities::HOST) { return cfile::staging_size{}; }
      auto const left = r.byte_size - std::min(r.byte_size, r.cached_bytes);
      return cfile::staging_size{std::min(left, cap)};
    });

  if (o.cache != "none") {
    auto cc     = o.cache_config;
    cc.mode     = cache::cache_mode::cucs;
    cc.eviction = o.cache == "lru" ? cache::eviction_policy::lru : cache::eviction_policy::idle;
    cc.apply_mode();
    // No io context: the cache keeps the chunks; the executor's drivers read them.
    rt.cache = std::make_unique<cache::fs_cache>(
      *rt.memory, nullptr, cc, std::make_shared<cmem::topology_index const>(topology, *rt.memory));
  }

  // cuDF allocations that are not given a resource come from the GPU's space too.
  for (auto const g : o.gpus) {
    auto* space = rt.memory->get_memory_space(cmem::Tier::GPU, g);
    std::ignore =
      rmm::mr::set_per_device_resource(rmm::cuda_device_id{g},
                                       ::cuda::mr::any_resource<::cuda::mr::device_accessible>{
                                         tpch_s3::space_resource{space->get_default_allocator()}});
  }
  return rt;
}

//===----------------------------------------------------------------------===//
// Files: listed in the bucket, opened (size, ETag, footer) through METADATA tickets.
//===----------------------------------------------------------------------===//

struct file_info {
  std::string table;
  cfile::file_identity identity;  ///< the open's: a later open by it costs no request
  std::shared_ptr<pq::FileMetaData const> meta;
};

/// The parquet footer (thrift FileMetaData) in @p tail, the last bytes of a file; empty with
/// @p needed set when the tail is too short.
[[nodiscard]] std::vector<std::uint8_t> footer_in(std::span<std::byte const> tail,
                                                  std::size_t& needed)
{
  if (tail.size() < 8 || std::memcmp(tail.data() + tail.size() - 4, "PAR1", 4) != 0) {
    throw std::runtime_error("not a parquet file");
  }
  std::uint32_t length = 0;
  std::memcpy(&length, tail.data() + tail.size() - 8, sizeof(length));
  needed = std::size_t{length} + 8;
  if (needed > tail.size()) { return {}; }
  auto const* first = reinterpret_cast<std::uint8_t const*>(tail.data() + tail.size() - needed);
  return {first, first + length};
}

[[nodiscard]] std::map<std::string, std::vector<file_info>> discover_files(
  runtime& rt, options const& o, std::set<std::string> const& tables)
{
  auto const where = tpch_s3::parse_s3_uri(o.bucket);
  std::vector<file_info> all;
  for (auto const& table : tables) {
    auto const prefix = (where.prefix.empty() ? "" : where.prefix + "/") + table + "/";
    auto entries      = tpch_s3::list_objects(rt.io->object_reader(), where.bucket, prefix);
    std::sort(entries.begin(), entries.end(), [](auto const& a, auto const& b) {
      return tpch_s3::natural_less(a.key, b.key);
    });
    std::size_t found = 0;
    for (auto const& e : entries) {
      if (!e.key.ends_with(".parquet")) { continue; }
      all.push_back({table, {"s3://" + where.bucket + "/" + e.key, {}}, nullptr});
      ++found;
    }
    if (found == 0) { throw std::runtime_error("no parquet files under " + prefix); }
  }

  // Open every file with its last MiB, and parse the footers, on a few threads.
  std::atomic<std::size_t> next{0};
  std::mutex lock;
  std::exception_ptr error;
  std::vector<std::thread> pool;
  for (std::size_t t = 0; t < std::min<std::size_t>(32, all.size()); ++t) {
    pool.emplace_back([&] {
      std::ignore        = cudaSetDevice(o.gpus.front());
      auto const options = cudf::io::parquet_reader_options::builder().build();
      try {
        auto context = rt.io->acquire_io_context(
          rt.io->acquire_ticket(cfile::io_capabilities::HOST,
                                cfile::io_intent::IN,
                                cfile::io_priority::METADATA,
                                0,
                                1,
                                cfile::placement{.kind = cfile::store_kind::s3}));
        for (auto i = next++; i < all.size(); i = next++) {
          auto& f          = all[i];
          auto file        = context->open(f.identity.uri, MiB);
          std::size_t need = 0;
          auto footer      = footer_in(file.tail(), need);
          if (footer.empty()) {
            file   = context->open(f.identity.uri, need);
            footer = footer_in(file.tail(), need);
          }
          f.identity = file.identity();
#if CUCASCADE_CUDF_MEMORY_RESOURCES
          std::span<std::uint8_t const> const bytes(footer.data(), footer.size());
#else
          cudf::host_span<std::uint8_t const> const bytes(footer.data(), footer.size());
#endif
          f.meta = std::make_shared<pq::FileMetaData const>(
            hs::hybrid_scan_reader(bytes, options).parquet_metadata());
        }
      } catch (...) {
        std::lock_guard const guard{lock};
        if (!error) { error = std::current_exception(); }
      }
    });
  }
  for (auto& t : pool) {
    t.join();
  }
  if (error) { std::rethrow_exception(error); }

  std::map<std::string, std::vector<file_info>> out;
  for (auto& f : all) {
    out[f.table].push_back(std::move(f));
  }
  for (auto const& [table, files] : out) {
    std::uint64_t bytes = 0;
    for (auto const& f : files) {
      bytes += f.identity.id.size;
    }
    std::cout << "  " << std::setw(9) << table << ": " << std::setw(5) << files.size() << " files, "
              << format_bytes(bytes) << "\n";
  }
  return out;
}

//===----------------------------------------------------------------------===//
// Plan: the task descriptors of a query.
//===----------------------------------------------------------------------===//

/// What a task is in the read-ahead's eyes.
enum task_state : int {
  pending,  ///< nobody has it
  filling,  ///< the read-ahead is filling its chunks
  filled,   ///< the read-ahead is done with it
  taken,    ///< a task thread has it
};

struct task {
  std::string table;
  cudf::io::parquet_reader_options const* options{nullptr};
  std::vector<file_info const*> files;
  std::vector<std::vector<cudf::size_type>> row_groups;  ///< per file
  std::vector<cudf::io::text::byte_range_info> ranges;   ///< column chunks, in the reader's order
  std::vector<std::size_t> range_file;                   ///< the file of each range
  std::uint64_t compressed{0};                           ///< bytes to read
  std::uint64_t uncompressed{0};                         ///< of the needed columns
  // Of one run.
  int gpu{0};
  std::vector<cache::cache_handle> handles;  ///< per file, with a cache: its chunks
  std::atomic<int> state{pending};
};

struct query_plan {
  int query{0};
  std::vector<std::unique_ptr<cudf::io::parquet_reader_options>> options;  ///< one per table
  std::vector<std::unique_ptr<task>> tasks;
  std::uint64_t compressed{0};
  std::uint64_t uncompressed{0};
};

/// The column-chunk byte ranges of @p t, and which file each is in.
void compute_ranges(task& t)
{
  if (t.files.size() == 1) {
    hs::hybrid_scan_reader reader(*t.files.front()->meta, *t.options);
    t.ranges = reader.all_column_chunks_byte_ranges(t.row_groups.front(), *t.options);
    t.range_file.assign(t.ranges.size(), 0);
  } else {
    std::vector<pq::FileMetaData> metas;
    for (auto const* f : t.files) {
      metas.push_back(*f->meta);
    }
    hs::hybrid_scan_multifile reader(
      cudf::host_span<pq::FileMetaData const>(metas.data(), metas.size()), *t.options);
    auto [ranges, sources] = reader.all_column_chunks_byte_ranges(
      cudf::host_span<std::vector<cudf::size_type> const>(t.row_groups.data(), t.row_groups.size()),
      *t.options);
    t.ranges = std::move(ranges);
    t.range_file.assign(sources.begin(), sources.end());
  }
  for (auto const& r : t.ranges) {
    t.compressed += static_cast<std::uint64_t>(r.size());
  }
}

[[nodiscard]] query_plan plan_query(int query,
                                    query_columns const& wanted,
                                    std::map<std::string, std::vector<file_info>> const& files,
                                    options const& o)
{
  query_plan plan;
  plan.query = query;
  for (auto const& entry : wanted) {
    auto const& table   = entry.table;
    auto const& columns = entry.columns;
    auto const& reader_options =
      *plan.options.emplace_back(std::make_unique<cudf::io::parquet_reader_options>(
        cudf::io::parquet_reader_options::builder().column_names(columns).build()));
    auto current = std::make_unique<task>();
    auto close   = [&] {
      if (!current->files.empty()) { plan.tasks.push_back(std::move(current)); }
      current          = std::make_unique<task>();
      current->table   = table;
      current->options = &reader_options;
    };
    close();
    for (auto const& f : files.at(table)) {
      auto const& meta = *f.meta;
      if (meta.row_groups.empty()) { continue; }
      // The needed columns, by their place in a row group.
      std::vector<std::size_t> at;
      auto const& first = meta.row_groups.front().columns;
      for (auto const& name : columns) {
        auto const it = std::find_if(first.begin(), first.end(), [&](pq::ColumnChunk const& c) {
          return !c.meta_data.path_in_schema.empty() && c.meta_data.path_in_schema.front() == name;
        });
        if (it == first.end()) { throw std::runtime_error(f.identity.uri + " has no " + name); }
        at.push_back(static_cast<std::size_t>(it - first.begin()));
      }
      for (std::size_t rg = 0; rg < meta.row_groups.size(); ++rg) {
        if (current->files.empty() || current->files.back() != &f) {
          current->files.push_back(&f);
          current->row_groups.emplace_back();
        }
        current->row_groups.back().push_back(static_cast<cudf::size_type>(rg));
        for (auto const c : at) {
          current->uncompressed += static_cast<std::uint64_t>(
            meta.row_groups[rg].columns[c].meta_data.total_uncompressed_size);
        }
        if (current->uncompressed >= o.scan_size_chunk) { close(); }
      }
    }
    close();
  }
  for (auto& t : plan.tasks) {
    compute_ranges(*t);
    plan.compressed += t->compressed;
    plan.uncompressed += t->uncompressed;
  }
  return plan;
}

//===----------------------------------------------------------------------===//
// One run of a query.
//===----------------------------------------------------------------------===//

/// What a run shares between its task threads, the read-ahead and the read-ahead's fills (the
/// fills hold it, so that a fill that lands last never outlives it).
struct run_state {
  runtime& rt;
  options const& o;
  std::vector<cucascade::io::concurrent_queue<task*>> queues;  ///< per GPU, as o.gpus

  // The read-ahead's bounds: fills in flight, and tasks filled (or filling) but not yet taken.
  std::mutex lock;
  std::condition_variable changed;
  std::size_t in_flight{0};  ///< under `lock`
  std::size_t ahead{0};      ///< under `lock`

  // Counters.
  std::atomic<std::uint64_t> bytes{0}, resident{0}, rows{0}, out_bytes{0}, errors{0}, hash{0};
  std::atomic<std::uint64_t> prefetched{0}, overtaken{0}, waited{0}, wait_us{0};
  std::atomic<std::uint64_t> fill_bytes{0}, fill_errors{0};
  std::vector<double> read_s;      ///< per task; under `lock`
  std::vector<double> decode_s;    ///< per task; under `lock`
  std::string first_error;         ///< under `lock`
  std::set<cudaStream_t> streams;  ///< the task threads'; under `lock`

  /// Every task thread works on a stream of its own: a second claim of one is an error.
  void claim(cudaStream_t stream)
  {
    std::lock_guard const guard{lock};
    if (stream == nullptr || !streams.insert(stream).second) {
      throw std::logic_error("a task thread's stream is not its own");
    }
  }

  run_state(runtime& r, options const& opts) : rt(r), o(opts), queues(opts.gpus.size()) {}

  void fail(std::string const& what)
  {
    errors.fetch_add(1);
    std::lock_guard const guard{lock};
    if (first_error.empty()) { first_error = what; }
  }
};

/// Bytes of @p segments that the chunks @p hits hold.
[[nodiscard]] std::uint64_t resident_bytes(std::span<drv::segment const> segments,
                                           std::span<cache::chunk_view const> hits)
{
  std::uint64_t bytes = 0;
  for (auto const& s : segments) {
    for (auto const& h : hits) {
      auto const lo = std::max<std::uint64_t>(s.offset, h.offset);
      auto const hi = std::min<std::uint64_t>(s.offset + s.size, h.offset + h.size);
      if (hi > lo) { bytes += hi - lo; }
    }
  }
  return bytes;
}

/// The read-ahead is done with @p t: its thread may take it.
void fill_over(run_state& rs, task& t)
{
  t.state.store(filled, std::memory_order_release);
  t.state.notify_all();
  std::lock_guard const guard{rs.lock};
  --rs.in_flight;
  rs.changed.notify_all();
}

/// Fill the chunks of @p t that hold nothing yet: one PREFETCHING ticket of host memory on the
/// NUMA node of the task's GPU, a fill per file.  The handles are the read-ahead's until
/// fill_over.
void fill(std::shared_ptr<run_state> const& rs, task& t)
{
  auto& cache = *rs->rt.cache;
  std::vector<std::size_t> to_fill;
  for (std::size_t f = 0; f < t.files.size(); ++f) {
    auto& handle = t.handles[f];
    // Wait for the evictor when the cache is full: the read-ahead's job is to be ahead.
    if (!handle || cache.prepare(handle, true) != cache::prepare_result::prepared) { continue; }
    std::ignore = cache.pin(handle);
    if (handle.fills().empty()) {
      handle.unpin();
    } else {
      to_fill.push_back(f);
    }
  }
  if (to_fill.empty()) {
    fill_over(*rs, t);
    return;
  }
  std::size_t chunks = 0;
  for (auto const f : to_fill) {
    chunks += t.handles[f].fills().size();
  }
  // Everything that may fail before the first fill is queued: a fill queued is a fill_over owed.
  std::shared_ptr<cfile::io_context> context;
  std::vector<cfile::io_file> opened;
  try {
    context = rs->rt.io->acquire_io_context(rs->rt.io->acquire_ticket(
      cfile::io_capabilities::HOST,
      cfile::io_intent::IN,
      cfile::io_priority::PREFETCHING,
      0,  // the chunks are what it reads into
      chunks,
      cfile::placement{.numa = rs->rt.numa_of.at(t.gpu), .kind = cfile::store_kind::s3}));
    for (auto const f : to_fill) {
      opened.push_back(context->open(t.files[f]->identity));  // by identity: no request
    }
  } catch (...) {
    for (auto const f : to_fill) {
      t.handles[f].unpin();
    }
    throw;
  }
  auto left = std::make_shared<std::atomic<std::size_t>>(to_fill.size());
  rs->prefetched.fetch_add(1);
  for (std::size_t k = 0; k < to_fill.size(); ++k) {
    auto const f = to_fill[k];
    using done_t = cucascade::exec::invocable<void(cucascade::exec::try_t<std::size_t>&&) &&>;
    done_t done{
      [rs, &t, f, context, left](cucascade::exec::try_t<std::size_t>&& read) mutable noexcept {
        if (read.has_value()) {
          rs->fill_bytes.fetch_add(read.value());
        } else {
          rs->fill_errors.fetch_add(1);
        }
        t.handles[f].unpin();  // the task's read pins its chunks again
        if (left->fetch_sub(1) == 1) { fill_over(*rs, t); }
      }};
    context->fill_async(opened[k], t.handles[f]).install_callback(std::move(done));
  }
}

/// The read-ahead: in the order the tasks were published, fill up to --max_ahead_scans at once,
/// and hold at most --max_ahead_scans + the task threads filled and not yet taken (Sirius's
/// default bound of max_readahead_bytes, in tasks).  A task a thread took first is skipped.
void read_ahead(std::shared_ptr<run_state> const& rs, query_plan& plan)
{
  auto const& o        = rs->o;
  auto const max_ahead = o.max_ahead_scans + o.gpus.size() * o.pipeline;
  for (auto& t : plan.tasks) {
    {
      std::unique_lock guard{rs->lock};
      rs->changed.wait(guard,
                       [&] { return rs->in_flight < o.max_ahead_scans && rs->ahead < max_ahead; });
      int expected = pending;
      if (!t->state.compare_exchange_strong(expected, filling)) {
        rs->overtaken.fetch_add(1);
        continue;
      }
      ++rs->in_flight;
      ++rs->ahead;
    }
    try {
      fill(rs, *t);
    } catch (std::exception const& e) {
      rs->fail(std::string{"read-ahead: "} + e.what());
      fill_over(*rs, *t);
    }
  }
}

/// One task, as a scan task of the GPU pipeline executor: the read of its column chunks into one
/// device buffer, then the decode.
void run_task(run_state& rs,
              task& t,
              rmm::cuda_stream const& stream,
              rmm::device_async_resource_ref mr)
{
  auto& rt = rs.rt;
  // Take the task from the read-ahead: wait for a fill in flight.
  auto const asked = clock_type::now();
  int seen         = t.state.load(std::memory_order_acquire);
  bool waited      = false;
  for (;;) {
    if (seen == filling) {
      waited = true;
      t.state.wait(filling, std::memory_order_acquire);
      seen = t.state.load(std::memory_order_acquire);
    } else if (t.state.compare_exchange_weak(seen, taken, std::memory_order_acq_rel)) {
      break;
    }
  }
  if (seen == filled) {
    std::lock_guard const guard{rs.lock};
    --rs.ahead;
    rs.changed.notify_all();
  }
  if (waited) {
    rs.waited.fetch_add(1);
    rs.wait_us.fetch_add(static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(clock_type::now() - asked).count()));
  }

  // One device buffer for all the column chunks, from the GPU's memory space.
  std::vector<std::size_t> offsets(t.ranges.size());
  std::size_t total = 0;
  for (std::size_t i = 0; i < t.ranges.size(); ++i) {
    offsets[i] = total;
    total += tpch_s3::aligned(static_cast<std::size_t>(t.ranges[i].size()));
  }
  ::cuda::stream_ref const sref{cudaStream_t{stream.value()}};
  rmm::device_buffer buffer(std::max<std::size_t>(total, 1), sref, mr);
  auto* const base = static_cast<std::uint8_t*>(buffer.data());
  std::vector<std::vector<drv::segment>> segments(t.files.size());
  std::vector<cudf::device_span<std::uint8_t const>> spans;
  for (std::size_t i = 0; i < t.ranges.size(); ++i) {
    auto const size = static_cast<std::size_t>(t.ranges[i].size());
    spans.emplace_back(base + offsets[i], size);
    if (size != 0) {
      segments[t.range_file[i]].push_back(
        {static_cast<std::uint64_t>(t.ranges[i].offset()), size, base + offsets[i]});
    }
  }

  auto const t0 = clock_type::now();
  // The chunks the cache holds, and those this read claims to fill.
  std::uint64_t resident = 0;
  for (std::size_t f = 0; f < t.handles.size(); ++f) {
    auto& handle = t.handles[f];
    if (!handle) { continue; }
    std::ignore = rt.cache->prepare(handle, false);  // memory for chunks that have none, if free
    std::ignore = rt.cache->pin(handle);
    resident += resident_bytes(segments[f], handle.hits());
  }
  rs.resident.fetch_add(resident);
  // The task's ticket (it stages what the cache does not hold) and its reads, a file each.
  auto context = rt.io->acquire_io_context(
    rt.io->acquire_ticket(cfile::io_capabilities::DEVICE,
                          cfile::io_intent::IN,
                          cfile::io_priority::TASK,
                          total - std::min<std::size_t>(total, resident),
                          t.ranges.size(),
                          cfile::placement{.gpu = t.gpu, .kind = cfile::store_kind::s3}));
  std::vector<cucascade::exec::semi_future<std::size_t>> reads;
  for (std::size_t f = 0; f < t.files.size(); ++f) {
    auto const file = context->open(t.files[f]->identity);
    reads.push_back(
      t.handles.empty() || !t.handles[f]
        ? context->device_readv_async(file, segments[f], stream.value())
        : context->device_readv_async(file, segments[f], stream.value(), t.handles[f]));
  }
  std::exception_ptr failed;
  for (auto& r : reads) {
    try {
      rs.bytes.fetch_add(std::move(r).get());
    } catch (...) {
      if (!failed) { failed = std::current_exception(); }
    }
  }
  t.handles.clear();  // the copies keep what they pinned; under prefetch, idle chunks go now
  context.reset();    // the ticket's staging is another task's
  auto const t1 = clock_type::now();
  if (failed) { std::rethrow_exception(failed); }
  if (rs.o.verify) {  // the chunks as they are on the device, whatever their order
    stream.synchronize();
    std::vector<char> back(total);
    if (cudaMemcpy(back.data(), buffer.data(), total, cudaMemcpyDeviceToHost) != cudaSuccess) {
      throw std::runtime_error("--verify: copy back");
    }
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < t.ranges.size(); ++i) {
      sum += std::hash<std::string_view>{}(
        {back.data() + offsets[i], static_cast<std::size_t>(t.ranges[i].size())});
    }
    rs.hash.fetch_add(sum);
  }

  if (rs.o.decode) {
#if CUCASCADE_CUDF_MEMORY_RESOURCES
    cudf::memory_resources resources{mr, mr};
#else
    rmm::device_async_resource_ref resources = mr;
#endif
    cudf::io::table_with_metadata out;
    if (t.files.size() == 1) {
      hs::hybrid_scan_reader reader(*t.files.front()->meta, *t.options);
      out = reader.materialize_all_columns(
        t.row_groups.front(),
        std::span<cudf::device_span<std::uint8_t const> const>(spans.data(), spans.size()),
        *t.options,
        sref,
        resources);
    } else {
      std::vector<pq::FileMetaData> metas;
      for (auto const* f : t.files) {
        metas.push_back(*f->meta);
      }
      hs::hybrid_scan_multifile reader(
        cudf::host_span<pq::FileMetaData const>(metas.data(), metas.size()), *t.options);
      out = reader.materialize_all_columns(
        cudf::host_span<std::vector<cudf::size_type> const>(t.row_groups.data(),
                                                            t.row_groups.size()),
        cudf::host_span<cudf::device_span<std::uint8_t const> const>(spans.data(), spans.size()),
        *t.options,
        sref,
        resources);
    }
    stream.synchronize();
    rs.rows.fetch_add(static_cast<std::uint64_t>(out.tbl->num_rows()));
    rs.out_bytes.fetch_add(static_cast<std::uint64_t>(out.tbl->alloc_size()));
  } else {
    stream.synchronize();
  }
  auto const t2 = clock_type::now();
  {
    std::lock_guard const guard{rs.lock};
    rs.read_s.push_back(seconds_between(t0, t1));
    rs.decode_s.push_back(seconds_between(t1, t2));
  }
}

/// A task thread of GPU @p gpu (the @p slot of o.gpus), the @p index of its pipeline.
void task_thread(run_state& rs, std::size_t slot, int index, std::latch& start)
{
  auto const gpu = rs.o.gpus[slot];
  std::ignore    = cudaSetDevice(gpu);
  tpch_s3::pin_current_thread(rs.rt.cpus_of.at(gpu));
  // Its tasks read through a driver set of its own, as a pipeline thread of Sirius does.
  cfile::io_executor::register_thread(gpu, index);
  // The thread's own stream: non-blocking (no implicit sync with the legacy default stream),
  // used by nothing else, for the copies of its reads and its decodes alike.
  rmm::cuda_stream const stream{rmm::cuda_stream::flags::non_blocking};
  bool own = true;
  try {
    rs.claim(stream.value());
  } catch (std::exception const& e) {
    rs.fail(e.what());
    own = false;
  }
  auto const mr = rs.rt.memory->get_memory_space(cmem::Tier::GPU, gpu)->get_default_allocator();
  // The thread's driver set is made with its first ticket: here, not in the timing.
  std::ignore =
    rs.rt.io->acquire_ticket(cfile::io_capabilities::DEVICE,
                             cfile::io_intent::IN,
                             cfile::io_priority::TASK,
                             0,
                             1,
                             cfile::placement{.gpu = gpu, .kind = cfile::store_kind::s3});
  start.arrive_and_wait();
  for (task* t = nullptr; own && rs.queues[slot].try_dequeue(t);) {
    try {
      run_task(rs, *t, stream, mr);
    } catch (std::exception const& e) {
      rs.fail(t->table + ": " + e.what());
    }
  }
}

struct run_result {
  int query{0};
  int iteration{0};
  std::size_t tasks{0};
  double wall{0};
  std::uint64_t bytes{0};
  std::uint64_t resident{0};
  std::uint64_t rows{0};
  std::uint64_t out_bytes{0};
  std::uint64_t errors{0};
  std::uint64_t prefetched{0}, overtaken{0}, waited{0}, fill_bytes{0}, fill_errors{0};
  double wait_s{0};
  double read_p50{0}, read_p99{0}, decode_p50{0};
  std::size_t streams{0};  ///< distinct streams of the task threads
  std::string first_error;
};

[[nodiscard]] run_result run_query(runtime& rt, query_plan& plan, options const& o, int iteration)
{
  auto rs = std::make_shared<run_state>(rt, o);
  // Publish every task before anything runs: round-robin over the GPUs, each on its GPU's
  // queue, and with a cache, the chunks it will read.
  for (std::size_t i = 0; i < plan.tasks.size(); ++i) {
    auto& t         = *plan.tasks[i];
    auto const slot = i % o.gpus.size();
    t.gpu           = o.gpus[slot];
    t.state.store(pending);
    t.handles.clear();
    if (rt.cache) {
      for (std::size_t f = 0; f < t.files.size(); ++f) {
        std::vector<cucascade::io::range> ranges;
        for (std::size_t r = 0; r < t.ranges.size(); ++r) {
          if (t.range_file[r] == f && t.ranges[r].size() != 0) {
            ranges.push_back({static_cast<std::size_t>(t.ranges[r].offset()),
                              static_cast<std::size_t>(t.ranges[r].size())});
          }
        }
        t.handles.push_back(
          rt.cache->fadvise(t.files[f]->identity, ranges, t.gpu, 1, o.rest.merge_max_gap));
      }
    }
    rs->queues[slot].enqueue(&t);
  }

  auto const threads = o.gpus.size() * o.pipeline;
  bool const ahead   = o.max_ahead_scans != 0;
  std::latch start(static_cast<std::ptrdiff_t>(threads + 1));
  std::vector<std::thread> pool;
  for (std::size_t s = 0; s < o.gpus.size(); ++s) {
    for (std::size_t i = 0; i < o.pipeline; ++i) {
      pool.emplace_back(task_thread, std::ref(*rs), s, static_cast<int>(i), std::ref(start));
    }
  }
  start.arrive_and_wait();
  auto const t0 = clock_type::now();
  std::thread reader;
  if (ahead) { reader = std::thread(read_ahead, rs, std::ref(plan)); }
  for (auto& t : pool) {
    t.join();
  }
  auto const t1 = clock_type::now();
  if (reader.joinable()) { reader.join(); }
  for (auto& t : plan.tasks) {
    t->handles.clear();
  }
  // Under prefetch nothing outlives its run: the evictor drops idle chunks on its next pass,
  // which this waits for, so that the next run does not find them.  Under lru they stay.
  if (rt.cache && o.cache == "prefetch") {
    rt.cache->evict_sync(std::numeric_limits<std::size_t>::max());
  }

  run_result r;
  r.query     = plan.query;
  r.iteration = iteration;
  r.tasks     = plan.tasks.size();
  r.wall      = seconds_between(t0, t1);
  r.bytes     = rs->bytes;
  r.resident  = rs->resident;
  if (o.verify) { std::cout << "verify: " << std::hex << rs->hash.load() << std::dec << "\n"; }
  r.rows        = rs->rows;
  r.out_bytes   = rs->out_bytes;
  r.errors      = rs->errors;
  r.prefetched  = rs->prefetched;
  r.overtaken   = rs->overtaken;
  r.waited      = rs->waited;
  r.wait_s      = static_cast<double>(rs->wait_us.load()) / 1e6;
  r.fill_bytes  = rs->fill_bytes;
  r.fill_errors = rs->fill_errors;
  {
    std::lock_guard const guard{rs->lock};
    r.read_p50    = tpch_s3::percentile(rs->read_s, 0.5);
    r.read_p99    = tpch_s3::percentile(rs->read_s, 0.99);
    r.decode_p50  = tpch_s3::percentile(rs->decode_s, 0.5);
    r.first_error = rs->first_error;
    r.streams     = rs->streams.size();
  }
  return r;
}

void print_result(run_result const& r, runtime const& rt)
{
  auto const rate = [&](std::uint64_t b) { return r.wall > 0 ? to_gib(b) / r.wall : 0.0; };
  std::cout << std::fixed << std::setprecision(2) << "q" << r.query << " #" << r.iteration << ": "
            << r.tasks << " tasks on " << r.streams << " streams, " << format_bytes(r.bytes)
            << " in " << r.wall << " s = " << rate(r.bytes) << " GiB/s | task read p50 "
            << r.read_p50 << " s, p99 " << r.read_p99 << " s, decode p50 " << r.decode_p50 << " s";
  if (r.rows != 0) { std::cout << " | " << r.rows << " rows, " << format_bytes(r.out_bytes); }
  if (rt.cache) {
    std::cout << " | cache: " << std::setprecision(1)
              << (r.bytes != 0 ? 100.0 * to_gib(r.resident) / to_gib(r.bytes) : 0.0)
              << "% resident at read; read-ahead " << r.prefetched << " filled ("
              << format_bytes(r.fill_bytes) << "), " << r.overtaken << " overtaken, " << r.waited
              << " waited " << std::setprecision(2) << r.wait_s << " s";
    if (r.fill_errors != 0) { std::cout << ", " << r.fill_errors << " FILL ERRORS"; }
  }
  if (r.errors != 0) { std::cout << " | " << r.errors << " ERRORS, first: " << r.first_error; }
  std::cout << "\n";
}

void append_json(options const& o, run_result const& r)
{
  if (o.json.empty()) { return; }
  std::ofstream out(o.json, std::ios::app);
  out << "{\"options\":{";
  for (std::size_t i = 0; i < o.given.size(); ++i) {
    out << (i != 0 ? "," : "") << "\"" << tpch_s3::json_escape(o.given[i].first) << "\":\""
        << tpch_s3::json_escape(o.given[i].second) << "\"";
  }
  out << "},\"query\":" << r.query << ",\"iteration\":" << r.iteration << ",\"tasks\":" << r.tasks
      << ",\"wall_s\":" << r.wall << ",\"bytes\":" << r.bytes
      << ",\"gib_per_s\":" << (r.wall > 0 ? to_gib(r.bytes) / r.wall : 0.0)
      << ",\"resident_bytes\":" << r.resident << ",\"rows\":" << r.rows
      << ",\"out_bytes\":" << r.out_bytes << ",\"read_p50_s\":" << r.read_p50
      << ",\"read_p99_s\":" << r.read_p99 << ",\"decode_p50_s\":" << r.decode_p50
      << ",\"prefetched\":" << r.prefetched << ",\"overtaken\":" << r.overtaken
      << ",\"waited\":" << r.waited << ",\"wait_s\":" << r.wait_s
      << ",\"fill_bytes\":" << r.fill_bytes << ",\"fill_errors\":" << r.fill_errors
      << ",\"streams\":" << r.streams << ",\"errors\":" << r.errors << "}\n";
}

int run(int argc, char** argv)
{
  auto const o = parse_options(argc, argv);
  tpch_s3::apply_log_level(o.log_level);
  auto const flags = o.cuda_sync == "blocking" ? cudaDeviceScheduleBlockingSync
                     : o.cuda_sync == "spin"   ? cudaDeviceScheduleSpin
                                               : cudaDeviceScheduleAuto;
  for (auto const g : o.gpus) {
    rmm::cuda_set_device_raii const on{rmm::cuda_device_id{g}};
    if (auto const st = cudaSetDeviceFlags(static_cast<unsigned>(flags)); st != cudaSuccess) {
      throw std::runtime_error(std::string{"cudaSetDeviceFlags: "} + cudaGetErrorString(st));
    }
  }

  auto const profile = load_profile(o.profile);
  auto queries       = o.queries;
  if (queries.empty()) {
    for (auto const& [q, tables] : profile) {
      queries.push_back(q);
    }
  }
  std::set<std::string> tables;
  for (auto const q : queries) {
    if (profile.count(q) == 0) {
      throw std::invalid_argument("the profile has no query " + std::to_string(q));
    }
    for (auto const& t : profile.at(q)) {
      tables.insert(t.table);
    }
  }

  auto rt = build_runtime(o, tpch_s3::load_credentials());
  std::cout << o.gpus.size() << " GPUs x " << o.pipeline << " task threads; "
            << (o.n_drivers != 0 ? std::to_string(o.n_drivers) + " drivers per NIC"
                                 : std::string{"a driver per task thread"})
            << " x " << o.connections << " connections; cache " << o.cache << ", read-ahead "
            << o.max_ahead_scans << "\n";

  auto const t_meta = clock_type::now();
  auto const files  = discover_files(rt, o, tables);
  std::vector<query_plan> plans;
  for (auto const q : queries) {
    plans.push_back(plan_query(q, profile.at(q), files, o));
    auto const& p = plans.back();
    std::cout << "q" << q << ": " << p.tasks.size() << " tasks, " << format_bytes(p.compressed)
              << " to read (" << format_bytes(p.uncompressed) << " uncompressed)\n";
  }
  std::cout << "files and plans in " << std::setprecision(2) << std::fixed
            << seconds_between(t_meta, clock_type::now()) << " s\n";
  // Open the drivers' connections before the first run.
  std::ignore = rt.io->warmup(files.begin()->second.front().identity.uri);

  std::uint64_t bytes  = 0;
  std::uint64_t errors = 0;
  double wall          = 0;
  for (auto& plan : plans) {
    for (int i = 0; i < o.iterations; ++i) {
      auto const r = run_query(rt, plan, o, i);
      print_result(r, rt);
      append_json(o, r);
      bytes += r.bytes;
      wall += r.wall;
      errors += r.errors + r.fill_errors;
    }
  }
  std::cout << std::fixed << std::setprecision(2) << "TOTAL: " << format_bytes(bytes) << " in "
            << wall << " s = " << (wall > 0 ? to_gib(bytes) / wall : 0.0) << " GiB/s"
            << (errors != 0 ? ", ERRORS" : "") << "\n";
  plans.clear();  // their cache handles before the cache
  return errors == 0 ? 0 : 2;
}

}  // namespace
}  // namespace tpch_io

int main(int argc, char** argv)
{
  try {
    return tpch_io::run(argc, argv);
  } catch (std::exception const& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
