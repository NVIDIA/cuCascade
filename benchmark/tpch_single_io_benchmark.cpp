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

// The same TPC-H scans as tpch_io_benchmark, on the lowest I/O component alone: --drivers REST
// drivers (one worker thread, one io_uring ring, --connections connections each) leaving from one
// NIC.  No
// io_executor, no cache, no read-ahead, one GPU at most.
//
//   --mode=io      the tasks' column chunks into host memory, straight from the driver
//   --mode=dio     into device memory, through a device planner over the driver: its staging
//                  arena takes pinned blocks from a fixed-size resource of --staging bytes,
//                  allocated before the timing
//   --mode=decode  dio, then each task's table materialized (hybrid scan) and dropped
//
// The tasks are those of tpch_io_benchmark (--scan_size_chunk of the needed columns each).  One
// thread keeps --inflight of them in flight: it issues a task's reads (one request per file),
// and as the oldest task completes (decoding it with --mode=decode) issues the next.

#include "tpch_s3_common.hpp"

#include <cucascade/memory/numa_region_pinned_host_allocator.hpp>

#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <new>
#include <thread>
#include <utility>

// Per-task timing and the drivers' counters: on by default, -DTPCH_IO_STATS=0 compiles them out
// (only the run's wall clock and its bytes stay).
#ifndef TPCH_IO_STATS
#define TPCH_IO_STATS 1
#endif
#if TPCH_IO_STATS
#define IO_STAT(...) __VA_ARGS__
#else
#define IO_STAT(...)
#endif

namespace tpch_single_io {
namespace {

namespace drv  = cucascade::io::driver;
namespace cmem = cucascade::memory;
namespace s3   = cucascade::io::rest::s3;
namespace pq   = cudf::io::parquet;
namespace hs   = cudf::io::parquet::experimental;

using tpch_s3::clock_type;
using tpch_s3::format_bytes;
using tpch_s3::GiB;
using tpch_s3::MiB;
using tpch_s3::seconds_between;
using tpch_s3::to_gib;
using planner_type = drv::rest_device_planner<drv::rest_reader>;

//===----------------------------------------------------------------------===//
// Options
//===----------------------------------------------------------------------===//

constexpr char const* usage =
  R"(tpch_single_io_benchmark: TPC-H scans from S3 through one REST driver

  --bucket=s3://BUCKET/PREFIX  the dataset: PREFIX/<table>/*.parquet (required)
  --profile=FILE               {"queries": {"1": {"lineitem": ["l_quantity", ...]}, ...}} (required)
  --queries=1,3,6              queries to run, one after the other (default: all of the profile)
  --mode=io|dio|decode         io: into host memory; dio: into device memory through staging;
                               decode: dio, then materialize each task's table (default io)
  --gpu=N                      the GPU of dio and decode (default 0)
  --nic=NAME[,NAME...]         the NICs the drivers leave from (default: the first routed NIC
                               on the GPU's NUMA node)
  --drivers=N                  REST drivers on each NIC, each its own worker, ring and share of
                               the cores; in-flight slot k reads through driver k mod (NICs x N)
                               (default 1)
  --hugepages=0|1              io: back the slots' buffers with transparent huge pages
                               (madvise), so kTLS decrypts into 2 MiB pages (default 0)
  --shared_buffer=0|1          io: every task of a NIC reads into the same buffer, as large as one
                               task, on the NIC's node.  The bytes are overwritten: it measures
                               the receive path with destinations that stay in L3 (default 0)
  --issuers=N                  threads that issue and reap the tasks, each the slots of every N-th
                               NIC's drivers, on a core of the NIC's node (default 1; 0: one per
                               NIC)
  --main_cpu=N                 the CPU of this thread (default: the last free core of the first
                               NIC's node, which no driver gets)
  --driver_cpus=LIST           the CPUs of the drivers and their io-wq, split between the drivers
                               by physical core (one NIC only; default: see --driver_cores)
  --start_at=EPOCH             after planning, wait until this Unix time (s) to start reading,
                               to line up concurrent processes
  --driver_per_cpu=0|1         give each driver logical CPUs of its own (one per driver when
                               --drivers equals them), first hyperthreads first, instead of whole
                               physical cores (default 0)
  --driver_cores=N             physical cores of each NIC's drivers and their io-wq (default 0:
                               the NIC's share of its node's cores but the IRQ cores)
  --connections=N              connections of each driver (default 128)
  --min_max=MIN,MAX            physical GET size range (default 4,16 MiB)
  --inflight=N                 tasks in flight at once (default 8)
  --scan_size_chunk=SIZE       uncompressed bytes of the needed columns per task (default 256)
  --raw_chunk=SIZE             ignore the columns: read the tables' files whole, front to back,
                               in GETs of this size (sets --min_max); a task is then
                               --scan_size_chunk contiguous bytes of one file (io, dio; default
                               0: the column chunks)
  --iterations=N               runs of each query (default 1)

 Staging (dio, decode):
  --staging=SIZE               the pinned staging arena: a fixed-size resource of this many bytes,
                               all of it allocated before the timing (default 1GiB)
  --staging_block=SIZE         its block (default 1)
  --h2d_chunk=SIZE             a chunk: most staging one copy to the device moves (default 16)
  --staging_slots=N            chunks fetching at once (default 0: one per connection)

 REST transport (cuCascade's rest::config defaults unless given):
  --receive_buffer=SIZE        bytes per receive of a connection
  --recv_waitall=0|1           MSG_WAITALL on body receives
  --so_rcvbuf=SIZE             SO_RCVBUF (0: autotuned)
  --min_mtu=BYTES              reject connections of a smaller MTU (0: off)
  --mtu_reject_bench=S         seconds a frontend below --min_mtu is passed over (0: never)
  --dns_accumulate=0|1         union DNS answers over time: connections spread over more
                               front-end addresses
  --dns_max_addresses=N        addresses kept per host
  --dns_ttl=S                  DNS answer lifetime, seconds
  --connect_timeout_ms=N       TCP connect plus TLS handshake bound of one connection
  --tls_recv=auto|inline|iowq  where kTLS receives decrypt: in the driver's task work (inline)
                               or on io-wq workers (iowq); auto: iowq on EC2
  --iowq_max=BOUND,UNBOUND     io-wq workers of each driver's ring (0: the kernel's default)

 Other:
  --region=NAME                default $AWS_REGION, else eu-west-2
  --endpoint=URL               default https://s3.<region>.amazonaws.com
  --json=FILE                  append one JSON line per run
  --log_level=LEVEL            cuCascade's: trace..off (default error)

SIZE takes a unit (KiB, MiB, GiB; k, m, g); a bare number is MiB.
)";

struct options {
  std::string bucket;
  std::string profile;
  std::vector<int> queries;
  std::string mode{"io"};
  int gpu{0};
  std::vector<std::string> nics;
  std::size_t drivers{1};
  std::size_t driver_cores{0};
  bool driver_per_cpu{false};
  int main_cpu{-1};
  std::size_t issuers{1};
  bool hugepages{false};
  bool shared_buffer{false};
  std::vector<int> driver_cpus;
  double start_at{0};
  std::size_t connections{128};
  std::size_t min_io{4 * MiB};
  std::size_t max_io{16 * MiB};
  std::size_t inflight{8};
  std::size_t scan_size_chunk{256 * MiB};
  std::size_t raw_chunk{0};
  int iterations{1};
  std::size_t staging{1 * GiB};
  std::size_t staging_block{1 * MiB};
  std::size_t h2d_chunk{16 * MiB};
  std::size_t staging_slots{0};
  cucascade::io::rest::config rest;
  std::string region;
  std::string endpoint;
  std::string json;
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
    } else if (k == "mode") {
      o.mode = v;
    } else if (k == "gpu") {
      o.gpu = std::stoi(v);
    } else if (k == "nic") {
      o.nics.clear();
      for (std::size_t from = 0; from <= v.size();) {
        auto const comma = std::min(v.find(',', from), v.size());
        if (comma > from) { o.nics.push_back(v.substr(from, comma - from)); }
        from = comma + 1;
      }
    } else if (k == "driver_cpus") {
      o.driver_cpus = cmem::parse_cpu_list(v);
    } else if (k == "start_at") {
      o.start_at = std::stod(v);
    } else if (k == "shared_buffer") {
      o.shared_buffer = v != "0";
    } else if (k == "hugepages") {
      o.hugepages = v != "0";
    } else if (k == "issuers") {
      o.issuers = std::stoull(v);
    } else if (k == "main_cpu") {
      o.main_cpu = std::stoi(v);
    } else if (k == "driver_per_cpu") {
      o.driver_per_cpu = v != "0";
    } else if (k == "driver_cores") {
      o.driver_cores = std::stoull(v);
    } else if (k == "drivers") {
      o.drivers = std::stoull(v);
    } else if (k == "connections") {
      o.connections = std::stoull(v);
    } else if (k == "min_max") {
      auto const comma = v.find(',');
      if (comma == std::string::npos) { throw std::invalid_argument("--min_max=MIN,MAX"); }
      o.min_io = parse_size(v.substr(0, comma));
      o.max_io = parse_size(v.substr(comma + 1));
    } else if (k == "inflight") {
      o.inflight = std::stoull(v);
    } else if (k == "scan_size_chunk") {
      o.scan_size_chunk = parse_size(v);
    } else if (k == "raw_chunk") {
      o.raw_chunk = parse_size(v);
      o.min_io    = o.raw_chunk;
      o.max_io    = o.raw_chunk;
    } else if (k == "iterations") {
      o.iterations = std::stoi(v);
    } else if (k == "staging") {
      o.staging = parse_size(v);
    } else if (k == "staging_block") {
      o.staging_block = parse_size(v);
    } else if (k == "h2d_chunk") {
      o.h2d_chunk = parse_size(v);
    } else if (k == "staging_slots") {
      o.staging_slots = std::stoull(v);
    } else if (k == "receive_buffer") {
      r.receive_buffer_bytes = parse_size(v);
    } else if (k == "recv_waitall") {
      r.recv_waitall = v != "0";
    } else if (k == "so_rcvbuf") {
      r.so_rcvbuf = static_cast<int>(parse_size(v));
    } else if (k == "min_mtu") {
      r.min_mtu = std::stoull(v);
    } else if (k == "mtu_reject_bench") {
      r.mtu_reject_bench = std::chrono::seconds{std::stoll(v)};
    } else if (k == "dns_accumulate") {
      r.dns_accumulate = v != "0";
    } else if (k == "dns_max_addresses") {
      r.dns_max_addresses = std::stoull(v);
    } else if (k == "dns_ttl") {
      r.dns_ttl = std::chrono::seconds{std::stoll(v)};
    } else if (k == "tls_recv") {
      if (v == "inline") {
        r.tls.placement = cucascade::io::tls::recv_placement::inline_;
      } else if (v == "iowq") {
        r.tls.placement = cucascade::io::tls::recv_placement::iowq;
      } else if (v == "auto") {
        r.tls.placement = cucascade::io::tls::recv_placement::automatic;
      } else {
        throw std::invalid_argument("--tls_recv: auto, inline or iowq");
      }
    } else if (k == "iowq_max") {
      auto const comma = v.find(',');
      if (comma == std::string::npos) { throw std::invalid_argument("--iowq_max=BOUND,UNBOUND"); }
      r.iowq_max_bound   = static_cast<unsigned>(std::stoul(v.substr(0, comma)));
      r.iowq_max_unbound = static_cast<unsigned>(std::stoul(v.substr(comma + 1)));
    } else if (k == "connect_timeout_ms") {
      r.connect_timeout = std::chrono::milliseconds{std::stoll(v)};
    } else if (k == "region") {
      o.region = v;
    } else if (k == "endpoint") {
      o.endpoint = v;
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
  if (o.mode != "io" && o.mode != "dio" && o.mode != "decode") {
    throw std::invalid_argument("--mode: io, dio or decode");
  }
  if (o.shared_buffer && o.mode != "io") {
    throw std::invalid_argument("--shared_buffer: --mode=io only");
  }
  if (o.raw_chunk != 0 && (o.mode == "decode" || o.min_io != o.raw_chunk ||
                           o.max_io != o.raw_chunk || o.scan_size_chunk % o.raw_chunk != 0)) {
    throw std::invalid_argument(
      "--raw_chunk: io or dio, without --min_max, and --scan_size_chunk a multiple of it");
  }
  if (o.inflight == 0 || o.iterations < 1 || o.drivers == 0) {
    throw std::invalid_argument("--drivers, --inflight and --iterations must not be 0");
  }
  if (o.h2d_chunk < o.staging_block || o.staging < o.h2d_chunk) {
    throw std::invalid_argument("--staging >= --h2d_chunk >= --staging_block");
  }
  if (o.region.empty()) {
    auto const* env = std::getenv("AWS_REGION");
    o.region        = env != nullptr && *env != '\0' ? env : "eu-west-2";
  }
  if (o.endpoint.empty()) { o.endpoint = "https://s3." + o.region + ".amazonaws.com"; }
  auto& r             = o.rest;
  r.max_connections   = o.connections;
  r.queue_depth       = std::max<std::size_t>(r.queue_depth, 2 * o.connections + 64);
  r.min_segment_bytes = o.min_io;
  r.max_segment_bytes = o.max_io;
  r.validate();
  return o;
}

//===----------------------------------------------------------------------===//
// The profile, the files and the tasks (as tpch_io_benchmark has them).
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

struct file_info {
  std::string table;
  drv::rest_object object;  ///< bucket, key, size and ETag: what a read names
  std::shared_ptr<pq::FileMetaData const> meta;
};

/// List the tables' files and read their footers, all through @p reader.
[[nodiscard]] std::map<std::string, std::vector<file_info>> discover_files(
  drv::rest_reader& reader, options const& o, std::set<std::string> const& tables)
{
  auto const where = tpch_s3::parse_s3_uri(o.bucket);
  std::vector<file_info> all;
  for (auto const& table : tables) {
    auto const prefix = (where.prefix.empty() ? "" : where.prefix + "/") + table + "/";
    auto entries      = tpch_s3::list_objects(reader, where.bucket, prefix);
    std::sort(entries.begin(), entries.end(), [](auto const& a, auto const& b) {
      return tpch_s3::natural_less(a.key, b.key);
    });
    for (auto const& e : entries) {
      if (!e.key.ends_with(".parquet")) { continue; }
      file_info f;
      f.table         = table;
      f.object.bucket = where.bucket;
      f.object.key    = e.key;
      all.push_back(std::move(f));
    }
  }
  // The last MiB of every file at once (size and ETag come with it), again for a longer footer.
  std::vector<cucascade::exec::semi_future<drv::rest_tail>> tails;
  for (auto const& f : all) {
    tails.push_back(reader.tail(f.object.bucket, f.object.key, MiB));
  }
  auto const options = cudf::io::parquet_reader_options::builder().build();
  for (std::size_t i = 0; i < all.size(); ++i) {
    auto& f          = all[i];
    auto t           = std::move(tails[i]).get(std::chrono::seconds{120});
    f.object.size    = t.object.size;
    f.object.etag    = t.object.etag;
    std::size_t need = 0;
    auto footer      = tpch_s3::footer_of(t.bytes, f.object.size, &need);
    if (!footer) {
      auto again = reader.tail(f.object.bucket, f.object.key, need).get(std::chrono::seconds{120});
      footer     = tpch_s3::footer_of(again.bytes, f.object.size, &need);
      if (!footer) { throw std::runtime_error("no footer in " + f.object.key); }
    }
#if CUCASCADE_CUDF_MEMORY_RESOURCES
    std::span<std::uint8_t const> const bytes(footer->data(), footer->size());
#else
    cudf::host_span<std::uint8_t const> const bytes(footer->data(), footer->size());
#endif
    f.meta = std::make_shared<pq::FileMetaData const>(
      hs::hybrid_scan_reader(bytes, options).parquet_metadata());
  }
  std::map<std::string, std::vector<file_info>> out;
  for (auto& f : all) {
    out[f.table].push_back(std::move(f));
  }
  for (auto const& [table, files] : out) {
    std::uint64_t bytes = 0;
    for (auto const& f : files) {
      bytes += f.object.size;
    }
    std::cout << "  " << std::setw(9) << table << ": " << std::setw(5) << files.size() << " files, "
              << format_bytes(bytes) << "\n";
  }
  return out;
}

struct task {
  std::string table;
  cudf::io::parquet_reader_options const* options{nullptr};
  std::vector<file_info const*> files;
  std::vector<std::vector<cudf::size_type>> row_groups;  ///< per file
  std::vector<cudf::io::text::byte_range_info> ranges;   ///< column chunks, in the reader's order
  std::vector<std::size_t> range_file;                   ///< the file of each range
  std::size_t buffer_bytes{0};                           ///< the ranges, each 256-byte aligned
  std::uint64_t compressed{0};
  std::uint64_t uncompressed{0};
};

struct query_plan {
  int query{0};
  std::vector<std::unique_ptr<cudf::io::parquet_reader_options>> options;  ///< one per table
  std::vector<task> tasks;
  std::uint64_t compressed{0};
  std::uint64_t uncompressed{0};
};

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
    t.buffer_bytes += tpch_s3::aligned(static_cast<std::size_t>(r.size()));
  }
}

/// The tables' files whole: tasks of --scan_size_chunk contiguous bytes, which the driver cuts
/// into GETs of --raw_chunk (its smallest and largest).
[[nodiscard]] query_plan plan_raw(int query,
                                  query_columns const& wanted,
                                  std::map<std::string, std::vector<file_info>> const& files,
                                  options const& o)
{
  query_plan plan;
  plan.query = query;
  for (auto const& entry : wanted) {
    for (auto const& f : files.at(entry.table)) {
      for (std::uint64_t at = 0; at < f.object.size;) {
        auto const size = std::min<std::uint64_t>(o.scan_size_chunk, f.object.size - at);
        task t;
        t.table = entry.table;
        t.files.push_back(&f);
        t.ranges.emplace_back(static_cast<std::int64_t>(at), static_cast<std::int64_t>(size));
        t.range_file.push_back(0);
        t.buffer_bytes = tpch_s3::aligned(static_cast<std::size_t>(size));
        t.compressed   = size;
        t.uncompressed = size;
        plan.compressed += size;
        plan.uncompressed += size;
        plan.tasks.push_back(std::move(t));
        at += size;
      }
    }
  }
  return plan;
}

[[nodiscard]] query_plan plan_query(int query,
                                    query_columns const& wanted,
                                    std::map<std::string, std::vector<file_info>> const& files,
                                    options const& o)
{
  query_plan plan;
  plan.query = query;
  for (auto const& entry : wanted) {
    auto const& reader_options =
      *plan.options.emplace_back(std::make_unique<cudf::io::parquet_reader_options>(
        cudf::io::parquet_reader_options::builder().column_names(entry.columns).build()));
    task current;
    auto close = [&] {
      if (!current.files.empty()) { plan.tasks.push_back(std::move(current)); }
      current         = task{};
      current.table   = entry.table;
      current.options = &reader_options;
    };
    close();
    for (auto const& f : files.at(entry.table)) {
      auto const& meta = *f.meta;
      if (meta.row_groups.empty()) { continue; }
      std::vector<std::size_t> at;
      auto const& first = meta.row_groups.front().columns;
      for (auto const& name : entry.columns) {
        auto const it = std::find_if(first.begin(), first.end(), [&](pq::ColumnChunk const& c) {
          return !c.meta_data.path_in_schema.empty() && c.meta_data.path_in_schema.front() == name;
        });
        if (it == first.end()) { throw std::runtime_error(f.object.key + " has no " + name); }
        at.push_back(static_cast<std::size_t>(it - first.begin()));
      }
      for (std::size_t rg = 0; rg < meta.row_groups.size(); ++rg) {
        if (current.files.empty() || current.files.back() != &f) {
          current.files.push_back(&f);
          current.row_groups.emplace_back();
        }
        current.row_groups.back().push_back(static_cast<cudf::size_type>(rg));
        for (auto const c : at) {
          current.uncompressed += static_cast<std::uint64_t>(
            meta.row_groups[rg].columns[c].meta_data.total_uncompressed_size);
        }
        if (current.uncompressed >= o.scan_size_chunk) { close(); }
      }
    }
    close();
  }
  for (auto& t : plan.tasks) {
    compute_ranges(t);
    plan.compressed += t.compressed;
    plan.uncompressed += t.uncompressed;
  }
  return plan;
}

//===----------------------------------------------------------------------===//
// The driver: one REST reader, or one device planner over one.
//===----------------------------------------------------------------------===//

/// The hyperthreads of @p cpu's physical core, @p cpu among them.
[[nodiscard]] std::vector<int> siblings_of(int cpu)
{
  auto const text = tpch_s3::read_text("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                                       "/topology/thread_siblings_list");
  auto list       = text.empty() ? std::vector<int>{} : cmem::parse_cpu_list(text);
  if (list.empty()) { list.push_back(cpu); }
  return list;
}

struct runtime {
  int numa{0};                    ///< of the first NIC: the staging's node
  std::vector<int> driver_numa;   ///< the NUMA node of each driver's NIC
  std::vector<int> driver_cpus0;  ///< a CPU of each driver: where its slots' buffers are touched
  std::vector<std::size_t> driver_issuer;     ///< the issuer of each driver's slots
  std::vector<std::vector<int>> issuer_cpus;  ///< where each issuer runs
  /// dio, decode: the pinned staging, all of it allocated up front; outlives the planner.
  std::unique_ptr<cmem::numa_region_pinned_host_memory_resource> pinned;
  std::unique_ptr<cmem::fixed_size_host_memory_resource> staging;
  std::unique_ptr<rmm::mr::cuda_async_memory_resource> device;  ///< dio, decode
  std::vector<std::unique_ptr<drv::rest_reader>> readers;       ///< io: one per driver
  std::vector<std::unique_ptr<planner_type>> planners;          ///< dio, decode: one per driver
  [[nodiscard]] std::size_t drivers() const
  {
    return planners.empty() ? readers.size() : planners.size();
  }
  [[nodiscard]] drv::rest_reader& rest(std::size_t d = 0)
  {
    return planners.empty() ? *readers[d] : planners[d]->reader();
  }
  /// The counters of all the drivers, summed.
  [[nodiscard]] drv::rest_driver_stats stats()
  {
    drv::rest_driver_stats t;
    for (std::size_t d = 0; d < drivers(); ++d) {
      auto const s = rest(d).stats();
      t.gets += s.gets;
      t.get_bytes += s.get_bytes;
      t.get_ns += s.get_ns;
      t.attempts += s.attempts;
      t.retries += s.retries;
      t.throttled += s.throttled;
      t.connects += s.connects;
      t.timeouts += s.timeouts;
      t.errors += s.errors;
      t.mtu_rejects += s.mtu_rejects;
      t.mtu_fallbacks += s.mtu_fallbacks;
      t.ktls_sessions += s.ktls_sessions;
      if (s.mss_min != 0 && (t.mss_min == 0 || s.mss_min < t.mss_min)) { t.mss_min = s.mss_min; }
      t.mss_max = std::max(t.mss_max, s.mss_max);
    }
    return t;
  }
};

[[nodiscard]] runtime build_runtime(options const& o, s3::static_credentials const& credentials)
{
  runtime rt;
  // The NIC, and the GPU's NUMA node it should be on.
  cmem::topology_discovery discovery;
  if (!discovery.discover()) { throw std::runtime_error("topology discovery failed"); }
  int gpu_numa = 0;
  for (auto const& g : discovery.get_topology().gpus) {
    if (static_cast<int>(g.id) == o.gpu) { gpu_numa = std::max(g.numa_node, 0); }
  }
  auto const nics = cmem::discover_routed_nics();
  std::vector<cmem::routed_nic const*> chosen;
  if (o.nics.empty()) {
    for (auto const& n : nics) {
      if ((!n.source_ipv4.empty() || !n.source_ipv6.empty()) && n.topology.numa_node == gpu_numa) {
        chosen.push_back(&n);
        break;
      }
    }
    if (chosen.empty()) { throw std::runtime_error("no routed NIC on the GPU's NUMA node"); }
  }
  for (auto const& name : o.nics) {
    auto const it = std::find_if(nics.begin(), nics.end(), [&](auto const& n) {
      return n.topology.interface == name && (!n.source_ipv4.empty() || !n.source_ipv6.empty());
    });
    if (it == nics.end()) { throw std::runtime_error("no routed NIC " + name); }
    chosen.push_back(&*it);
  }
  rt.numa = std::max(chosen.front()->topology.numa_node, 0);

  // Each NIC's drivers, and their io-wq, on cores of the NIC's node but those of any NIC's queue
  // IRQs (siblings too): the node's cores split between the chosen NICs on it, in blocks.  This
  // thread on the last core of the first NIC's node, which no driver gets.
  std::set<int> irq_cores;
  for (auto const& n : nics) {
    for (auto const c : n.topology.irq_cpus) {
      for (auto const s : siblings_of(c)) {
        irq_cores.insert(s);
      }
    }
  }
  std::map<int, std::vector<std::vector<int>>> node_cores;  ///< node -> its free cores' CPUs
  for (auto const* nic : chosen) {
    auto const node = std::max(nic->topology.numa_node, 0);
    if (node_cores.count(node) != 0) { continue; }
    std::map<int, std::vector<int>> cores;  ///< by first hyperthread
    for (auto const c : nic->topology.node_cpus) {
      if (irq_cores.count(c) != 0) { continue; }
      auto const sib = siblings_of(c);
      cores[*std::min_element(sib.begin(), sib.end())].push_back(c);
    }
    auto& list = node_cores[node];
    for (auto& [first, cpus] : cores) {
      list.push_back(std::move(cpus));
    }
  }
  if (!o.driver_cpus.empty()) {  // the given CPUs, by physical core, are the NIC's
    if (chosen.size() != 1) { throw std::runtime_error("--driver_cpus takes one NIC"); }
    std::map<int, std::vector<int>> cores;
    for (auto const c : o.driver_cpus) {
      auto const sib = siblings_of(c);
      cores[*std::min_element(sib.begin(), sib.end())].push_back(c);
    }
    auto& list = node_cores[rt.numa];
    list.clear();
    for (auto& [first, cpus] : cores) {
      list.push_back(std::move(cpus));
    }
    if (o.main_cpu < 0) { throw std::runtime_error("--driver_cpus needs --main_cpu"); }
  }
  if (o.main_cpu >= 0 && o.driver_cpus.empty()) {  // its core is no driver's
    auto const sib = siblings_of(o.main_cpu);
    for (auto& [node, list] : node_cores) {
      std::erase_if(list, [&](auto const& core) {
        return std::find(core.begin(), core.end(), sib.front()) != core.end();
      });
    }
  }
  auto& first_node = node_cores[rt.numa];
  if (first_node.size() < 2) { throw std::runtime_error("too few cores on the NIC's node"); }
  auto const mine = o.main_cpu >= 0 ? std::vector<int>{o.main_cpu} : first_node.back();
  if (o.main_cpu < 0) { first_node.pop_back(); }
  // --issuers: an issuer per group of NICs, on a core of the group's first NIC's node: this
  // thread's on the first node, the last free core of any other.
  std::size_t const n_issuers =
    o.issuers == 0 ? chosen.size() : std::min<std::size_t>(o.issuers, chosen.size());
  std::map<int, std::vector<int>> node_issuer_cpus{{rt.numa, mine}};
  for (std::size_t g = 0; g < n_issuers && n_issuers > 1; ++g) {
    auto const node = std::max(chosen[g]->topology.numa_node, 0);
    if (node_issuer_cpus.count(node) == 0) {
      auto& list = node_cores[node];
      if (list.size() < 2) { throw std::runtime_error("too few cores for an issuer"); }
      node_issuer_cpus[node] = list.back();
      list.pop_back();
    }
    rt.issuer_cpus.push_back(node_issuer_cpus[node]);
  }
  if (n_issuers <= 1) { rt.issuer_cpus.push_back(mine); }
  std::map<int, std::size_t> nics_on_node, placed_on_node;
  for (auto const* nic : chosen) {
    ++nics_on_node[std::max(nic->topology.numa_node, 0)];
  }
  std::size_t const n_drivers = chosen.size() * o.drivers;
  std::vector<std::vector<int>> driver_cpus(n_drivers);
  std::vector<cmem::routed_nic const*> driver_nic(n_drivers);
  for (std::size_t k = 0; k < chosen.size(); ++k) {
    auto const node   = std::max(chosen[k]->topology.numa_node, 0);
    auto const& cores = node_cores[node];
    auto const share  = cores.size() / nics_on_node[node];
    auto const from   = share * placed_on_node[node]++;
    auto const take   = o.driver_cores == 0 ? share : std::min(share, o.driver_cores);
    if (o.driver_per_cpu) {
      // Driver j of the NIC: every --drivers-th logical CPU of the block from the j-th, the
      // first hyperthread of every core before any second one.
      std::vector<int> flat;
      for (std::size_t h = 0; h < 2; ++h) {
        for (std::size_t c = 0; c < take; ++c) {
          if (cores[from + c].size() > h) { flat.push_back(cores[from + c][h]); }
        }
      }
      if (flat.size() < o.drivers) {
        throw std::runtime_error("fewer CPUs than --drivers on " + chosen[k]->topology.interface);
      }
      for (std::size_t c = 0; c < flat.size(); ++c) {
        driver_cpus[k * o.drivers + c % o.drivers].push_back(flat[c]);
      }
    } else {
      if (take < o.drivers) {
        throw std::runtime_error("fewer cores than --drivers on " + chosen[k]->topology.interface);
      }
      // Driver j of the NIC: every --drivers-th core of the NIC's block from the j-th.
      for (std::size_t c = 0; c < take; ++c) {
        auto& cpus = driver_cpus[k * o.drivers + c % o.drivers];
        cpus.insert(cpus.end(), cores[from + c].begin(), cores[from + c].end());
      }
    }
    for (std::size_t j = 0; j < o.drivers; ++j) {
      driver_nic[k * o.drivers + j] = chosen[k];
    }
    for (std::size_t j = 0; j < o.drivers; ++j) {
      rt.driver_issuer.push_back(k % std::max<std::size_t>(n_issuers, 1));
    }
  }
  for (std::size_t d = 0; d < n_drivers; ++d) {
    std::sort(driver_cpus[d].begin(), driver_cpus[d].end());
    rt.driver_numa.push_back(std::max(driver_nic[d]->topology.numa_node, 0));
    rt.driver_cpus0.push_back(driver_cpus[d].front());
  }
  // This thread is pinned only once the drivers exist: a driver's worker narrows the affinity it
  // inherits to its CPUs (cucascade's thread_options), so created from a thread pinned to one
  // core, every worker would stay on that core.
  auto const pin_this_thread = [&] { tpch_s3::pin_current_thread(mine); };

  auto const authorizer =
    std::make_shared<s3::sigv4_presigned_authorizer>(credentials, o.region, o.endpoint);
  auto const driver_options = [&](std::size_t d) {
    auto const* nic = driver_nic[d];
    drv::rest_options ro;
    ro.authorizer       = authorizer;
    ro.config           = o.rest;
    ro.source_ipv4      = nic->source_ipv4;
    ro.source_ipv6      = nic->source_ipv4.empty() ? nic->source_ipv6 : std::string{};
    ro.thread.name      = "s3driver";
    ro.thread.cpus      = driver_cpus[d];
    ro.thread.iowq_cpus = driver_cpus[d];
    return ro;
  };
  std::cout << o.drivers << " driver(s) on each of " << chosen.size() << " NIC(s), "
            << o.connections << " connections each; this thread on " << cmem::format_cpu_list(mine)
            << "\n";
  for (std::size_t d = 0; d < n_drivers; ++d) {
    auto const* nic = driver_nic[d];
    std::cout << "  driver " << d << " on " << nic->topology.interface << " (NUMA "
              << rt.driver_numa[d] << ", "
              << (nic->source_ipv4.empty() ? nic->source_ipv6 : nic->source_ipv4) << "), CPUs "
              << cmem::format_cpu_list(driver_cpus[d]) << "\n";
  }

  if (o.mode == "io") {
    for (std::size_t d = 0; d < n_drivers; ++d) {
      rt.readers.push_back(std::make_unique<drv::rest_reader>(driver_options(d)));
    }
    pin_this_thread();
    return rt;
  }
  if (rt.numa != gpu_numa) {
    std::cout << "warning: the NIC is on NUMA " << rt.numa << ", GPU " << o.gpu << " on NUMA "
              << gpu_numa << "\n";
  }
  std::ignore = cudaSetDevice(o.gpu);
  // The staging arena's blocks: one fixed-size resource of --staging, allocated whole now.
  constexpr std::size_t pool_blocks = 256;
  auto const pool_bytes             = pool_blocks * o.staging_block;
  auto const pools                  = (o.staging + pool_bytes - 1) / pool_bytes;
  rt.pinned  = std::make_unique<cmem::numa_region_pinned_host_memory_resource>(rt.numa);
  rt.staging = std::make_unique<cmem::fixed_size_host_memory_resource>(rt.numa,
                                                                       *rt.pinned,
                                                                       pools * pool_bytes,
                                                                       pools * pool_bytes,
                                                                       o.staging_block,
                                                                       pool_blocks,
                                                                       pools);
  // Device memory of the tasks and of cuDF's decode: a stream-ordered pool.
  rt.device   = std::make_unique<rmm::mr::cuda_async_memory_resource>();
  std::ignore = rmm::mr::set_per_device_resource(
    rmm::cuda_device_id{o.gpu},
    ::cuda::mr::any_resource<::cuda::mr::device_accessible>{
      tpch_s3::space_resource{rmm::device_async_resource_ref{*rt.device}}});

  drv::rest_planner_options po;
  po.device              = o.gpu;
  po.staging.slots       = o.staging_slots;
  po.staging.floor_bytes = o.staging_block;
  po.staging.soft_bytes  = o.h2d_chunk;
  po.staging.max_bytes   = o.h2d_chunk;
  for (std::size_t d = 0; d < n_drivers; ++d) {  // one staging arena, shared
    rt.planners.push_back(std::make_unique<planner_type>(*rt.staging, po, driver_options(d)));
  }
  std::cout << "staging: " << format_bytes(pools * pool_bytes) << " pinned on NUMA " << rt.numa
            << " in " << format_bytes(o.staging_block) << " blocks, chunks of "
            << format_bytes(o.h2d_chunk) << "; GPU " << o.gpu << "\n";
  pin_this_thread();
  return rt;
}

//===----------------------------------------------------------------------===//
// One run: --inflight tasks at once, from one thread.
//===----------------------------------------------------------------------===//

/// Host memory of a slot (io): anonymous pages, optionally transparent huge pages.
class host_buffer {
 public:
  host_buffer()                              = default;
  host_buffer(host_buffer const&)            = delete;
  host_buffer& operator=(host_buffer const&) = delete;
  host_buffer(host_buffer&& other) noexcept
    : _data{std::exchange(other._data, nullptr)}, _size{std::exchange(other._size, 0)}
  {
  }
  host_buffer& operator=(host_buffer&&) = delete;
  ~host_buffer()
  {
    if (_data != nullptr) { ::munmap(_data, _size); }
  }
  /// Map @p bytes (2 MiB aligned with @p huge) and touch them from the calling thread.
  void allocate(std::size_t bytes, bool huge)
  {
    constexpr std::size_t huge_page = std::size_t{2} << 20;
    auto const size                 = (bytes + huge_page - 1) / huge_page * huge_page;
    auto const span                 = size + (huge ? huge_page : 0);
    void* const at =
      ::mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (at == MAP_FAILED) { throw std::bad_alloc(); }
    auto* base = static_cast<std::byte*>(at);
    if (huge) {  // trim to a 2 MiB-aligned run
      auto const addr = reinterpret_cast<std::uintptr_t>(base);
      auto const head = (huge_page - addr % huge_page) % huge_page;
      if (head != 0) { ::munmap(base, head); }
      ::munmap(base + head + size, span - head - size);
      base += head;
      std::ignore = ::madvise(base, size, MADV_HUGEPAGE);
    }
    std::memset(base, 0, size);
    _data = base;
    _size = size;
  }
  [[nodiscard]] std::byte* data() const noexcept { return _data; }
  [[nodiscard]] std::size_t size() const noexcept { return _size; }

 private:
  std::byte* _data{nullptr};
  std::size_t _size{0};
};

/// A task in flight, and what it reads into: kept from task to task.
struct slot {
  task const* t{nullptr};
  std::size_t driver{0};  ///< the driver its reads go through, on whose node its buffer is
  IO_STAT(clock_type::time_point issued;)
  host_buffer host;                          ///< io
  std::byte* shared{nullptr};                ///< io, --shared_buffer: the NIC's, in its place
  std::unique_ptr<rmm::cuda_stream> stream;  ///< dio, decode
  std::optional<rmm::device_buffer> device;  ///< dio, decode
  std::vector<cudf::device_span<std::uint8_t const>> spans;
  std::vector<std::vector<drv::segment>> segments;  ///< per file
  std::vector<cucascade::exec::semi_future<std::span<drv::segment>>> host_reads;
  std::vector<cucascade::exec::semi_future<std::size_t>> device_reads;
};

struct run_result {
  int query{0};
  int iteration{0};
  std::size_t tasks{0};
  double wall{0};
  std::uint64_t bytes{0};
  std::uint64_t rows{0};
  double task_p50{0}, task_p99{0}, decode_p50{0};
  double steady_gibps{0};         ///< over the middle 80% of the bytes: no ramp, no tail
  drv::rest_driver_stats driver;  ///< the driver's counters over the run
};

/// Issue the reads of @p t into @p s.
void issue(runtime& rt, options const& o, slot& s, task const& t, std::size_t driver)
{
  s.t = &t;
  s.segments.assign(t.files.size(), {});
  s.spans.clear();
  std::byte* base = nullptr;
  if (o.mode == "io") {
    base = s.shared != nullptr ? s.shared : s.host.data();  // as large as the largest task's
  } else {
    // Stream ordered: the previous task's buffer is free once its stream got here.
    s.device.reset();
    s.device.emplace(std::max<std::size_t>(t.buffer_bytes, 1),
                     ::cuda::stream_ref{cudaStream_t{s.stream->value()}},
                     rmm::device_async_resource_ref{*rt.device});
    base = static_cast<std::byte*>(s.device->data());
  }
  std::size_t at = 0;
  for (std::size_t i = 0; i < t.ranges.size(); ++i) {
    auto const size = static_cast<std::size_t>(t.ranges[i].size());
    s.spans.emplace_back(reinterpret_cast<std::uint8_t const*>(base + at), size);
    if (size != 0) {
      s.segments[t.range_file[i]].push_back(
        {static_cast<std::uint64_t>(t.ranges[i].offset()), size, base + at});
    }
    at += tpch_s3::aligned(size);
  }
  IO_STAT(s.issued = clock_type::now();)
  for (std::size_t f = 0; f < t.files.size(); ++f) {
    auto& list = s.segments[f];
    if (o.mode == "io") {
      // As the planner does: neighbours in the file in order, so that they share GETs.
      std::sort(
        list.begin(), list.end(), [](auto const& a, auto const& b) { return a.offset < b.offset; });
      s.host_reads.push_back(rt.readers[driver]->enqueue({&t.files[f]->object, list}));
    } else {
      s.device_reads.push_back(
        rt.planners[driver]->device_readv_async(t.files[f]->object, list, s.stream->value()));
    }
  }
}

/// Wait for the reads of @p s, decode with --mode=decode.  @return bytes read
std::uint64_t complete(options const& o,
                       slot& s,
                       run_result& r,
                       [[maybe_unused]] std::vector<double>& decode_s)
{
  std::uint64_t bytes = 0;
  for (auto& f : s.host_reads) {
    for (auto const& seg : std::move(f).get()) {
      bytes += seg.size;
    }
  }
  for (auto& f : s.device_reads) {
    bytes += std::move(f).get();
  }
  s.host_reads.clear();
  s.device_reads.clear();
  if (o.mode == "decode") {
    auto const& t = *s.t;
    IO_STAT(auto const from = clock_type::now();)
    ::cuda::stream_ref const sref{cudaStream_t{s.stream->value()}};
    auto const mr = rmm::mr::get_current_device_resource_ref();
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
        std::span<cudf::device_span<std::uint8_t const> const>(s.spans.data(), s.spans.size()),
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
      out =
        reader.materialize_all_columns(cudf::host_span<std::vector<cudf::size_type> const>(
                                         t.row_groups.data(), t.row_groups.size()),
                                       cudf::host_span<cudf::device_span<std::uint8_t const> const>(
                                         s.spans.data(), s.spans.size()),
                                       *t.options,
                                       sref,
                                       resources);
    }
    s.stream->synchronize();
    r.rows += static_cast<std::uint64_t>(out.tbl->num_rows());
    out.tbl.reset();
    IO_STAT(decode_s.push_back(seconds_between(from, clock_type::now()));)
  }
  return bytes;
}

[[nodiscard]] run_result run_query(runtime& rt, query_plan const& plan, options const& o, int i)
{
  // The slots and their memory before the timing.
  std::vector<slot> slots(std::min(o.inflight, plan.tasks.size()));
  std::size_t largest = 0;
  for (auto const& t : plan.tasks) {
    largest = std::max(largest, t.buffer_bytes);
  }
  std::vector<host_buffer> shared(o.shared_buffer ? rt.drivers() / o.drivers : 0);  ///< per NIC
  for (std::size_t n = 0; n < shared.size(); ++n) {
    std::thread([&] {
      tpch_s3::pin_current_thread({rt.driver_cpus0[n * o.drivers]});
      shared[n].allocate(largest, o.hugepages);
    }).join();
  }
  for (std::size_t k = 0; k < slots.size(); ++k) {
    auto& s  = slots[k];
    s.driver = k % rt.drivers();
    if (o.shared_buffer) {
      s.shared = shared[s.driver / o.drivers].data();
    } else if (o.mode == "io") {
      // First touched on the driver's node, where its io-wq writes it.
      std::thread([&] {
        tpch_s3::pin_current_thread({rt.driver_cpus0[s.driver]});
        s.host.allocate(largest, o.hugepages);
      }).join();
    } else {
      s.stream = std::make_unique<rmm::cuda_stream>(rmm::cuda_stream::flags::non_blocking);
    }
  }

  run_result r;
  r.query     = plan.query;
  r.iteration = i;
  r.tasks     = plan.tasks.size();
  std::vector<double> task_s;
  std::vector<double> decode_s;
  IO_STAT(task_s.reserve(plan.tasks.size());)
  // Each issuer refills its own slots (those of its drivers) from the shared task counter.
  std::size_t const n_issuers = rt.issuer_cpus.size();
  std::atomic<std::size_t> next{0};
  struct issuer_out {
    run_result part;
    std::vector<double> task_s, decode_s;
    std::vector<std::pair<double, std::uint64_t>> landed;  ///< seconds, the task's bytes
    std::uint64_t bytes{0};
  };
  std::vector<issuer_out> outs(n_issuers);
  IO_STAT(auto const before = rt.stats();)
  auto const t0   = clock_type::now();
  auto const loop = [&](std::size_t g) {
    auto& out = outs[g];
    std::deque<slot*> order;  ///< in flight, oldest first
    for (auto& s : slots) {
      if (rt.driver_issuer[s.driver] != g) { continue; }
      auto const k = next.fetch_add(1);
      if (k >= plan.tasks.size()) { break; }
      issue(rt, o, s, plan.tasks[k], s.driver);
      order.push_back(&s);
    }
    // A slot is refilled as soon as all its reads are in, oldest first among those: waiting on
    // the oldest alone would idle the connections behind one slow GET.
    auto const landed = [](slot const* s) {
      return std::all_of(s->host_reads.begin(),
                         s->host_reads.end(),
                         [](auto const& f) { return f.is_ready(); }) &&
             std::all_of(s->device_reads.begin(), s->device_reads.end(), [](auto const& f) {
               return f.is_ready();
             });
    };
    while (!order.empty()) {
      auto at = std::find_if(order.begin(), order.end(), landed);
      if (at == order.end()) {
        // None in: block (no spinning) on the oldest's first outstanding read, at most 1 ms.
        auto* const oldest = order.front();
        for (auto& f : oldest->host_reads) {
          if (!f.is_ready()) {
            std::ignore = std::move(f).wait(std::chrono::milliseconds{1});
            break;
          }
        }
        for (auto& f : oldest->device_reads) {
          if (!f.is_ready()) {
            std::ignore = std::move(f).wait(std::chrono::milliseconds{1});
            break;
          }
        }
        continue;
      }
      auto* const s = *at;
      order.erase(at);
      auto const got = complete(o, *s, out.part, out.decode_s);
      out.bytes += got;
      IO_STAT(auto const now = clock_type::now();
              out.task_s.push_back(seconds_between(s->issued, now));
              out.landed.emplace_back(seconds_between(t0, now), got);)
      auto const k = next.fetch_add(1);
      if (k < plan.tasks.size()) {
        issue(rt, o, *s, plan.tasks[k], s->driver);
        order.push_back(s);
      }
    }
  };
  if (n_issuers == 1) {
    loop(0);
  } else {
    std::vector<std::thread> threads;
    for (std::size_t g = 0; g < n_issuers; ++g) {
      threads.emplace_back([&, g] {
        tpch_s3::pin_current_thread(rt.issuer_cpus[g]);
        loop(g);
      });
    }
    for (auto& t : threads) {
      t.join();
    }
  }
  IO_STAT(std::vector<std::pair<double, std::uint64_t>> landed_at;)  ///< seconds, bytes by then
  for (auto& out : outs) {
    r.bytes += out.bytes;
    r.rows += out.part.rows;
    task_s.insert(task_s.end(), out.task_s.begin(), out.task_s.end());
    decode_s.insert(decode_s.end(), out.decode_s.begin(), out.decode_s.end());
    IO_STAT(landed_at.insert(landed_at.end(), out.landed.begin(), out.landed.end());)
  }
  IO_STAT({
    std::sort(landed_at.begin(), landed_at.end());
    std::uint64_t sum = 0;
    for (auto& l : landed_at) {
      sum += l.second;
      l.second = sum;
    }
  })
  r.wall = seconds_between(t0, clock_type::now());
#if TPCH_IO_STATS
  {
    auto const after = rt.stats();
    auto& d          = r.driver;
    d.gets           = after.gets - before.gets;
    d.get_bytes      = after.get_bytes - before.get_bytes;
    d.get_ns         = after.get_ns - before.get_ns;
    d.attempts       = after.attempts - before.attempts;
    d.retries        = after.retries - before.retries;
    d.throttled      = after.throttled - before.throttled;
    d.connects       = after.connects - before.connects;
    d.timeouts       = after.timeouts - before.timeouts;
    d.errors         = after.errors - before.errors;
    d.mss_min        = after.mss_min;
    d.mss_max        = after.mss_max;
    d.mtu_rejects    = after.mtu_rejects - before.mtu_rejects;
    d.mtu_fallbacks  = after.mtu_fallbacks - before.mtu_fallbacks;
    d.ktls_sessions  = after.ktls_sessions - before.ktls_sessions;
  }
  {  // steady state: from the task that took the bytes past 10% to the one past 90%
    auto const first = std::find_if(
      landed_at.begin(), landed_at.end(), [&](auto const& l) { return l.second * 10 >= r.bytes; });
    auto const last = std::find_if(landed_at.begin(), landed_at.end(), [&](auto const& l) {
      return l.second * 10 >= r.bytes * 9;
    });
    if (first != landed_at.end() && last != landed_at.end() && last->first > first->first) {
      r.steady_gibps = to_gib(last->second - first->second) / (last->first - first->first);
    }
  }
#endif
  for (auto& s : slots) {  // the device buffers go back on their streams
    if (s.stream) {
      s.device.reset();
      s.stream->synchronize();
    }
  }
  r.task_p50   = tpch_s3::percentile(task_s, 0.5);
  r.task_p99   = tpch_s3::percentile(task_s, 0.99);
  r.decode_p50 = tpch_s3::percentile(decode_s, 0.5);
  return r;
}

void report(options const& o, run_result const& r)
{
  auto const gibps = r.wall > 0 ? to_gib(r.bytes) / r.wall : 0.0;
  std::cout << std::fixed << std::setprecision(2) << "q" << r.query << " #" << r.iteration << " ["
            << o.mode << "]: " << r.tasks << " tasks, " << format_bytes(r.bytes) << " in " << r.wall
            << " s = " << gibps << " GiB/s (" << gibps * 8.589934592 << " Gbit/s)"
#if TPCH_IO_STATS
            << " | steady " << r.steady_gibps << " GiB/s (" << r.steady_gibps * 8.589934592
            << " Gbit/s) | task p50 " << r.task_p50 << " s, p99 " << r.task_p99 << " s"
#endif
    ;
  if (o.mode == "decode") {
    std::cout << " | " << r.rows << " rows, decode p50 " << r.decode_p50 << " s";
  }
  std::cout << "\n";
#if TPCH_IO_STATS
  auto const& d = r.driver;
  auto const n  = static_cast<double>(std::max<std::uint64_t>(d.gets, 1));
  std::cout << "    driver: " << d.gets << " GETs, mean "
            << format_bytes(d.get_bytes / std::max<std::uint64_t>(d.gets, 1)) << " in "
            << static_cast<double>(d.get_ns) / n / 1e6 << " ms ("
            << (d.get_ns != 0
                  ? to_gib(d.get_bytes) * 8.589934592 / (static_cast<double>(d.get_ns) / 1e9) * 1000
                  : 0.0)
            << " Mbit/s per GET); " << d.attempts << " attempts, " << d.retries << " retries ("
            << d.throttled << " throttled), " << d.connects << " connects, " << d.timeouts
            << " timeouts, " << d.errors << " errors, " << d.mtu_rejects << " MTU rejects, "
            << d.mtu_fallbacks << " kept small, " << d.ktls_sessions << " kTLS sessions; MSS "
            << d.mss_min << "-" << d.mss_max << "\n"
            << "    active GETs: " << static_cast<double>(d.get_ns) / 1e9 / r.wall
            << " on average (GET time / wall)\n";
#endif
  if (o.json.empty()) { return; }
  std::ofstream out(o.json, std::ios::app);
  out << "{\"options\":{";
  for (std::size_t k = 0; k < o.given.size(); ++k) {
    out << (k != 0 ? "," : "") << "\"" << tpch_s3::json_escape(o.given[k].first) << "\":\""
        << tpch_s3::json_escape(o.given[k].second) << "\"";
  }
  out << "},\"query\":" << r.query << ",\"iteration\":" << r.iteration << ",\"tasks\":" << r.tasks
      << ",\"wall_s\":" << r.wall << ",\"bytes\":" << r.bytes << ",\"gib_per_s\":" << gibps
      << ",\"rows\":" << r.rows << ",\"task_p50_s\":" << r.task_p50
      << ",\"task_p99_s\":" << r.task_p99 << ",\"decode_p50_s\":" << r.decode_p50
      << ",\"gets\":" << r.driver.gets << ",\"get_ms\":"
      << static_cast<double>(r.driver.get_ns) /
           static_cast<double>(std::max<std::uint64_t>(r.driver.gets, 1)) / 1e6
      << ",\"retries\":" << r.driver.retries << ",\"throttled\":" << r.driver.throttled
      << ",\"connects\":" << r.driver.connects << ",\"timeouts\":" << r.driver.timeouts
      << ",\"errors\":" << r.driver.errors << ",\"steady_gib_per_s\":" << r.steady_gibps
      << ",\"active_gets\":" << static_cast<double>(r.driver.get_ns) / 1e9 / std::max(r.wall, 1e-9)
      << "}\n";
}

int run(int argc, char** argv)
{
  auto const o = parse_options(argc, argv);
  tpch_s3::apply_log_level(o.log_level);
  {
    rmm::cuda_set_device_raii const on{rmm::cuda_device_id{o.gpu}};
    std::ignore = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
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

  auto rt           = build_runtime(o, tpch_s3::load_credentials());
  std::ignore       = cudaSetDevice(o.gpu);  // the footers' parse, the decode
  auto const t_meta = clock_type::now();
  auto const files  = discover_files(rt.rest(), o, tables);
  std::vector<query_plan> plans;
  for (auto const q : queries) {
    plans.push_back(o.raw_chunk != 0 ? plan_raw(q, profile.at(q), files, o)
                                     : plan_query(q, profile.at(q), files, o));
    auto const& p = plans.back();
    std::cout << "q" << q << ": " << p.tasks.size() << " tasks, " << format_bytes(p.compressed)
              << " to read (" << format_bytes(p.uncompressed) << " uncompressed)\n";
  }
  std::cout << "files and plans in " << std::setprecision(2) << std::fixed
            << seconds_between(t_meta, clock_type::now()) << " s\n";

  if (o.start_at > 0) {
    auto const now =
      std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    if (now > o.start_at) {
      std::cout << "start_at missed by " << now - o.start_at << " s\n";
    } else {
      std::this_thread::sleep_for(std::chrono::duration<double>(o.start_at - now));
    }
  }

  std::uint64_t bytes = 0;
  double wall         = 0;
  for (auto const& plan : plans) {
    for (int i = 0; i < o.iterations; ++i) {
      auto const r = run_query(rt, plan, o, i);
      report(o, r);
      bytes += r.bytes;
      wall += r.wall;
    }
  }
  std::cout << std::fixed << std::setprecision(2) << "TOTAL: " << format_bytes(bytes) << " in "
            << wall << " s = " << (wall > 0 ? to_gib(bytes) / wall : 0.0) << " GiB/s\n";
  rt.planners.clear();  // before the staging they hold
  rt.readers.clear();
  return 0;
}

}  // namespace
}  // namespace tpch_single_io

int main(int argc, char** argv)
{
  try {
    return tpch_single_io::run(argc, argv);
  } catch (std::exception const& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
