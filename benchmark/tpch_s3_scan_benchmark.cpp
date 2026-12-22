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

// TPC-H column scans from S3 into GPU memory: io_uring REST drivers (kTLS) with a device planner
// each (pinned staging, batched host-to-device copies), and cuDF's hybrid scan reader to decode.
//
// Per GPU, `n_threads` task threads (each with its own CUDA stream, pinned to CPUs that do not
// serve the NIC's queue IRQs) share `readers_per_gpu` drivers.  A query's tables are cut into
// tasks of about `batch_size` uncompressed bytes of the columns the query needs (whole row
// groups, across files when one file has too few); all tasks go to one queue.  Each task:
//
//   allocate one device buffer for all its column chunks (stream ordered, no sync)
//   begin timing
//   device_readv_async() per file -> wait for the futures
//   materialize_all_columns() (skipped with --mode=io), stream sync
//   end timing
//   drop the table and the buffer, stream sync, next task
//
// The dataset profile (`--profile`, JSON) caches the file list and, in a sidecar file, the
// parquet footers; it is built from the bucket on first use.  See --help.

#include "tpch_s3_common.hpp"

#include <exception>
#include <iostream>

namespace {

using namespace tpch_s3;

int run(int argc, char** argv)
{
  auto o = parse_options(argc, argv);
  apply_log_level(o.log_level);
  {
    auto const flags = o.cuda_sync == "blocking" ? cudaDeviceScheduleBlockingSync
                       : o.cuda_sync == "spin"   ? cudaDeviceScheduleSpin
                                                 : cudaDeviceScheduleAuto;
    for (int g = 0; g < o.n_gpu; ++g) {
      rmm::cuda_set_device_raii const on{rmm::cuda_device_id{g}};
      if (auto const st = cudaSetDeviceFlags(static_cast<unsigned>(flags)); st != cudaSuccess) {
        throw std::runtime_error(std::string{"cudaSetDeviceFlags: "} + cudaGetErrorString(st));
      }
    }
  }

  runtime rt;
  rt.cpus = discover_cpus(o.interface);
  std::cout << "NIC " << (rt.cpus.interface.empty() ? "?" : rt.cpus.interface) << ": IRQ CPUs "
            << cmem::format_cpu_list(rt.cpus.irq) << " (with siblings "
            << cmem::format_cpu_list(rt.cpus.irq_core) << "), others "
            << cmem::format_cpu_list(rt.cpus.nonirq) << "\n";

  auto const creds = load_credentials();
  rt.authorizer    = std::make_shared<s3::sigv4_presigned_authorizer>(creds, o.region, o.endpoint);

  // The profile: from the file, else from the bucket (listing and footers).
  std::optional<dataset_profile> profile;
  if (!o.rebuild_profile) { profile = load_profile(o.profile); }
  if (profile && !o.dataset.empty() && profile->dataset != o.dataset) {
    throw std::runtime_error("the profile " + o.profile + " is of " + profile->dataset + ", not " +
                             o.dataset + " (use another --profile or --rebuild_profile)");
  }
  if (!profile) {
    if (o.dataset.empty()) {
      throw std::invalid_argument("--dataset is required to build a profile");
    }
    drv::rest_options ro;
    ro.authorizer             = rt.authorizer;
    ro.config                 = rest_config_of(o);
    ro.config.max_connections = 64;
    ro.config.queue_depth     = 1024;
    drv::rest_reader reader(ro);
    profile = build_profile(reader, o.dataset);
    save_profile(*profile, o.profile);
    std::cout << "profile saved to " << o.profile << "\n";
  }
  o.dataset = profile->dataset;
  rt.where  = parse_s3_uri(o.dataset);

  // Metadata of the tables the queries read.
  std::set<std::string> needed;
  for (auto const q : o.queries) {
    if (tpch_queries().count(q) == 0) {
      throw std::invalid_argument("no TPC-H query " + std::to_string(q));
    }
    for (auto const& t : tpch_queries().at(q)) {
      if (o.tables.empty() || o.tables.count(t.table) != 0) { needed.insert(t.table); }
    }
  }
  std::vector<file_entry*> files;
  for (auto& [table, list] : profile->tables) {
    if (needed.count(table) == 0) { continue; }
    for (auto& f : list) {
      f.object.bucket = rt.where.bucket;
      f.object.key    = f.key;
      f.object.size   = f.size;
      f.object.etag   = f.etag;
      files.push_back(&f);
    }
  }
  auto const t_meta = clock_type::now();
  parse_footers(files);
  std::vector<query_plan> plans;
  for (auto const q : o.queries) {
    plans.push_back(plan_query(q, *profile, o));
    auto const& p = plans.back();
    std::cout << "q" << q << ": " << p.tasks.size() << " tasks, " << format_bytes(p.compressed)
              << " to read (" << format_bytes(p.uncompressed) << " uncompressed), table ~"
              << format_bytes(p.table_bytes) << ", " << p.ranges << " column chunks in " << p.runs
              << " runs (mean run " << format_bytes(p.runs != 0 ? p.compressed / p.runs : 0)
              << ")\n";
  }
  std::cout << "metadata and plans in " << std::setprecision(2) << std::fixed
            << seconds_between(t_meta, clock_type::now()) << " s\n";

  // Staging the drivers may hold at most: slots x chunk each.
  auto const slots    = o.staging_slots == 0 ? o.connections : o.staging_slots;
  auto const drivers  = static_cast<std::size_t>(o.n_gpu) * o.readers_per_gpu;
  auto const expected = drivers * slots * o.h2d_chunk;
  auto const t_setup  = clock_type::now();
  build_runtime(rt, o, expected);
  std::cout << (rt.executor ? drivers : rt.planners.size()) << " drivers x " << o.connections
            << " connections, " << rt.workers.size() << " task threads; staging up to "
            << format_bytes(expected) << " (" << slots << " slots x " << format_bytes(o.h2d_chunk)
            << " per driver); setup " << seconds_between(t_setup, clock_type::now()) << " s\n";
  if (o.dns_spread_ms > 0) {
    auto const& any = profile->tables.begin()->second.front();
    std::vector<cucascade::exec::semi_future<drv::rest_object>> heads;
    for (auto& p : rt.planners) {
      heads.push_back(p->reader().stat(rt.where.bucket, any.key));
    }
    for (auto& h : heads) {
      std::ignore = std::move(h).get(std::chrono::seconds{30});
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{o.dns_spread_ms});
  }
  if (o.warm_ms > 0) {
    for (auto& p : rt.planners) {
      p->reader().warm(rt.where.bucket);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{o.warm_ms});
  }

  std::vector<run_result> results;
  for (auto const& plan : plans) {
    for (int i = 0; i < o.warmup + o.iterations; ++i) {
      bool const warm = i < o.warmup;
      results.push_back(run_query(plan, rt, o, warm ? i : i - o.warmup, warm));
      print_result(results.back(), rt.planners.size());
    }
  }

  // Summary of the measured runs: all bytes over all time.
  std::uint64_t bytes = 0;
  std::uint64_t nic   = 0;
  double wall         = 0;
  std::size_t errors  = 0;
  for (auto const& r : results) {
    if (r.warmup) { continue; }
    bytes += r.bytes;
    nic += r.nic_bytes;
    wall += r.wall;
    errors += r.errors;
  }
  std::cout << std::fixed << std::setprecision(2) << "TOTAL: " << format_bytes(bytes) << " in "
            << wall << " s = " << (wall > 0 ? to_gib(bytes) / wall : 0) << " GiB/s (nic "
            << (wall > 0 ? to_gib(nic) / wall : 0) << ")" << (errors != 0 ? ", ERRORS" : "")
            << "\n";
  write_json(o, rt, plans, results);

  rt.workers.clear();
  rt.planners.clear();  // drivers first: their staging goes back to the host space
  rt.executor.reset();
  return errors == 0 ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    return run(argc, argv);
  } catch (std::exception const& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
