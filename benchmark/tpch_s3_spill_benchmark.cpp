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

// Spills of GPU tables to S3: how fast the REST writers put host tables into a bucket.
//
//   fill     decode TPC-H tables from S3 (the scan benchmark's tasks) until each GPU space holds
//            --fill_fraction of its capacity; the tables stay on the GPU
//   convert  each table to a host table with cuCascade's GPU -> HOST converter: uncompressed
//            column buffers in the HOST space's pinned 1 MiB blocks
//   write    for each --writer_threads x --put_sizes pair: per GPU, that many threads, each with
//            a rest_writer of --write_connections connections, put the GPU's host tables as
//            objects of the PUT size (one PUT each; the body is the host blocks, not copied),
//            keeping --put_window PUTs queued; over plain HTTP by default (no TLS)
//   cleanup  delete every object written
//
// Each write run reports the bytes put over the wall time, the NIC's transmit rate (whole run,
// steady 10-90 %, best second), the rate of each thread (its bytes over its own time), PUT
// latency, retries and throttling, CPU use and TCP retransmissions.  See --help.

#include "tpch_s3_common.hpp"

#include <cucascade/cudf/builtin_converters.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/cudf/host_table.hpp>
#include <cucascade/data/representation_converter.hpp>

#include <cudf/table/table.hpp>

#include <cuda_runtime_api.h>

#include <openssl/evp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace tpch_s3;

/// The tables of one GPU: decoded on it, then moved to the host.
struct gpu_tables {
  std::mutex lock;
  std::vector<std::unique_ptr<cudf::table>> device;
  std::uint64_t device_bytes{0};
  std::atomic<std::uint64_t> reserved{0};  ///< bytes the fill has committed to, estimated
  std::vector<std::unique_ptr<cucascade::host_data_representation>> host;
  std::uint64_t host_bytes{0};
};

/// One PUT: an object of the spill and the host blocks its bytes are in.
struct put_job {
  drv::rest_object object;
  std::vector<drv::segment> segments;
  std::uint64_t bytes{0};
};

/// Tcp and TcpExt counters of /proc/net/snmp and /proc/net/netstat.
[[nodiscard]] std::map<std::string, std::uint64_t> tcp_counters()
{
  std::map<std::string, std::uint64_t> out;
  for (auto const* path : {"/proc/net/snmp", "/proc/net/netstat"}) {
    std::ifstream in(path);
    std::string names;
    std::string values;
    while (std::getline(in, names) && std::getline(in, values)) {
      std::istringstream n(names);
      std::istringstream v(values);
      std::string prefix;
      std::string ignored;
      n >> prefix;
      v >> ignored;
      if (prefix != "Tcp:" && prefix != "TcpExt:") { continue; }
      std::string name;
      std::uint64_t value = 0;
      while (n >> name && v >> value) {
        out[name] = value;
      }
    }
  }
  return out;
}

/// The object of the bytes at @p offset of table @p table of GPU @p gpu: a hashed part first,
/// so that the keys spread over the bucket's partitions.
[[nodiscard]] std::string key_of(std::string const& prefix,
                                 std::size_t gpu,
                                 std::size_t table,
                                 std::uint64_t offset)
{
  std::uint64_t h = 1469598103934665603ULL;
  for (auto const v :
       {static_cast<std::uint64_t>(gpu), static_cast<std::uint64_t>(table), offset}) {
    h = (h ^ v) * 1099511628211ULL;
    h ^= h >> 29;
  }
  char hashed[8];
  std::snprintf(hashed, sizeof(hashed), "%04x", static_cast<unsigned>(h & 0xffffU));
  return prefix + "/" + hashed + "/g" + std::to_string(gpu) + "-t" + std::to_string(table) + "-o" +
         std::to_string(offset >> 20);
}

/// Decode tables on every GPU until its space holds its share.
void fill(runtime& rt,
          options const& o,
          std::vector<query_plan> const& plans,
          std::vector<std::unique_ptr<gpu_tables>>& gpus)
{
  std::vector<scan_task const*> tasks;
  for (auto const& p : plans) {
    for (auto const& t : p.tasks) {
      tasks.push_back(&t);
    }
  }
  if (tasks.empty()) { throw std::runtime_error("no tasks to fill the GPUs with"); }
  std::vector<std::uint64_t> target(gpus.size());
  for (std::size_t g = 0; g < gpus.size(); ++g) {
    auto const* space = rt.memory->get_memory_space(cmem::Tier::GPU, static_cast<int>(g));
    target[g] =
      static_cast<std::uint64_t>(o.fill_fraction * static_cast<double>(space->get_max_memory()));
  }
  std::atomic<std::size_t> next{0};
  std::atomic<std::size_t> failures{0};
  std::string first_error;
  std::mutex error_lock;
  auto const origin = clock_type::now();
  std::vector<std::thread> threads;
  for (auto& w : rt.workers) {
    threads.emplace_back([&, slot = &w] {
      pin_current_thread(slot->cpus);
      std::ignore = cudaSetDevice(slot->device);
      auto& mine  = *gpus[slot->gpu];
      for (;;) {
        auto const& t      = *tasks[next.fetch_add(1) % tasks.size()];
        auto const planned = mine.reserved.fetch_add(t.table_bytes);
        if (planned + t.table_bytes > target[slot->gpu]) {
          mine.reserved.fetch_sub(t.table_bytes);
          return;
        }
        std::unique_ptr<cudf::table> table;
        task_record rec;
        try {
          run_task(*slot, t, true, origin, rec, &table);
        } catch (std::exception const& e) {
          mine.reserved.fetch_sub(t.table_bytes);
          std::lock_guard guard(error_lock);
          if (failures.fetch_add(1) == 0) { first_error = e.what(); }
          if (failures.load() > 16) { return; }
          continue;
        }
        if (!table) { continue; }
        std::lock_guard guard(mine.lock);
        mine.device_bytes += static_cast<std::uint64_t>(table->alloc_size());
        mine.device.push_back(std::move(table));
      }
    });
  }
  for (auto& t : threads) {
    t.join();
  }
  if (failures.load() > 16) { throw std::runtime_error("the fill failed: " + first_error); }
  std::uint64_t total = 0;
  for (std::size_t g = 0; g < gpus.size(); ++g) {
    total += gpus[g]->device_bytes;
    std::cout << "fill: GPU " << g << " holds " << gpus[g]->device.size() << " tables, "
              << format_bytes(gpus[g]->device_bytes) << " (target " << format_bytes(target[g])
              << ")\n";
  }
  auto const s = seconds_between(origin, clock_type::now());
  std::cout << std::fixed << std::setprecision(2) << "fill: " << format_bytes(total)
            << " decoded in " << s << " s" << (failures.load() != 0 ? " (some tasks failed: " : "")
            << (failures.load() != 0 ? first_error + ")" : std::string{}) << "\n";
}

/// Move every GPU's tables to the host, on that GPU's threads.
double convert_all(runtime& rt, std::vector<std::unique_ptr<gpu_tables>>& gpus)
{
  cucascade::representation_converter_registry registry;
  cucascade::register_builtin_converters(registry);
  auto hosts             = rt.memory->get_memory_spaces_for_tier(cmem::Tier::HOST);
  auto const* host_space = hosts.front();
  std::vector<std::atomic<std::size_t>> next(gpus.size());
  std::atomic<std::size_t> failures{0};
  std::string first_error;
  std::mutex error_lock;
  auto const origin = clock_type::now();
  std::vector<std::thread> threads;
  for (auto& w : rt.workers) {
    threads.emplace_back([&, slot = &w] {
      pin_current_thread(slot->cpus);
      std::ignore       = cudaSetDevice(slot->device);
      auto& mine        = *gpus[slot->gpu];
      auto const stream = ::cuda::stream_ref{cudaStream_t{slot->stream->value()}};
      for (;;) {
        auto const i = next[slot->gpu].fetch_add(1);
        if (i >= mine.device.size()) { return; }
        try {
          auto table = std::move(mine.device[i]);
          std::unique_ptr<cucascade::host_data_representation> host;
          {
            cucascade::gpu_table_representation on_gpu(std::move(table), *slot->space, stream);
            host =
              registry.convert<cucascade::host_data_representation>(on_gpu, host_space, stream);
          }  // the GPU copy goes here
          auto const bytes = host->get_host_table()->data_size;
          std::lock_guard guard(mine.lock);
          mine.host_bytes += bytes;
          mine.host.push_back(std::move(host));
        } catch (std::exception const& e) {
          std::lock_guard guard(error_lock);
          if (failures.fetch_add(1) == 0) { first_error = e.what(); }
        }
      }
    });
  }
  for (auto& t : threads) {
    t.join();
  }
  if (failures.load() != 0) { throw std::runtime_error("conversion failed: " + first_error); }
  auto const s        = seconds_between(origin, clock_type::now());
  std::uint64_t total = 0;
  for (auto& g : gpus) {
    g->device.clear();
    total += g->host_bytes;
  }
  std::cout << std::fixed << std::setprecision(2) << "convert: " << format_bytes(total)
            << " to host tables in " << s << " s = " << to_gib(total) / s << " GiB/s\n";
  return s;
}

/// The PUTs of every GPU's host tables, @p put_bytes each.
[[nodiscard]] std::vector<std::vector<put_job>> plan_puts(
  std::vector<std::unique_ptr<gpu_tables>> const& gpus,
  std::string const& bucket,
  std::string const& prefix,
  std::uint64_t put_bytes)
{
  std::vector<std::vector<put_job>> jobs(gpus.size());
  for (std::size_t g = 0; g < gpus.size(); ++g) {
    for (std::size_t k = 0; k < gpus[g]->host.size(); ++k) {
      auto const& table = *gpus[g]->host[k]->get_host_table();
      auto const blocks = table.allocation->get_blocks();
      auto const block  = static_cast<std::uint64_t>(table.allocation->block_size());
      auto const data   = static_cast<std::uint64_t>(table.data_size);
      for (std::uint64_t at = 0; at < data; at += put_bytes) {
        put_job job;
        job.bytes         = std::min(put_bytes, data - at);
        job.object.bucket = bucket;
        job.object.key    = key_of(prefix, g, k, at);
        for (std::uint64_t b = at; b < at + job.bytes; b += block) {
          job.segments.push_back({b - at,
                                  static_cast<std::size_t>(std::min(block, at + job.bytes - b)),
                                  blocks[static_cast<std::size_t>(b / block)]});
        }
        jobs[g].push_back(std::move(job));
      }
    }
  }
  return jobs;
}

struct thread_result {
  std::size_t gpu{0};
  std::uint64_t bytes{0};
  std::uint64_t puts{0};
  double seconds{0};  ///< from its first PUT to its last answer
};

struct write_result {
  int threads{0};
  std::uint64_t put_bytes{0};
  int round{0};
  double wall{0};
  std::uint64_t bytes{0};
  std::uint64_t puts{0};
  std::size_t errors{0};
  std::string first_error;
  std::uint64_t nic_bytes{0};
  double steady_gib_s{0};
  double peak_gib_s{0};
  drv::rest_driver_stats drivers;
  std::vector<thread_result> per_thread;
  cpu_usage cpu_irq, cpu_other;
  std::map<std::string, std::uint64_t> tcp;  ///< growth over the run
  std::map<std::string, std::uint64_t> ena;
};

[[nodiscard]] rest::config write_config_of(options const& o)
{
  rest::config c;
  c.max_connections         = o.write_connections;
  c.queue_depth             = std::max<std::size_t>(1024, 2 * o.write_connections + 64);
  c.write_split_bytes       = 64UL << 20;  // every object of this benchmark is one PUT
  c.min_mtu                 = o.min_mtu;
  c.so_sndbuf               = static_cast<int>(o.so_sndbuf);
  c.dns_max_addresses       = o.dns_max_addresses;
  c.dns_accumulate          = o.dns_accumulate;
  c.conn_max_age            = std::chrono::seconds{o.conn_max_age_s};
  c.expect_continue         = o.expect_continue;
  c.send_zerocopy           = o.send_zerocopy;
  c.send_zerocopy_min_bytes = o.zerocopy_min_bytes;
  c.max_send_iovecs         = o.max_send_iovecs;
  c.notsent_lowat           = static_cast<int>(o.notsent_lowat);
  c.validate();
  return c;
}

[[nodiscard]] write_result write_run(runtime& rt,
                                     options const& o,
                                     std::shared_ptr<rest::request_authorizer> const& authorizer,
                                     std::vector<std::vector<put_job>>& jobs,
                                     std::string const& bucket,
                                     int threads_per_gpu,
                                     std::uint64_t put_bytes,
                                     int round)
{
  write_result res;
  res.threads       = threads_per_gpu;
  res.put_bytes     = put_bytes;
  res.round         = round;
  auto const gpus   = jobs.size();
  auto const config = write_config_of(o);
  auto const window = o.put_window != 0 ? o.put_window : 2 * o.write_connections;

  std::vector<std::unique_ptr<drv::rest_writer>> writers;
  for (std::size_t g = 0; g < gpus; ++g) {
    for (int t = 0; t < threads_per_gpu; ++t) {
      drv::rest_options wo;
      wo.authorizer  = authorizer;
      wo.config      = config;
      wo.thread.name = "w" + std::to_string(g) + "." + std::to_string(t);
      if (o.driver_cpus != "none" && o.driver_cpus != "core") {
        wo.thread.cpus = cpu_set_of(o.driver_cpus, rt.cpus);
      }
      writers.push_back(std::make_unique<drv::rest_writer>(std::move(wo)));
    }
  }
  if (o.warm_ms > 0) {
    for (auto& w : writers) {
      w->warm(bucket);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{o.warm_ms});
  }
  for (auto& list : jobs) {
    for (auto& job : list) {
      job.object.size = 0;
      job.object.etag.clear();
    }
  }

  auto const thread_set = cpu_set_of(o.thread_cpus, rt.cpus);
  std::vector<std::atomic<std::size_t>> cursor(gpus);
  res.per_thread.resize(writers.size());
  std::mutex error_lock;
  std::atomic<std::size_t> errors{0};

  sampler monitor(rt.cpus.interface, nullptr, {}, "tx_bytes");
  auto const cpu_before = read_cpu_times();
  auto const tcp_before = tcp_counters();
  auto const ena_before = ethtool_stats(rt.cpus.interface);
  auto const origin     = clock_type::now();
  monitor.start(origin);

  std::vector<std::thread> threads;
  for (std::size_t g = 0; g < gpus; ++g) {
    for (int t = 0; t < threads_per_gpu; ++t) {
      auto const index =
        g * static_cast<std::size_t>(threads_per_gpu) + static_cast<std::size_t>(t);
      threads.emplace_back([&, g, index] {
        if (!thread_set.empty()) {
          if (o.thread_pin == "core") {
            pin_current_thread({thread_set[index % thread_set.size()]});
          } else {
            pin_current_thread(thread_set);
          }
        }
        auto& writer = *writers[index];
        auto& mine   = res.per_thread[index];
        mine.gpu     = g;
        std::deque<std::pair<cucascade::exec::semi_future<std::span<drv::segment>>, put_job*>>
          queued;
        auto settle = [&] {
          auto [future, job] = std::move(queued.front());
          queued.pop_front();
          try {
            std::ignore = std::move(future).get();
            mine.bytes += job->bytes;
            ++mine.puts;
          } catch (std::exception const& e) {
            std::lock_guard guard(error_lock);
            if (errors.fetch_add(1) == 0) { res.first_error = e.what(); }
          }
        };
        auto const start = clock_type::now();
        for (;;) {
          auto const i = cursor[g].fetch_add(1);
          if (i >= jobs[g].size()) { break; }
          auto& job = jobs[g][i];
          queued.emplace_back(
            writer.enqueue({&job.object, std::span<drv::segment>(job.segments), false}), &job);
          if (queued.size() >= window) { settle(); }
        }
        while (!queued.empty()) {
          settle();
        }
        mine.seconds = seconds_between(start, clock_type::now());
      });
    }
  }
  for (auto& t : threads) {
    t.join();
  }
  auto const done      = clock_type::now();
  auto samples         = monitor.stop();
  auto const cpu_after = read_cpu_times();
  auto const tcp_after = tcp_counters();
  auto const ena_after = ethtool_stats(rt.cpus.interface);
  std::this_thread::sleep_for(std::chrono::milliseconds{20});  // the writers publish as they idle

  res.wall   = seconds_between(origin, done);
  res.errors = errors.load();
  for (auto const& t : res.per_thread) {
    res.bytes += t.bytes;
    res.puts += t.puts;
  }
  for (auto const& w : writers) {
    auto const s = w->stats();
    res.drivers.puts += s.puts;
    res.drivers.put_bytes += s.put_bytes;
    res.drivers.put_ns += s.put_ns;
    res.drivers.attempts += s.attempts;
    res.drivers.retries += s.retries;
    res.drivers.throttled += s.throttled;
    res.drivers.connects += s.connects;
    res.drivers.mtu_rejects += s.mtu_rejects;
    res.drivers.timeouts += s.timeouts;
    res.drivers.errors += s.errors;
    res.drivers.zerocopy_sends += s.zerocopy_sends;
    res.drivers.zerocopy_copied += s.zerocopy_copied;
  }
  if (!samples.empty()) {
    auto const tx0   = samples.front().rx;
    res.nic_bytes    = samples.back().rx - tx0;
    auto const total = static_cast<double>(res.nic_bytes);
    double t10       = -1;
    double t90       = -1;
    for (auto const& s : samples) {
      auto const got = static_cast<double>(s.rx - tx0);
      if (t10 < 0 && got >= 0.1 * total) { t10 = s.t; }
      if (t90 < 0 && got >= 0.9 * total) { t90 = s.t; }
    }
    if (t90 > t10 && t10 >= 0) { res.steady_gib_s = to_gib(0.8 * total) / (t90 - t10); }
    std::size_t j = 0;
    for (std::size_t i = 0; i < samples.size(); ++i) {
      while (j < samples.size() && samples[j].t < samples[i].t + 1.0) {
        ++j;
      }
      if (j >= samples.size()) { break; }
      res.peak_gib_s = std::max(
        res.peak_gib_s,
        to_gib(static_cast<double>(samples[j].rx - samples[i].rx)) / (samples[j].t - samples[i].t));
    }
  }
  res.cpu_irq   = usage_of(cpu_before, cpu_after, rt.cpus.irq_core);
  res.cpu_other = usage_of(cpu_before, cpu_after, rt.cpus.nonirq);
  for (auto const* name : {"OutSegs",
                           "RetransSegs",
                           "TCPLossProbes",
                           "TCPSackRecovery",
                           "TCPMemoryPressures",
                           "TCPTimeouts",
                           "TCPSpuriousRTOs"}) {
    auto const a = tcp_before.find(name);
    auto const b = tcp_after.find(name);
    if (a != tcp_before.end() && b != tcp_after.end()) { res.tcp[name] = b->second - a->second; }
  }
  for (auto const& [name, after] : ena_after) {
    if (name.find("allowance_exceeded") == std::string::npos) { continue; }
    auto const it     = ena_before.find(name);
    auto const before = it == ena_before.end() ? 0 : it->second;
    if (after > before) { res.ena[name] = after - before; }
  }
  writers.clear();
  return res;
}

/// Objects whose ETag is not the MD5 of their bytes in host memory, on a few threads.
[[nodiscard]] std::size_t verify_etags(std::vector<std::vector<put_job>> const& jobs)
{
  std::vector<put_job const*> all;
  for (auto const& list : jobs) {
    for (auto const& job : list) {
      all.push_back(&job);
    }
  }
  std::atomic<std::size_t> next{0};
  std::atomic<std::size_t> bad{0};
  std::vector<std::thread> pool;
  for (std::size_t t = 0; t < 32; ++t) {
    pool.emplace_back([&] {
      auto* ctx = EVP_MD_CTX_new();
      for (;;) {
        auto const i = next.fetch_add(1);
        if (i >= all.size()) { break; }
        auto const& job = *all[i];
        unsigned char digest[EVP_MAX_MD_SIZE];
        unsigned length = 0;
        EVP_DigestInit_ex(ctx, EVP_md5(), nullptr);
        for (auto const& seg : job.segments) {
          EVP_DigestUpdate(ctx, seg.buffer, seg.size);
        }
        EVP_DigestFinal_ex(ctx, digest, &length);
        std::string hex = "\"";
        for (unsigned k = 0; k < length; ++k) {
          char byte[3];
          std::snprintf(byte, sizeof(byte), "%02x", static_cast<unsigned>(digest[k]));
          hex += byte;
        }
        hex += "\"";
        if (hex != job.object.etag) { bad.fetch_add(1); }
      }
      EVP_MD_CTX_free(ctx);
    });
  }
  for (auto& t : pool) {
    t.join();
  }
  return bad.load();
}

void print_write(write_result const& r)
{
  std::vector<double> rates;
  for (auto const& t : r.per_thread) {
    if (t.seconds > 0) { rates.push_back(to_gib(t.bytes) / t.seconds); }
  }
  std::sort(rates.begin(), rates.end());
  double mean = 0;
  for (auto const v : rates) {
    mean += v;
  }
  mean             = rates.empty() ? 0 : mean / static_cast<double>(rates.size());
  auto const& d    = r.drivers;
  auto const put_s = static_cast<double>(d.put_ns) * 1e-9;
  std::cout << std::fixed << std::setprecision(2) << "write " << r.threads
            << " threads/GPU, PUTs of " << format_bytes(r.put_bytes) << " #" << r.round << ": "
            << format_bytes(r.bytes) << " in " << r.wall
            << " s = " << (r.wall > 0 ? to_gib(r.bytes) / r.wall : 0) << " GiB/s (nic "
            << (r.wall > 0 ? to_gib(r.nic_bytes) / r.wall : 0) << ", steady " << r.steady_gib_s
            << ", peak1s " << r.peak_gib_s << ")\n"
            << "    per thread GiB/s min/mean/max " << (rates.empty() ? 0 : rates.front()) << "/"
            << mean << "/" << (rates.empty() ? 0 : rates.back()) << "; PUTs " << d.puts << " ("
            << std::setprecision(1) << (d.puts != 0 ? 1e3 * put_s / static_cast<double>(d.puts) : 0)
            << " ms, " << (r.wall > 0 ? put_s / r.wall : 0) << " in flight, "
            << (put_s > 0 ? to_gib(d.put_bytes) / put_s * 1024.0 : 0) << " MiB/s each), retries "
            << d.retries << " (" << d.throttled << " throttled)"
            << (d.zerocopy_sends != 0 ? ", zero-copy sends " + std::to_string(d.zerocopy_sends) +
                                          " (" + std::to_string(d.zerocopy_copied) + " copied)"
                                      : std::string{})
            << "\n"
            << "    cpu: irq " << r.cpu_irq.busy << " (" << r.cpu_irq.softirq << " softirq) of "
            << r.cpu_irq.cpus << ", other " << r.cpu_other.busy << " (" << r.cpu_other.system
            << " sys) of " << r.cpu_other.cpus << "; tcp";
  for (auto const& [k, v] : r.tcp) {
    std::cout << " " << k << "=" << v;
  }
  std::cout << "\n";
  if (!r.ena.empty()) {
    std::cout << "    ENA:";
    for (auto const& [k, v] : r.ena) {
      std::cout << " " << k << "+" << v;
    }
    std::cout << "\n";
  }
  if (r.errors != 0) {
    std::cout << "    " << r.errors << " PUTs failed; first: " << r.first_error << "\n";
  }
  std::cout << std::flush;
}

void write_json(options const& o,
                std::uint64_t spilled,
                double convert_s,
                std::vector<write_result> const& results)
{
  if (o.json.empty()) { return; }
  json_writer w;
  w.begin_object();
  w.field("label", o.label);
  w.field("kind", "spill");
  w.key("args").begin_object();
  for (auto const& [k, v] : o.given) {
    w.field(k, v);
  }
  w.end_object();
  w.field("dataset", o.dataset);
  w.field("spilled_bytes", spilled);
  w.field("convert_s", convert_s);
  w.field("write_connections", o.write_connections);
  w.field("write_endpoint", o.write_endpoint);
  w.field("send_zerocopy", o.send_zerocopy);
  w.field("zerocopy_min_bytes", o.zerocopy_min_bytes);
  w.field("max_send_iovecs", o.max_send_iovecs);
  w.field("notsent_lowat", o.notsent_lowat);
  w.field("so_sndbuf", o.so_sndbuf);
  w.key("runs").begin_array();
  for (auto const& r : results) {
    w.begin_object()
      .field("threads_per_gpu", r.threads)
      .field("put_bytes", r.put_bytes)
      .field("round", r.round)
      .field("wall_s", r.wall)
      .field("bytes", r.bytes)
      .field("puts", r.puts)
      .field("errors", r.errors)
      .field("first_error", r.first_error)
      .field("gib_s", r.wall > 0 ? to_gib(r.bytes) / r.wall : 0.0)
      .field("nic_gib_s", r.wall > 0 ? to_gib(r.nic_bytes) / r.wall : 0.0)
      .field("steady_gib_s", r.steady_gib_s)
      .field("peak_gib_s", r.peak_gib_s)
      .field("put_s", static_cast<double>(r.drivers.put_ns) * 1e-9)
      .field("retries", r.drivers.retries)
      .field("throttled", r.drivers.throttled)
      .field("connects", r.drivers.connects)
      .field("zerocopy_sends", r.drivers.zerocopy_sends)
      .field("zerocopy_copied", r.drivers.zerocopy_copied);
    w.key("thread_gib_s").begin_array();
    for (auto const& t : r.per_thread) {
      w.value(t.seconds > 0 ? to_gib(t.bytes) / t.seconds : 0.0);
    }
    w.end_array();
    write_cpu(w, "cpu_irq", r.cpu_irq);
    write_cpu(w, "cpu_other", r.cpu_other);
    w.key("tcp").begin_object();
    for (auto const& [k, v] : r.tcp) {
      w.field(k, v);
    }
    w.end_object();
    w.key("ena").begin_object();
    for (auto const& [k, v] : r.ena) {
      w.field(k, v);
    }
    w.end_object();
    w.end_object();
  }
  w.end_array();
  w.end_object();
  std::ofstream out(o.json, std::ios::app);
  out << w.str() << "\n";
}

/// Delete the objects of every PUT size written.
void cleanup(options const& o,
             std::shared_ptr<rest::request_authorizer> const& authorizer,
             std::vector<std::unique_ptr<gpu_tables>> const& gpus,
             std::string const& bucket,
             std::string const& prefix)
{
  auto config            = write_config_of(o);
  config.max_connections = 256;
  config.queue_depth     = 1024;
  drv::rest_options wo;
  wo.authorizer = authorizer;
  wo.config     = config;
  drv::rest_writer writer(std::move(wo));
  auto const origin = clock_type::now();
  std::deque<cucascade::exec::semi_future<void>> queued;
  std::size_t removed = 0;
  std::size_t failed  = 0;
  auto settle         = [&] {
    try {
      std::move(queued.front()).get();
      ++removed;
    } catch (...) {
      ++failed;
    }
    queued.pop_front();
  };
  for (std::size_t g = 0; g < gpus.size(); ++g) {
    for (std::size_t k = 0; k < gpus[g]->host.size(); ++k) {
      auto const data = static_cast<std::uint64_t>(gpus[g]->host[k]->get_host_table()->data_size);
      std::set<std::uint64_t> offsets;
      for (auto const mib : o.put_sizes_mib) {
        for (std::uint64_t at = 0; at < data; at += static_cast<std::uint64_t>(mib) << 20) {
          offsets.insert(at);
        }
      }
      for (auto const at : offsets) {
        queued.push_back(writer.remove(bucket, key_of(prefix, g, k, at)));
        if (queued.size() >= 1024) { settle(); }
      }
    }
  }
  while (!queued.empty()) {
    settle();
  }
  std::cout << std::fixed << std::setprecision(1) << "cleanup: " << removed << " objects deleted"
            << (failed != 0 ? ", " + std::to_string(failed) + " failed" : std::string{}) << " in "
            << seconds_between(origin, clock_type::now()) << " s\n";
}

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
  if (o.put_sizes_mib.empty() || o.writer_threads.empty()) {
    throw std::invalid_argument("--put_sizes and --writer_threads need a value each");
  }
  for (auto const p : o.put_sizes_mib) {
    if (p < 1 || p > 64) { throw std::invalid_argument("--put_sizes: 1 to 64 MiB"); }
  }

  runtime rt;
  rt.cpus = discover_cpus(o.interface);
  std::cout << "NIC " << (rt.cpus.interface.empty() ? "?" : rt.cpus.interface) << ": IRQ CPUs "
            << cmem::format_cpu_list(rt.cpus.irq) << ", others "
            << cmem::format_cpu_list(rt.cpus.nonirq) << "\n";
  auto const creds = load_credentials();
  rt.authorizer    = std::make_shared<s3::sigv4_presigned_authorizer>(creds, o.region, o.endpoint);

  auto profile = load_profile(o.profile);
  if (!profile) {
    throw std::runtime_error("no profile " + o.profile +
                             " (build it with cucascade_tpch_s3_scan_benchmark --dataset ...)");
  }
  o.dataset = profile->dataset;
  rt.where  = parse_s3_uri(o.dataset);
  if (o.spill_uri.empty()) { o.spill_uri = "s3://" + rt.where.bucket + "/spill_bench"; }
  if (o.write_endpoint.empty()) { o.write_endpoint = "http://s3." + o.region + ".amazonaws.com"; }
  auto const spill = parse_s3_uri(o.spill_uri);
  auto const write_authorizer =
    std::make_shared<s3::sigv4_presigned_authorizer>(creds, o.region, o.write_endpoint);

  // Metadata and tasks of the fill.
  std::set<std::string> needed;
  for (auto const q : o.queries) {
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
  parse_footers(files);
  std::vector<query_plan> plans;
  for (auto const q : o.queries) {
    plans.push_back(plan_query(q, *profile, o));
  }

  auto const slots   = o.staging_slots == 0 ? o.connections : o.staging_slots;
  auto const drivers = static_cast<std::size_t>(o.n_gpu) * o.readers_per_gpu;
  build_runtime(rt, o, drivers * slots * o.h2d_chunk);
  if (o.warm_ms > 0) {
    for (auto& p : rt.planners) {
      p->reader().warm(rt.where.bucket);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{o.warm_ms});
  }

  std::vector<std::unique_ptr<gpu_tables>> gpus;
  for (int g = 0; g < o.n_gpu; ++g) {
    gpus.push_back(std::make_unique<gpu_tables>());
  }
  fill(rt, o, plans, gpus);
  rt.planners.clear();  // the readers' staging and connections are not needed any more
  auto const convert_s  = convert_all(rt, gpus);
  std::uint64_t spilled = 0;
  for (auto const& g : gpus) {
    spilled += g->host_bytes;
  }
  std::cout << "spill: " << format_bytes(spilled) << " to s3://" << spill.bucket << "/"
            << spill.prefix << " over " << o.write_endpoint << ", " << o.write_connections
            << " connections per writer\n";

  std::vector<write_result> results;
  for (int round = 0; round < o.write_rounds; ++round) {
    for (auto const threads : o.writer_threads) {
      for (auto const mib : o.put_sizes_mib) {
        auto const put_bytes = static_cast<std::uint64_t>(mib) << 20;
        auto jobs            = plan_puts(gpus, spill.bucket, spill.prefix, put_bytes);
        results.push_back(
          write_run(rt, o, write_authorizer, jobs, spill.bucket, threads, put_bytes, round));
        print_write(results.back());
        if (o.verify) {
          auto const bad = verify_etags(jobs);
          std::cout << "    verify: "
                    << (bad == 0 ? "every ETag is the MD5 of its bytes"
                                 : std::to_string(bad) + " ETAGS DIFFER")
                    << "\n";
          if (bad != 0) { results.back().errors += bad; }
        }
      }
    }
  }
  write_json(o, spilled, convert_s, results);
  if (o.cleanup) { cleanup(o, write_authorizer, gpus, spill.bucket, spill.prefix); }
  std::size_t errors = 0;
  for (auto const& r : results) {
    errors += r.errors;
  }
  rt.workers.clear();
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
