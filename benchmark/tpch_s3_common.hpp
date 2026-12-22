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

// What the TPC-H S3 benchmarks share: options, the TPC-H column lists, the dataset profile (files
// and footers), task planning, the CPU layout, system counters, the memory and driver runtime,
// and the read of one task (device_readv_async, materialize_all_columns).  Included by
// tpch_s3_scan_benchmark.cpp and tpch_s3_spill_benchmark.cpp, each a program of its own.

#pragma once

#include "cudf/cudf_compat.hpp"
#include "io/driver/rest_device_planner.hpp"

#include <cucascade/cuda/stream.hpp>
#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/driver/rest_driver.hpp>
#include <cucascade/io/driver/segment.hpp>
#include <cucascade/io/driver/thread_options.hpp>
#include <cucascade/io/file/io_executor.hpp>
#include <cucascade/io/object_identity.hpp>
#include <cucascade/io/rest/config.hpp>
#include <cucascade/io/rest/s3/list_parser.hpp>
#include <cucascade/io/rest/s3/sigv4.hpp>
#include <cucascade/io/rest/s3/sigv4_authorizer.hpp>
#include <cucascade/io/rest/s3/static_credentials.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/net_topology.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>
#include <cucascade/memory/topology_discovery.hpp>

#include <cudf/io/experimental/hybrid_scan.hpp>
#include <cudf/io/experimental/hybrid_scan_multifile.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime_api.h>

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace tpch_s3 {

namespace drv   = cucascade::io::driver;
namespace cfile = cucascade::io::file;
namespace rest  = cucascade::io::rest;
namespace s3    = cucascade::io::rest::s3;
namespace cmem  = cucascade::memory;
namespace pq    = cudf::io::parquet;
namespace hs    = cudf::io::parquet::experimental;

using clock_type   = std::chrono::steady_clock;
using planner_type = drv::rest_device_planner<drv::rest_reader>;

constexpr std::size_t KiB = std::size_t{1} << 10;
constexpr std::size_t MiB = std::size_t{1} << 20;
constexpr std::size_t GiB = std::size_t{1} << 30;

[[nodiscard]] double seconds_between(clock_type::time_point a, clock_type::time_point b)
{
  return std::chrono::duration<double>(b - a).count();
}

[[nodiscard]] double to_gib(double bytes) { return bytes / static_cast<double>(GiB); }
[[nodiscard]] double to_gib(std::uint64_t bytes) { return to_gib(static_cast<double>(bytes)); }

[[nodiscard]] std::string lower(std::string s)
{
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

/// "16MiB", "2GB", "512k", "4096": binary units whatever the spelling.
[[nodiscard]] std::size_t parse_bytes(std::string const& text)
{
  std::size_t pos   = 0;
  double const base = std::stod(text, &pos);
  auto unit         = lower(text.substr(pos));
  unit.erase(std::remove_if(unit.begin(), unit.end(), [](unsigned char c) { return c == ' '; }),
             unit.end());
  double scale = 1.0;
  if (unit.empty() || unit == "b") {
    scale = 1.0;
  } else if (unit == "k" || unit == "kb" || unit == "kib") {
    scale = static_cast<double>(KiB);
  } else if (unit == "m" || unit == "mb" || unit == "mib") {
    scale = static_cast<double>(MiB);
  } else if (unit == "g" || unit == "gb" || unit == "gib") {
    scale = static_cast<double>(GiB);
  } else if (unit == "t" || unit == "tb" || unit == "tib") {
    scale = static_cast<double>(GiB) * 1024.0;
  } else {
    throw std::invalid_argument("not a size: " + text);
  }
  return static_cast<std::size_t>(std::llround(base * scale));
}

/// "1,5,6", "1-22", "8-23,32-47".
[[nodiscard]] std::vector<int> parse_int_list(std::string const& text)
{
  std::vector<int> out;
  std::stringstream in(text);
  std::string item;
  while (std::getline(in, item, ',')) {
    if (item.empty()) { continue; }
    auto const dash = item.find('-');
    if (dash == std::string::npos) {
      out.push_back(std::stoi(item));
    } else {
      auto const lo = std::stoi(item.substr(0, dash));
      auto const hi = std::stoi(item.substr(dash + 1));
      for (int v = lo; v <= hi; ++v) {
        out.push_back(v);
      }
    }
  }
  return out;
}

[[nodiscard]] std::string format_bytes(std::uint64_t bytes)
{
  std::ostringstream os;
  os << std::fixed << std::setprecision(1);
  if (bytes >= GiB) {
    os << static_cast<double>(bytes) / static_cast<double>(GiB) << " GiB";
  } else if (bytes >= MiB) {
    os << static_cast<double>(bytes) / static_cast<double>(MiB) << " MiB";
  } else {
    os << static_cast<double>(bytes) / static_cast<double>(KiB) << " KiB";
  }
  return os.str();
}

//===----------------------------------------------------------------------===//
// A little JSON: a writer, and a reader for what the writer writes (the profile).
//===----------------------------------------------------------------------===//

[[nodiscard]] std::string json_escape(std::string_view s)
{
  std::string out;
  out.reserve(s.size() + 2);
  for (char const ch : s) {
    switch (ch) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\t': out += "\\t"; break;
      case '\r': out += "\\r"; break;
      default:
        if (static_cast<unsigned char>(ch) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(ch));
          out += buf;
        } else {
          out += ch;
        }
    }
  }
  return out;
}

/// Builds one JSON document: objects and arrays nest, commas are placed for the caller.
class json_writer {
 public:
  json_writer& begin_object()
  {
    value_prefix();
    _out << '{';
    _first.push_back(true);
    return *this;
  }
  json_writer& end_object()
  {
    _first.pop_back();
    _out << '}';
    return *this;
  }
  json_writer& begin_array()
  {
    value_prefix();
    _out << '[';
    _first.push_back(true);
    return *this;
  }
  json_writer& end_array()
  {
    _first.pop_back();
    _out << ']';
    return *this;
  }
  json_writer& key(std::string_view k)
  {
    comma();
    _out << '"' << json_escape(k) << "\":";
    _after_key = true;
    return *this;
  }
  json_writer& value(std::string_view s)
  {
    value_prefix();
    _out << '"' << json_escape(s) << '"';
    return *this;
  }
  json_writer& value(char const* s) { return value(std::string_view{s}); }
  json_writer& value(std::string const& s) { return value(std::string_view{s}); }
  json_writer& value(bool b)
  {
    value_prefix();
    _out << (b ? "true" : "false");
    return *this;
  }
  json_writer& value(double d)
  {
    value_prefix();
    if (std::isfinite(d)) {
      _out << std::setprecision(10) << d;
    } else {
      _out << "null";
    }
    return *this;
  }
  template <class int_t>
    requires std::is_integral_v<int_t>
  json_writer& value(int_t i)
  {
    value_prefix();
    _out << i;
    return *this;
  }
  template <class v_t>
  json_writer& field(std::string_view k, v_t const& v)
  {
    key(k);
    return value(v);
  }
  [[nodiscard]] std::string str() const { return _out.str(); }

 private:
  void comma()
  {
    if (_first.empty()) { return; }
    if (!_first.back()) { _out << ','; }
    _first.back() = false;
  }
  void value_prefix()
  {
    if (_after_key) {
      _after_key = false;
      return;
    }
    comma();
  }
  std::ostringstream _out;
  std::vector<bool> _first;
  bool _after_key{false};
};

struct json_value {
  using array  = std::vector<json_value>;
  using object = std::vector<std::pair<std::string, json_value>>;
  std::variant<std::nullptr_t, bool, double, std::string, array, object> v{nullptr};

  [[nodiscard]] json_value const* find(std::string_view k) const
  {
    if (auto const* o = std::get_if<object>(&v)) {
      for (auto const& [name, val] : *o) {
        if (name == k) { return &val; }
      }
    }
    return nullptr;
  }
  [[nodiscard]] json_value const& at(std::string_view k) const
  {
    auto const* found = find(k);
    if (found == nullptr) { throw std::runtime_error("profile: no key '" + std::string{k} + "'"); }
    return *found;
  }
  [[nodiscard]] std::string const& str() const { return std::get<std::string>(v); }
  [[nodiscard]] double num() const { return std::get<double>(v); }
  [[nodiscard]] std::uint64_t u64() const { return static_cast<std::uint64_t>(num()); }
  [[nodiscard]] array const& arr() const { return std::get<array>(v); }
  [[nodiscard]] object const& obj() const { return std::get<object>(v); }
};

class json_reader {
 public:
  explicit json_reader(std::string_view text) : _t(text) {}

  json_value parse()
  {
    auto out = value();
    skip();
    if (_i != _t.size()) { fail("trailing characters"); }
    return out;
  }

 private:
  [[noreturn]] void fail(std::string const& why) const
  {
    throw std::runtime_error("profile JSON at " + std::to_string(_i) + ": " + why);
  }
  void skip()
  {
    while (_i < _t.size() && std::isspace(static_cast<unsigned char>(_t[_i])) != 0) {
      ++_i;
    }
  }
  char peek()
  {
    skip();
    if (_i >= _t.size()) { fail("unexpected end"); }
    return _t[_i];
  }
  void expect(char c)
  {
    if (peek() != c) { fail(std::string{"expected '"} + c + "'"); }
    ++_i;
  }
  std::string string()
  {
    expect('"');
    std::string out;
    while (_i < _t.size() && _t[_i] != '"') {
      char c = _t[_i++];
      if (c == '\\') {
        if (_i >= _t.size()) { fail("bad escape"); }
        char const e = _t[_i++];
        switch (e) {
          case 'n': c = '\n'; break;
          case 't': c = '\t'; break;
          case 'r': c = '\r'; break;
          case 'b': c = '\b'; break;
          case 'f': c = '\f'; break;
          case 'u': {
            if (_i + 4 > _t.size()) { fail("bad \\u"); }
            auto const code = std::stoul(std::string{_t.substr(_i, 4)}, nullptr, 16);
            _i += 4;
            c = static_cast<char>(code & 0x7F);  // the writer only escapes control characters
            break;
          }
          default: c = e;
        }
      }
      out += c;
    }
    expect('"');
    return out;
  }
  json_value value()
  {
    json_value out;
    char const c = peek();
    if (c == '{') {
      ++_i;
      json_value::object o;
      if (peek() == '}') {
        ++_i;
      } else {
        for (;;) {
          auto k = string();
          expect(':');
          o.emplace_back(std::move(k), value());
          if (peek() == ',') {
            ++_i;
            continue;
          }
          expect('}');
          break;
        }
      }
      out.v = std::move(o);
    } else if (c == '[') {
      ++_i;
      json_value::array a;
      if (peek() == ']') {
        ++_i;
      } else {
        for (;;) {
          a.push_back(value());
          if (peek() == ',') {
            ++_i;
            continue;
          }
          expect(']');
          break;
        }
      }
      out.v = std::move(a);
    } else if (c == '"') {
      out.v = string();
    } else if (_t.substr(_i, 4) == "true") {
      _i += 4;
      out.v = true;
    } else if (_t.substr(_i, 5) == "false") {
      _i += 5;
      out.v = false;
    } else if (_t.substr(_i, 4) == "null") {
      _i += 4;
    } else {
      std::size_t used  = 0;
      auto const number = std::stod(std::string{_t.substr(_i, 40)}, &used);
      _i += used;
      out.v = number;
    }
    return out;
  }

  std::string_view _t;
  std::size_t _i{0};
};

//===----------------------------------------------------------------------===//
// Options
//===----------------------------------------------------------------------===//

constexpr char const* usage_text =
  R"(cucascade_tpch_s3_scan_benchmark: TPC-H column scans from S3 into GPU memory

  --dataset URI              s3://bucket/prefix of the TPC-H tables (required unless the
                             profile names it)
  --profile PATH             dataset profile (JSON + PATH.footers), built from the bucket when
                             missing (default: tpch_tables.json)
  --rebuild_profile          build the profile again
  --endpoint URL             default https://s3.<region>.amazonaws.com
  --region NAME              default $AWS_REGION, else eu-west-2
  --queries LIST             e.g. 1,5,6,7,18,21 or 1-22 (default 1)
  --n_gpu N                  GPUs 0..N-1 (default 1)
  --n_threads N              task threads per GPU (default 8)
  --readers_per_gpu N        REST drivers per GPU; thread t uses driver t % N (default n_threads)
  --connection_per_driver N  connections of one driver (default 128)
  --min_io BYTES             smallest GET while connections are spare (default 4MiB)
  --max_io BYTES             largest GET (default 16MiB)
  --h2d_chunk BYTES          staging lease = one host-to-device copy, and the largest GET
                             (default 4MiB)
  --staging_slots N          chunks fetching at once per driver; staging per driver is at most
                             slots x h2d_chunk (default 128; 0 = one per connection)
  --staging_floor BYTES      staging kept per slot for good (default 1MiB, <= h2d_chunk)
  --staging_soft BYTES       staging kept per slot once grown (default h2d_chunk)
  --bridge BYTES             gap a GET reads through when no connection is free (default 512KiB)
  --trim_leases 0|1          give back the part of a lease its chunk does not use (default 1)
  --whole_runs 0|1           end a chunk before a run it cannot hold whole (default 1)
  --host_block BYTES         pinned host block size (default 1MiB)
  --host_capacity BYTES      pinned host pool capacity (default 256GiB)
  --batch_size BYTES         uncompressed bytes of the needed columns per task (default 2GiB)
  --mode decode|io|io_host|host
                             decode: the whole task.  io: the same without
                             materialize_all_columns.  io_host: the same as io, but the planner
                             makes no copy to the GPU: a chunk's staging is recycled as soon as
                             its GETs are in (the device buffer is still allocated, nothing lands
                             in it).  host: the drivers alone, into a host buffer of each thread
                             (no planner, no staging) (default decode)
  --io planner|executor      planner: the task threads call the device planners themselves.
                             executor: every task takes a ticket and an io_context from an
                             io_executor, which makes a driver set per reader on its first
                             task (add --warmup 1) with h2d_chunk and its own staging
                             defaults.  Modes decode and io; no driver statistics (default
                             planner)
  --ticket_staging BYTES     executor: the staging the ticket of a task reserves (default 0:
                             the executor's policy)
  --iterations N             measured runs of each query (default 1)
  --warmup N                 unmeasured runs of each query first (default 0)
  --thread_cpus nonirq|all|LIST   CPUs of the task threads (default nonirq: not the NIC IRQ CPUs
                             nor their hyperthread siblings)
  --thread_pin core|set      a CPU each (default), or the whole set
  --driver_cpus none|nonirq|irq|all|core|LIST   CPUs of the drivers' workers (default nonirq);
                             core: one non-IRQ CPU each, from the end of the list
  --iowq_cpus inherit|nonirq|irq|all|LIST   CPUs of the drivers' io-wq workers, where kTLS
                             decrypts on EC2 (default inherit: the worker's)
  --min_mtu N                reject connections with a smaller effective MTU (default 8000; 0 off)
  --receive_buffer BYTES     per-connection receive buffer, the most one receive takes
                             (default 1MiB)
  --recv_iovecs N            iovecs per direct receive (default 64)
  --recv_waitall             MSG_WAITALL on direct body receives
  --so_rcvbuf BYTES          SO_RCVBUF of the connections (default 256KiB; 0: the kernel
                             autotunes)
  --dns_max_addresses N      S3 addresses kept per driver (default 64)
  --dns_accumulate           keep earlier DNS answers too
  --dns_ttl_ms N             DNS refresh period (default 60000)
  --conn_max_age_s N         idle time after which a connection is replaced (default 300; the
                             library's 20 recycles the connections a driver uses least)
  --dns_spread_ms N          before the warm-up, have each driver resolve S3 (one HEAD) and wait
                             N ms, so that with --dns_accumulate and a short --dns_ttl_ms its
                             connections spread over more S3 addresses (default 0)
  --tables LIST              only these tables of each query (e.g. lineitem)
  --max_tasks N              at most N tasks per query (0 = all)
  --warm_ms N                connect every driver's connections first and wait N ms (default 3000;
                             0 = no warm-up)
  --gpu_fraction F           GPU memory for the GPU spaces (default 0.85)
  --cuda_sync blocking|spin|auto  how threads wait in a stream sync (default blocking: CUDA's
                             spin-wait takes the CPUs that decrypt the network traffic)
  --json PATH                append one JSON line with the configuration and results
  --label TEXT               stored in the JSON line
  --interface NAME           NIC (default: the default route's)
  --log_level LEVEL          cuCascade's log threshold: trace|debug|info|warn|error|off (default
                             error: retries are counted, not logged)

 cucascade_tpch_s3_spill_benchmark only:
  --fill_fraction F          decode tables until each GPU space holds this share of its
                             capacity (default 0.6)
  --put_sizes LIST           bytes per PUT, in MiB: one object each (default 1,2,4,8,16)
  --writer_threads LIST      writer threads per GPU, each with a REST writer (default 4,8)
  --write_connections N      connections of each writer (default 64)
  --put_window N             PUTs a writer thread keeps queued (default 2 x write_connections)
  --spill_uri URI            where the objects go (default: the dataset's bucket, spill_bench/)
  --write_endpoint URL       default http://s3.<region>.amazonaws.com (no TLS)
  --so_sndbuf BYTES          SO_SNDBUF of the writers' connections (default 0: autotuned)
  --write_rounds N           runs of every (threads, PUT size) pair (default 1)
  --cleanup 0|1              delete the objects written at the end (default 1)
  --expect_continue          send a PUT's body only after 100 Continue: a throttled PUT then
                             costs no body bytes, every PUT one round trip more
  --send_zerocopy            send PUT bodies without copying them (io_uring SEND_ZC/SENDMSG_ZC)
  --zerocopy_min_bytes BYTES sends of fewer bytes are copied (default 64KiB)
  --max_send_iovecs N        buffers per send call: 1 = send/send_zc, more = sendmsg (default 64)
  --notsent_lowat BYTES      TCP_NOTSENT_LOWAT of the writers' sockets (default 0: the system's)
  --verify                   after each write run, check every object's ETag against the MD5 of
                             its bytes in host memory (single PUTs under SSE-S3)
)";

struct options {
  std::string dataset;
  std::string profile{"tpch_tables.json"};
  bool rebuild_profile{false};
  std::string endpoint;
  std::string region;
  std::vector<int> queries{1};
  int n_gpu{1};
  std::size_t n_threads{8};
  std::size_t readers_per_gpu{0};
  std::size_t connections{128};
  std::size_t min_io{4 * MiB};
  std::size_t max_io{16 * MiB};
  std::size_t h2d_chunk{4 * MiB};
  std::size_t staging_slots{128};
  std::size_t staging_floor{1 * MiB};
  std::size_t staging_soft{0};
  std::size_t bridge{512 * KiB};
  bool trim_leases{true};
  bool whole_runs{true};
  std::size_t host_block{1 * MiB};
  std::size_t host_capacity{256 * GiB};
  std::size_t batch_size{2 * GiB};
  std::string mode{"decode"};
  std::string io{"planner"};
  std::size_t ticket_staging{0};
  int iterations{1};
  int warmup{0};
  std::string thread_cpus{"nonirq"};
  std::string thread_pin{"core"};
  std::string driver_cpus{"nonirq"};
  std::string iowq_cpus{"inherit"};
  std::size_t min_mtu{8000};
  std::size_t receive_buffer{1 * MiB};
  std::size_t recv_iovecs{64};
  bool recv_waitall{false};
  std::size_t so_rcvbuf{256 * KiB};
  std::size_t dns_max_addresses{64};
  bool dns_accumulate{false};
  int dns_ttl_ms{60000};
  int conn_max_age_s{300};
  std::string cuda_sync{"blocking"};
  int dns_spread_ms{0};
  std::set<std::string> tables;
  std::size_t max_tasks{0};
  int warm_ms{3000};
  double gpu_fraction{0.85};
  std::string json;
  std::string label;
  std::string interface;
  // The spill benchmark (tpch_s3_spill_benchmark).
  double fill_fraction{0.6};
  std::vector<int> put_sizes_mib{1, 2, 4, 8, 16};
  std::vector<int> writer_threads{4, 8};
  std::size_t write_connections{64};
  std::size_t put_window{0};  ///< 0: twice write_connections
  std::string spill_uri;
  std::string write_endpoint;
  std::size_t so_sndbuf{0};
  bool cleanup{true};
  int write_rounds{1};
  bool expect_continue{false};
  bool send_zerocopy{false};
  std::size_t zerocopy_min_bytes{64 * KiB};
  std::size_t max_send_iovecs{64};
  std::size_t notsent_lowat{0};
  bool verify{false};
  std::string log_level{"error"};
  std::vector<std::pair<std::string, std::string>> given;  ///< as passed, for the JSON line
};

/// Apply --log_level.
void apply_log_level(std::string const& name)
{
  using cucascade::log::level;
  static std::map<std::string, level> const levels{{"trace", level::trace},
                                                   {"debug", level::debug},
                                                   {"info", level::info},
                                                   {"warn", level::warn},
                                                   {"error", level::error},
                                                   {"off", level::off}};
  auto const it = levels.find(name);
  if (it == levels.end()) { throw std::invalid_argument("--log_level: " + name); }
  cucascade::log::set_min_level(it->second);
}

[[nodiscard]] options parse_options(int argc, char** argv)
{
  std::map<std::string, std::string> raw;
  std::vector<std::pair<std::string, std::string>> given;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      std::cout << usage_text;
      std::exit(0);
    }
    if (arg.rfind("--", 0) != 0) { throw std::invalid_argument("unexpected argument: " + arg); }
    arg = arg.substr(2);
    std::string value;
    if (auto const eq = arg.find('='); eq != std::string::npos) {
      value = arg.substr(eq + 1);
      arg   = arg.substr(0, eq);
    } else if (i + 1 < argc && std::string_view{argv[i + 1]}.rfind("--", 0) != 0) {
      value = argv[++i];
    } else {
      value = "1";  // a flag
    }
    std::replace(arg.begin(), arg.end(), '-', '_');
    raw[arg] = value;
    given.emplace_back(arg, value);
  }

  options o;
  o.given = given;
  std::set<std::string> used;
  auto take = [&](std::string const& k) -> std::optional<std::string> {
    auto it = raw.find(k);
    if (it == raw.end()) { return std::nullopt; }
    used.insert(k);
    return it->second;
  };
  auto bytes = [&](std::string const& k, std::size_t& out) {
    if (auto v = take(k)) { out = parse_bytes(*v); }
  };
  auto count = [&](std::string const& k, std::size_t& out) {
    if (auto v = take(k)) { out = static_cast<std::size_t>(std::stoull(*v)); }
  };
  auto integer = [&](std::string const& k, int& out) {
    if (auto v = take(k)) { out = std::stoi(*v); }
  };
  auto text = [&](std::string const& k, std::string& out) {
    if (auto v = take(k)) { out = *v; }
  };
  auto flag = [&](std::string const& k, bool& out) {
    if (auto v = take(k)) { out = *v != "0" && lower(*v) != "false"; }
  };

  text("dataset", o.dataset);
  text("profile", o.profile);
  flag("rebuild_profile", o.rebuild_profile);
  text("endpoint", o.endpoint);
  text("region", o.region);
  if (auto v = take("queries")) { o.queries = parse_int_list(*v); }
  integer("n_gpu", o.n_gpu);
  count("n_threads", o.n_threads);
  count("readers_per_gpu", o.readers_per_gpu);
  text("io", o.io);
  bytes("ticket_staging", o.ticket_staging);
  count("connection_per_driver", o.connections);
  count("connections_per_driver", o.connections);
  bytes("min_io", o.min_io);
  bytes("max_io", o.max_io);
  bytes("h2d_chunk", o.h2d_chunk);
  count("staging_slots", o.staging_slots);
  bytes("staging_floor", o.staging_floor);
  bytes("staging_soft", o.staging_soft);
  bytes("bridge", o.bridge);
  flag("trim_leases", o.trim_leases);
  flag("whole_runs", o.whole_runs);
  bytes("host_block", o.host_block);
  bytes("host_capacity", o.host_capacity);
  bytes("batch_size", o.batch_size);
  text("mode", o.mode);
  integer("iterations", o.iterations);
  integer("warmup", o.warmup);
  text("thread_cpus", o.thread_cpus);
  text("thread_pin", o.thread_pin);
  text("driver_cpus", o.driver_cpus);
  text("iowq_cpus", o.iowq_cpus);
  count("min_mtu", o.min_mtu);
  bytes("receive_buffer", o.receive_buffer);
  count("recv_iovecs", o.recv_iovecs);
  flag("recv_waitall", o.recv_waitall);
  bytes("so_rcvbuf", o.so_rcvbuf);
  count("dns_max_addresses", o.dns_max_addresses);
  flag("dns_accumulate", o.dns_accumulate);
  integer("dns_ttl_ms", o.dns_ttl_ms);
  integer("conn_max_age_s", o.conn_max_age_s);
  text("cuda_sync", o.cuda_sync);
  integer("dns_spread_ms", o.dns_spread_ms);
  if (auto v = take("tables")) {
    std::stringstream in(*v);
    for (std::string t; std::getline(in, t, ',');) {
      if (!t.empty()) { o.tables.insert(t); }
    }
  }
  count("max_tasks", o.max_tasks);
  integer("warm_ms", o.warm_ms);
  if (auto v = take("gpu_fraction")) { o.gpu_fraction = std::stod(*v); }
  text("json", o.json);
  text("label", o.label);
  text("interface", o.interface);
  if (auto v = take("fill_fraction")) { o.fill_fraction = std::stod(*v); }
  if (auto v = take("put_sizes")) { o.put_sizes_mib = parse_int_list(*v); }
  if (auto v = take("writer_threads")) { o.writer_threads = parse_int_list(*v); }
  count("write_connections", o.write_connections);
  count("put_window", o.put_window);
  text("spill_uri", o.spill_uri);
  text("write_endpoint", o.write_endpoint);
  bytes("so_sndbuf", o.so_sndbuf);
  flag("cleanup", o.cleanup);
  integer("write_rounds", o.write_rounds);
  flag("expect_continue", o.expect_continue);
  flag("send_zerocopy", o.send_zerocopy);
  bytes("zerocopy_min_bytes", o.zerocopy_min_bytes);
  count("max_send_iovecs", o.max_send_iovecs);
  bytes("notsent_lowat", o.notsent_lowat);
  flag("verify", o.verify);
  text("log_level", o.log_level);

  for (auto const& [k, v] : raw) {
    if (used.count(k) == 0) { throw std::invalid_argument("unknown option --" + k); }
  }
  if (o.region.empty()) {
    auto const* env = std::getenv("AWS_REGION");
    o.region        = env != nullptr && *env != '\0' ? env : "eu-west-2";
  }
  if (o.endpoint.empty()) { o.endpoint = "https://s3." + o.region + ".amazonaws.com"; }
  if (o.readers_per_gpu == 0) { o.readers_per_gpu = o.n_threads; }
  if (o.staging_soft == 0) { o.staging_soft = o.h2d_chunk; }
  o.staging_floor = std::min(o.staging_floor, o.h2d_chunk);
  o.staging_soft  = std::clamp(o.staging_soft, o.staging_floor, o.h2d_chunk);
  if (o.mode != "decode" && o.mode != "io" && o.mode != "io_host" && o.mode != "host") {
    throw std::invalid_argument("--mode decode|io|io_host|host");
  }
  if (o.io != "planner" && o.io != "executor") {
    throw std::invalid_argument("--io planner|executor");
  }
  if (o.io == "executor" && (o.mode == "io_host" || o.mode == "host" || o.driver_cpus == "core")) {
    throw std::invalid_argument(
      "--io executor: not with --mode io_host|host or --driver_cpus core");
  }
  if (o.n_gpu < 1 || o.n_threads == 0) { throw std::invalid_argument("--n_gpu, --n_threads >= 1"); }
  return o;
}

//===----------------------------------------------------------------------===//
// TPC-H: the columns each query reads, per table (the union over the query's scans).
//===----------------------------------------------------------------------===//

struct table_columns {
  std::string table;
  std::vector<std::string> columns;
};

[[nodiscard]] std::map<int, std::vector<table_columns>> const& tpch_queries()
{
  static std::map<int, std::vector<table_columns>> const queries{
    {1,
     {{"lineitem",
       {"l_returnflag",
        "l_linestatus",
        "l_quantity",
        "l_extendedprice",
        "l_discount",
        "l_tax",
        "l_shipdate"}}}},
    {2,
     {{"part", {"p_partkey", "p_mfgr", "p_size", "p_type"}},
      {"supplier",
       {"s_suppkey", "s_name", "s_address", "s_nationkey", "s_phone", "s_acctbal", "s_comment"}},
      {"partsupp", {"ps_partkey", "ps_suppkey", "ps_supplycost"}},
      {"nation", {"n_nationkey", "n_name", "n_regionkey"}},
      {"region", {"r_regionkey", "r_name"}}}},
    {3,
     {{"customer", {"c_custkey", "c_mktsegment"}},
      {"orders", {"o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"}},
      {"lineitem", {"l_orderkey", "l_extendedprice", "l_discount", "l_shipdate"}}}},
    {4,
     {{"orders", {"o_orderkey", "o_orderdate", "o_orderpriority"}},
      {"lineitem", {"l_orderkey", "l_commitdate", "l_receiptdate"}}}},
    {5,
     {{"customer", {"c_custkey", "c_nationkey"}},
      {"orders", {"o_orderkey", "o_custkey", "o_orderdate"}},
      {"lineitem", {"l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"}},
      {"supplier", {"s_suppkey", "s_nationkey"}},
      {"nation", {"n_nationkey", "n_name", "n_regionkey"}},
      {"region", {"r_regionkey", "r_name"}}}},
    {6, {{"lineitem", {"l_quantity", "l_extendedprice", "l_discount", "l_shipdate"}}}},
    {7,
     {{"supplier", {"s_suppkey", "s_nationkey"}},
      {"lineitem", {"l_orderkey", "l_suppkey", "l_extendedprice", "l_discount", "l_shipdate"}},
      {"orders", {"o_orderkey", "o_custkey"}},
      {"customer", {"c_custkey", "c_nationkey"}},
      {"nation", {"n_nationkey", "n_name"}}}},
    {8,
     {{"part", {"p_partkey", "p_type"}},
      {"supplier", {"s_suppkey", "s_nationkey"}},
      {"lineitem", {"l_orderkey", "l_partkey", "l_suppkey", "l_extendedprice", "l_discount"}},
      {"orders", {"o_orderkey", "o_custkey", "o_orderdate"}},
      {"customer", {"c_custkey", "c_nationkey"}},
      {"nation", {"n_nationkey", "n_regionkey", "n_name"}},
      {"region", {"r_regionkey", "r_name"}}}},
    {9,
     {{"part", {"p_partkey", "p_name"}},
      {"supplier", {"s_suppkey", "s_nationkey"}},
      {"lineitem",
       {"l_orderkey", "l_partkey", "l_suppkey", "l_quantity", "l_extendedprice", "l_discount"}},
      {"partsupp", {"ps_partkey", "ps_suppkey", "ps_supplycost"}},
      {"orders", {"o_orderkey", "o_orderdate"}},
      {"nation", {"n_nationkey", "n_name"}}}},
    {10,
     {{"customer",
       {"c_custkey", "c_name", "c_acctbal", "c_address", "c_phone", "c_comment", "c_nationkey"}},
      {"orders", {"o_orderkey", "o_custkey", "o_orderdate"}},
      {"lineitem", {"l_orderkey", "l_extendedprice", "l_discount", "l_returnflag"}},
      {"nation", {"n_nationkey", "n_name"}}}},
    {11,
     {{"partsupp", {"ps_partkey", "ps_suppkey", "ps_availqty", "ps_supplycost"}},
      {"supplier", {"s_suppkey", "s_nationkey"}},
      {"nation", {"n_nationkey", "n_name"}}}},
    {12,
     {{"orders", {"o_orderkey", "o_orderpriority"}},
      {"lineitem", {"l_orderkey", "l_shipmode", "l_commitdate", "l_receiptdate", "l_shipdate"}}}},
    {13, {{"customer", {"c_custkey"}}, {"orders", {"o_orderkey", "o_custkey", "o_comment"}}}},
    {14,
     {{"lineitem", {"l_partkey", "l_extendedprice", "l_discount", "l_shipdate"}},
      {"part", {"p_partkey", "p_type"}}}},
    {15,
     {{"lineitem", {"l_suppkey", "l_extendedprice", "l_discount", "l_shipdate"}},
      {"supplier", {"s_suppkey", "s_name", "s_address", "s_phone"}}}},
    {16,
     {{"partsupp", {"ps_partkey", "ps_suppkey"}},
      {"part", {"p_partkey", "p_brand", "p_type", "p_size"}},
      {"supplier", {"s_suppkey", "s_comment"}}}},
    {17,
     {{"lineitem", {"l_partkey", "l_quantity", "l_extendedprice"}},
      {"part", {"p_partkey", "p_brand", "p_container"}}}},
    {18,
     {{"customer", {"c_custkey", "c_name"}},
      {"orders", {"o_orderkey", "o_custkey", "o_orderdate", "o_totalprice"}},
      {"lineitem", {"l_orderkey", "l_quantity"}}}},
    {19,
     {{"lineitem",
       {"l_partkey",
        "l_quantity",
        "l_extendedprice",
        "l_discount",
        "l_shipinstruct",
        "l_shipmode"}},
      {"part", {"p_partkey", "p_brand", "p_container", "p_size"}}}},
    {20,
     {{"supplier", {"s_suppkey", "s_name", "s_address", "s_nationkey"}},
      {"nation", {"n_nationkey", "n_name"}},
      {"partsupp", {"ps_partkey", "ps_suppkey", "ps_availqty"}},
      {"part", {"p_partkey", "p_name"}},
      {"lineitem", {"l_partkey", "l_suppkey", "l_quantity", "l_shipdate"}}}},
    {21,
     {{"supplier", {"s_suppkey", "s_name", "s_nationkey"}},
      {"lineitem", {"l_orderkey", "l_suppkey", "l_receiptdate", "l_commitdate"}},
      {"orders", {"o_orderkey", "o_orderstatus"}},
      {"nation", {"n_nationkey", "n_name"}}}},
    {22, {{"customer", {"c_custkey", "c_phone", "c_acctbal"}}, {"orders", {"o_custkey"}}}},
  };
  return queries;
}

constexpr std::array<char const*, 8> tpch_tables{
  "lineitem", "orders", "customer", "part", "partsupp", "supplier", "nation", "region"};

//===----------------------------------------------------------------------===//
// S3
//===----------------------------------------------------------------------===//

struct s3_location {
  std::string bucket;
  std::string prefix;  ///< no trailing slash
};

[[nodiscard]] s3_location parse_s3_uri(std::string const& uri)
{
  if (uri.rfind("s3://", 0) != 0) { throw std::invalid_argument("not an s3:// URI: " + uri); }
  auto rest_of   = uri.substr(5);
  auto const cut = rest_of.find('/');
  s3_location out;
  out.bucket = rest_of.substr(0, cut);
  out.prefix = cut == std::string::npos ? "" : rest_of.substr(cut + 1);
  while (!out.prefix.empty() && out.prefix.back() == '/') {
    out.prefix.pop_back();
  }
  return out;
}

/// Credentials from the environment, else from the AWS CLI's chain (the instance role).
[[nodiscard]] s3::static_credentials load_credentials()
{
  auto env = [](char const* name) {
    auto const* v = std::getenv(name);
    return v != nullptr ? std::string{v} : std::string{};
  };
  s3::static_credentials c;
  c.access_key_id     = env("AWS_ACCESS_KEY_ID");
  c.secret_access_key = env("AWS_SECRET_ACCESS_KEY");
  c.session_token     = env("AWS_SESSION_TOKEN");
  if (!c.access_key_id.empty() && !c.secret_access_key.empty()) { return c; }
  c = {};
  if (auto* pipe =
        ::popen("aws configure export-credentials --format env-no-export 2>/dev/null", "r");
      pipe != nullptr) {
    char line[4096];
    while (std::fgets(line, sizeof(line), pipe) != nullptr) {
      std::string text{line};
      while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) {
        text.pop_back();
      }
      auto const eq = text.find('=');
      if (eq == std::string::npos) { continue; }
      auto const k = text.substr(0, eq);
      auto const v = text.substr(eq + 1);
      if (k == "AWS_ACCESS_KEY_ID") { c.access_key_id = v; }
      if (k == "AWS_SECRET_ACCESS_KEY") { c.secret_access_key = v; }
      if (k == "AWS_SESSION_TOKEN") { c.session_token = v; }
    }
    ::pclose(pipe);
  }
  if (c.access_key_id.empty() || c.secret_access_key.empty()) {
    throw std::runtime_error(
      "no AWS credentials: set AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY (/ AWS_SESSION_TOKEN) or "
      "make `aws configure export-credentials` work");
  }
  return c;
}

[[nodiscard]] std::vector<s3::list_entry> list_objects(drv::rest_reader& reader,
                                                       std::string const& bucket,
                                                       std::string const& prefix)
{
  std::vector<s3::list_entry> out;
  std::string token;
  for (;;) {
    std::string query;
    if (!token.empty()) { query += "continuation-token=" + s3::uri_encode(token, true) + "&"; }
    query += "list-type=2&max-keys=1000&prefix=" + s3::uri_encode(prefix, true);
    auto const xml = reader.list(bucket, query).get(std::chrono::seconds{60});
    auto page      = s3::parse_list_objects_v2(xml);
    for (auto& e : page.entries) {
      out.push_back(std::move(e));
    }
    if (!page.is_truncated) { break; }
    token = page.next_continuation_token;
  }
  return out;
}

//===----------------------------------------------------------------------===//
// Dataset profile: files of each table, their sizes, ETags and footers.
//===----------------------------------------------------------------------===//

struct file_entry {
  std::string table;
  std::string key;
  std::uint64_t size{0};
  std::string etag;
  std::uint64_t footer_offset{0};  ///< in the sidecar
  std::uint64_t footer_size{0};
  std::vector<std::uint8_t> footer;  ///< the thrift FileMetaData, without length and magic
  std::shared_ptr<pq::FileMetaData const> meta;
  drv::rest_object object;
};

struct dataset_profile {
  std::string dataset;
  std::map<std::string, std::vector<file_entry>> tables;
};

/// part.10.parquet after part.9.parquet.
[[nodiscard]] bool natural_less(std::string const& a, std::string const& b)
{
  std::size_t i = 0;
  std::size_t j = 0;
  while (i < a.size() && j < b.size()) {
    if (std::isdigit(static_cast<unsigned char>(a[i])) != 0 &&
        std::isdigit(static_cast<unsigned char>(b[j])) != 0) {
      std::size_t ie = i;
      std::size_t je = j;
      while (ie < a.size() && std::isdigit(static_cast<unsigned char>(a[ie])) != 0) {
        ++ie;
      }
      while (je < b.size() && std::isdigit(static_cast<unsigned char>(b[je])) != 0) {
        ++je;
      }
      auto const na = std::stoull(a.substr(i, ie - i));
      auto const nb = std::stoull(b.substr(j, je - j));
      if (na != nb) { return na < nb; }
      i = ie;
      j = je;
    } else {
      if (a[i] != b[j]) { return a[i] < b[j]; }
      ++i;
      ++j;
    }
  }
  return a.size() - i < b.size() - j;
}

/// The footer of a parquet file from its last bytes, or nullopt when they do not hold it all
/// (then *needed is the tail length that would).
[[nodiscard]] std::optional<std::vector<std::uint8_t>> footer_of(std::vector<char> const& tail,
                                                                 std::uint64_t file_size,
                                                                 std::size_t* needed)
{
  if (tail.size() < 8) { throw std::runtime_error("parquet tail shorter than 8 bytes"); }
  auto const* end = tail.data() + tail.size();
  if (std::memcmp(end - 4, "PAR1", 4) != 0) { throw std::runtime_error("not a parquet file"); }
  std::uint32_t length = 0;
  std::memcpy(&length, end - 8, sizeof(length));
  if (std::uint64_t{length} + 8 > file_size) { throw std::runtime_error("corrupt parquet footer"); }
  if (std::size_t{length} + 8 > tail.size()) {
    *needed = std::size_t{length} + 8;
    return std::nullopt;
  }
  auto const* first = reinterpret_cast<std::uint8_t const*>(end - 8 - length);
  return std::vector<std::uint8_t>(first, first + length);
}

void save_profile(dataset_profile const& profile, std::string const& path)
{
  auto const sidecar = path + ".footers";
  std::ofstream blobs(sidecar, std::ios::binary | std::ios::trunc);
  json_writer w;
  w.begin_object();
  w.field("format", "cucascade-tpch-s3-profile/1");
  w.field("dataset", profile.dataset);
  w.field("footers", sidecar.substr(sidecar.find_last_of('/') + 1));
  w.key("tables").begin_object();
  std::uint64_t at = 0;
  for (auto const& [table, files] : profile.tables) {
    w.key(table).begin_array();
    for (auto const& f : files) {
      blobs.write(reinterpret_cast<char const*>(f.footer.data()),
                  static_cast<std::streamsize>(f.footer.size()));
      w.begin_object()
        .field("key", f.key)
        .field("size", f.size)
        .field("etag", f.etag)
        .field("footer_offset", at)
        .field("footer_size", static_cast<std::uint64_t>(f.footer.size()))
        .end_object();
      at += f.footer.size();
    }
    w.end_array();
  }
  w.end_object();
  w.end_object();
  if (!blobs) { throw std::runtime_error("cannot write " + sidecar); }
  std::ofstream out(path, std::ios::trunc);
  out << w.str() << "\n";
  if (!out) { throw std::runtime_error("cannot write " + path); }
}

[[nodiscard]] std::optional<dataset_profile> load_profile(std::string const& path)
{
  std::ifstream in(path);
  if (!in) { return std::nullopt; }
  std::stringstream text;
  text << in.rdbuf();
  auto const doc = json_reader(text.str()).parse();
  dataset_profile profile;
  profile.dataset   = doc.at("dataset").str();
  auto const dir    = path.find_last_of('/') == std::string::npos
                        ? std::string{}
                        : path.substr(0, path.find_last_of('/') + 1);
  auto const footer = dir + doc.at("footers").str();
  std::ifstream blobs(footer, std::ios::binary);
  if (!blobs) { throw std::runtime_error("profile: cannot read " + footer); }
  for (auto const& [table, files] : doc.at("tables").obj()) {
    auto& list = profile.tables[table];
    for (auto const& f : files.arr()) {
      file_entry e;
      e.table         = table;
      e.key           = f.at("key").str();
      e.size          = f.at("size").u64();
      e.etag          = f.at("etag").str();
      e.footer_offset = f.at("footer_offset").u64();
      e.footer_size   = f.at("footer_size").u64();
      e.footer.resize(e.footer_size);
      blobs.seekg(static_cast<std::streamoff>(e.footer_offset));
      blobs.read(reinterpret_cast<char*>(e.footer.data()),
                 static_cast<std::streamsize>(e.footer_size));
      if (!blobs) { throw std::runtime_error("profile: short footer sidecar " + footer); }
      list.push_back(std::move(e));
    }
  }
  return profile;
}

[[nodiscard]] dataset_profile build_profile(drv::rest_reader& reader, std::string const& dataset)
{
  auto const where = parse_s3_uri(dataset);
  dataset_profile profile;
  profile.dataset = dataset;
  std::cout << "building the profile of " << dataset << "\n";
  for (auto const* table : tpch_tables) {
    auto const prefix = where.prefix + "/" + table + "/";
    auto entries      = list_objects(reader, where.bucket, prefix);
    std::vector<file_entry> files;
    for (auto& e : entries) {
      if (e.key.size() < 8 || e.key.substr(e.key.size() - 8) != ".parquet") { continue; }
      file_entry f;
      f.table = table;
      f.key   = std::move(e.key);
      f.size  = e.size;
      f.etag  = std::move(e.etag);
      files.push_back(std::move(f));
    }
    std::sort(files.begin(), files.end(), [](file_entry const& a, file_entry const& b) {
      return natural_less(a.key, b.key);
    });
    // Footers: the last MiB of every file at once, and again for the few that need more.
    constexpr std::size_t probe = MiB;
    std::vector<cucascade::exec::semi_future<drv::rest_tail>> tails;
    tails.reserve(files.size());
    for (auto const& f : files) {
      tails.push_back(reader.tail(where.bucket, f.key, probe));
    }
    for (std::size_t i = 0; i < files.size(); ++i) {
      auto t           = std::move(tails[i]).get(std::chrono::seconds{120});
      std::size_t need = 0;
      auto footer      = footer_of(t.bytes, files[i].size, &need);
      if (!footer) {
        auto again = reader.tail(where.bucket, files[i].key, need).get(std::chrono::seconds{120});
        footer     = footer_of(again.bytes, files[i].size, &need);
        if (!footer) { throw std::runtime_error("footer of " + files[i].key + " not found"); }
      }
      if (!t.object.etag.empty()) { files[i].etag = t.object.etag; }
      files[i].footer = std::move(*footer);
    }
    std::uint64_t bytes = 0;
    for (auto const& f : files) {
      bytes += f.size;
    }
    std::cout << "  " << std::setw(9) << table << ": " << std::setw(4) << files.size() << " files, "
              << format_bytes(bytes) << "\n";
    profile.tables[table] = std::move(files);
  }
  return profile;
}

/// Parse the footers of @p files into their metadata, on a few threads.
void parse_footers(std::vector<file_entry*> const& files)
{
  std::atomic<std::size_t> next{0};
  std::mutex lock;
  std::exception_ptr error;
  std::vector<std::thread> pool;
  auto const threads = std::min<std::size_t>(16, std::max<std::size_t>(1, files.size()));
  for (std::size_t t = 0; t < threads; ++t) {
    pool.emplace_back([&] {
      std::ignore        = cudaSetDevice(0);
      auto const options = cudf::io::parquet_reader_options::builder().build();
      for (;;) {
        auto const i = next.fetch_add(1);
        if (i >= files.size()) { return; }
        auto& f = *files[i];
        if (f.meta) { continue; }
        try {
#if CUCASCADE_CUDF_MEMORY_RESOURCES
          std::span<std::uint8_t const> const footer(f.footer.data(), f.footer.size());
#else
          cudf::host_span<std::uint8_t const> const footer(f.footer.data(), f.footer.size());
#endif
          hs::hybrid_scan_reader reader(footer, options);
          f.meta = std::make_shared<pq::FileMetaData const>(reader.parquet_metadata());
        } catch (...) {
          std::lock_guard guard(lock);
          if (!error) { error = std::current_exception(); }
        }
      }
    });
  }
  for (auto& t : pool) {
    t.join();
  }
  if (error) { std::rethrow_exception(error); }
}

//===----------------------------------------------------------------------===//
// Plan: tasks of about batch_size uncompressed bytes of the needed columns.
//===----------------------------------------------------------------------===//

/// What @p rows of a column chunk take once decoded by cuDF: the width of its type, and for
/// strings their bytes (from the chunk's size statistics, else its plain-encoded size) and a
/// 4-byte offset each.  Validity masks are not counted (TPC-H has no nulls).
[[nodiscard]] std::uint64_t decoded_bytes(pq::FileMetaData const& meta,
                                          pq::ColumnChunkMetaData const& chunk,
                                          std::uint64_t rows)
{
  switch (chunk.type) {
    case pq::Type::BOOLEAN: return rows;
    case pq::Type::INT32:
    case pq::Type::FLOAT: return 4 * rows;
    case pq::Type::INT64:
    case pq::Type::DOUBLE:
    case pq::Type::INT96: return 8 * rows;
    case pq::Type::FIXED_LEN_BYTE_ARRAY: {
      std::int32_t length = 16;
      bool decimal        = false;
      for (auto const& e : meta.schema) {
        if (!chunk.path_in_schema.empty() && e.name == chunk.path_in_schema.back()) {
          length  = e.type_length;
          decimal = e.converted_type == pq::ConvertedType::DECIMAL || e.decimal_precision > 0;
          break;
        }
      }
      if (decimal) { return (length <= 4 ? 4 : length <= 8 ? 8 : 16) * rows; }
      return (static_cast<std::uint64_t>(length) + 4) * rows;
    }
    default: {  // BYTE_ARRAY: strings
      std::uint64_t chars = 0;
      if (chunk.size_statistics && chunk.size_statistics->unencoded_byte_array_data_bytes) {
        chars = static_cast<std::uint64_t>(*chunk.size_statistics->unencoded_byte_array_data_bytes);
      } else {
        // Plain encoding stores a 4-byte length before each value.
        auto const raw = static_cast<std::uint64_t>(chunk.total_uncompressed_size);
        chars          = raw > 4 * rows ? raw - 4 * rows : raw;
      }
      return chars + 4 * rows;
    }
  }
}

struct slice {
  file_entry const* file{nullptr};
  std::vector<cudf::size_type> row_groups;
};

struct scan_task {
  int query{0};
  std::string table;
  cudf::io::parquet_reader_options const* options{nullptr};
  std::vector<slice> slices;
  std::vector<cudf::io::text::byte_range_info> ranges;  ///< column chunks, in the reader's order
  std::vector<std::size_t> range_slice;                 ///< the slice (file) of each range
  std::uint64_t compressed{0};                          ///< bytes to read
  std::uint64_t uncompressed{0};                        ///< of the needed columns, per the footers
  std::uint64_t table_bytes{0};  ///< the decoded table, estimated (decoded_bytes)
  std::uint64_t rows{0};
};

struct query_plan {
  int query{0};
  /// One per table; on the heap, so that the tasks' pointers survive moves of the plan.
  std::vector<std::unique_ptr<cudf::io::parquet_reader_options>> reader_options;
  std::vector<scan_task> tasks;
  std::uint64_t compressed{0};
  std::uint64_t uncompressed{0};
  std::uint64_t table_bytes{0};
  std::size_t ranges{0};
  std::size_t runs{0};  ///< ranges that follow each other in a file count as one
};

void compute_ranges(scan_task& t)
{
  if (t.slices.size() == 1) {
    hs::hybrid_scan_reader reader(*t.slices.front().file->meta, *t.options);
    t.ranges = reader.all_column_chunks_byte_ranges(t.slices.front().row_groups, *t.options);
    t.range_slice.assign(t.ranges.size(), 0);
  } else {
    std::vector<pq::FileMetaData> metas;
    std::vector<std::vector<cudf::size_type>> groups;
    for (auto const& s : t.slices) {
      metas.push_back(*s.file->meta);
      groups.push_back(s.row_groups);
    }
    hs::hybrid_scan_multifile reader(
      cudf::host_span<pq::FileMetaData const>(metas.data(), metas.size()), *t.options);
    auto [ranges, sources] = reader.all_column_chunks_byte_ranges(
      cudf::host_span<std::vector<cudf::size_type> const>(groups.data(), groups.size()),
      *t.options);
    t.ranges = std::move(ranges);
    t.range_slice.clear();
    for (auto const s : sources) {
      t.range_slice.push_back(static_cast<std::size_t>(s));
    }
  }
  t.compressed = 0;
  for (auto const& r : t.ranges) {
    t.compressed += static_cast<std::uint64_t>(r.size());
  }
}

[[nodiscard]] query_plan plan_query(int query, dataset_profile const& profile, options const& o)
{
  query_plan plan;
  plan.query = query;
  for (auto const& wanted : tpch_queries().at(query)) {
    if (!o.tables.empty() && o.tables.count(wanted.table) == 0) { continue; }
    auto const found = profile.tables.find(wanted.table);
    if (found == profile.tables.end() || found->second.empty()) {
      throw std::runtime_error("the dataset has no table " + wanted.table);
    }
    auto const& reader_options =
      *plan.reader_options.emplace_back(std::make_unique<cudf::io::parquet_reader_options>(
        cudf::io::parquet_reader_options::builder().column_names(wanted.columns).build()));
    scan_task current;
    auto reset = [&] {
      current         = scan_task{};
      current.query   = query;
      current.table   = wanted.table;
      current.options = &reader_options;
    };
    auto close = [&] {
      if (!current.slices.empty()) { plan.tasks.push_back(std::move(current)); }
      reset();
    };
    reset();
    for (auto const& f : found->second) {
      auto const& meta = *f.meta;
      if (meta.row_groups.empty()) { continue; }
      std::vector<std::size_t> columns;
      auto const& first = meta.row_groups.front().columns;
      for (auto const& name : wanted.columns) {
        auto const at = std::find_if(first.begin(), first.end(), [&](pq::ColumnChunk const& c) {
          return !c.meta_data.path_in_schema.empty() && c.meta_data.path_in_schema.front() == name;
        });
        if (at == first.end()) { throw std::runtime_error(f.key + " has no column " + name); }
        columns.push_back(static_cast<std::size_t>(at - first.begin()));
      }
      for (std::size_t rg = 0; rg < meta.row_groups.size(); ++rg) {
        auto const& group   = meta.row_groups[rg];
        std::uint64_t bytes = 0;
        std::uint64_t table = 0;
        for (auto const c : columns) {
          auto const& chunk = group.columns[c].meta_data;
          bytes += static_cast<std::uint64_t>(chunk.total_uncompressed_size);
          table += decoded_bytes(meta, chunk, static_cast<std::uint64_t>(group.num_rows));
        }
        if (current.slices.empty() || current.slices.back().file != &f) {
          current.slices.push_back({&f, {}});
        }
        current.slices.back().row_groups.push_back(static_cast<cudf::size_type>(rg));
        current.uncompressed += bytes;
        current.table_bytes += table;
        current.rows += static_cast<std::uint64_t>(group.num_rows);
        if (current.table_bytes >= o.batch_size) { close(); }
      }
    }
    close();
  }
  if (o.max_tasks != 0 && plan.tasks.size() > o.max_tasks) { plan.tasks.resize(o.max_tasks); }

  // The byte ranges of each task, on a few threads.
  std::atomic<std::size_t> next{0};
  std::mutex lock;
  std::exception_ptr error;
  std::vector<std::thread> pool;
  for (std::size_t t = 0; t < std::min<std::size_t>(16, plan.tasks.size()); ++t) {
    pool.emplace_back([&] {
      std::ignore = cudaSetDevice(0);
      for (;;) {
        auto const i = next.fetch_add(1);
        if (i >= plan.tasks.size()) { return; }
        try {
          compute_ranges(plan.tasks[i]);
        } catch (...) {
          std::lock_guard guard(lock);
          if (!error) { error = std::current_exception(); }
        }
      }
    });
  }
  for (auto& t : pool) {
    t.join();
  }
  if (error) { std::rethrow_exception(error); }

  for (auto const& t : plan.tasks) {
    plan.compressed += t.compressed;
    plan.uncompressed += t.uncompressed;
    plan.table_bytes += t.table_bytes;
    plan.ranges += t.ranges.size();
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;  // per slice: sorted, merged
    for (std::size_t s = 0; s < t.slices.size(); ++s) {
      spans.clear();
      for (std::size_t i = 0; i < t.ranges.size(); ++i) {
        if (t.range_slice[i] != s || t.ranges[i].size() == 0) { continue; }
        auto const off = static_cast<std::uint64_t>(t.ranges[i].offset());
        spans.emplace_back(off, off + static_cast<std::uint64_t>(t.ranges[i].size()));
      }
      std::sort(spans.begin(), spans.end());
      std::uint64_t end = 0;
      for (std::size_t i = 0; i < spans.size(); ++i) {
        if (i == 0 || spans[i].first > end) { ++plan.runs; }
        end = std::max(end, spans[i].second);
      }
    }
  }
  return plan;
}

//===----------------------------------------------------------------------===//
// CPUs
//===----------------------------------------------------------------------===//

[[nodiscard]] std::string read_text(std::string const& path)
{
  std::ifstream in(path);
  std::stringstream text;
  text << in.rdbuf();
  auto s = text.str();
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())) != 0) {
    s.pop_back();
  }
  return s;
}

struct cpu_layout {
  std::string interface;
  std::vector<int> online;
  std::vector<int> irq;       ///< the NIC's queue IRQ CPUs
  std::vector<int> irq_core;  ///< and their hyperthread siblings
  std::vector<int> nonirq;    ///< online, not irq_core
};

[[nodiscard]] cpu_layout discover_cpus(std::string const& configured)
{
  cpu_layout out;
  out.online = cmem::online_cpus();
  if (auto const name = cmem::select_egress_interface(configured)) {
    out.interface = *name;
    if (auto const nic = cmem::discover_nic(*name)) { out.irq = nic->irq_cpus; }
  }
  std::set<int> core;
  for (auto const c : out.irq) {
    auto const siblings = read_text("/sys/devices/system/cpu/cpu" + std::to_string(c) +
                                    "/topology/thread_siblings_list");
    for (auto const s : cmem::parse_cpu_list(siblings.empty() ? std::to_string(c) : siblings)) {
      core.insert(s);
    }
  }
  out.irq_core.assign(core.begin(), core.end());
  for (auto const c : out.online) {
    if (core.count(c) == 0) { out.nonirq.push_back(c); }
  }
  if (out.nonirq.empty()) { out.nonirq = out.online; }
  return out;
}

/// A named CPU set: nonirq, irq, all, or a list.
[[nodiscard]] std::vector<int> cpu_set_of(std::string const& name, cpu_layout const& cpus)
{
  if (name == "nonirq") { return cpus.nonirq; }
  if (name == "irq") { return cpus.irq.empty() ? cpus.online : cpus.irq; }
  if (name == "all") { return cpus.online; }
  return parse_int_list(name);
}

void pin_current_thread(std::vector<int> const& cpus)
{
  if (cpus.empty()) { return; }
  cpu_set_t set;
  CPU_ZERO(&set);
  for (auto const c : cpus) {
    CPU_SET(static_cast<std::size_t>(c), &set);
  }
  std::ignore = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

//===----------------------------------------------------------------------===//
// System counters: NIC bytes, ENA allowances, CPU time.
//===----------------------------------------------------------------------===//

[[nodiscard]] std::uint64_t read_u64(std::string const& path)
{
  auto const text = read_text(path);
  return text.empty() ? 0 : std::stoull(text);
}

[[nodiscard]] std::map<std::string, std::uint64_t> ethtool_stats(std::string const& interface)
{
  std::map<std::string, std::uint64_t> out;
  if (interface.empty()) { return out; }
  auto const command = "ethtool -S " + interface + " 2>/dev/null";
  if (auto* pipe = ::popen(command.c_str(), "r"); pipe != nullptr) {
    char line[512];
    while (std::fgets(line, sizeof(line), pipe) != nullptr) {
      std::string text{line};
      auto const colon = text.find(':');
      if (colon == std::string::npos) { continue; }
      auto name = text.substr(0, colon);
      name.erase(0, name.find_first_not_of(" \t"));
      try {
        out[name] = std::stoull(text.substr(colon + 1));
      } catch (...) {
      }
    }
    ::pclose(pipe);
  }
  return out;
}

/// /proc/stat per CPU: user nice system idle iowait irq softirq steal.
using cpu_times = std::map<int, std::array<std::uint64_t, 8>>;

[[nodiscard]] cpu_times read_cpu_times()
{
  cpu_times out;
  std::ifstream in("/proc/stat");
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("cpu", 0) != 0 || line.size() < 4 ||
        std::isdigit(static_cast<unsigned char>(line[3])) == 0) {
      continue;
    }
    std::istringstream fields(line.substr(3));
    int cpu = 0;
    fields >> cpu;
    std::array<std::uint64_t, 8> t{};
    for (auto& v : t) {
      fields >> v;
    }
    out[cpu] = t;
  }
  return out;
}

struct cpu_usage {
  double busy{0};     ///< CPUs busy (sum over the set: 3.5 = three and a half CPUs)
  double softirq{0};  ///< of which softirq
  double system{0};   ///< of which kernel (not irq)
  double user{0};
  std::size_t cpus{0};
};

[[nodiscard]] cpu_usage usage_of(cpu_times const& a,
                                 cpu_times const& b,
                                 std::vector<int> const& set)
{
  cpu_usage u;
  for (auto const c : set) {
    auto const ia = a.find(c);
    auto const ib = b.find(c);
    if (ia == a.end() || ib == b.end()) { continue; }
    std::array<double, 8> d{};
    double total = 0;
    for (std::size_t i = 0; i < 8; ++i) {
      d[i] = static_cast<double>(ib->second[i] - ia->second[i]);
      total += d[i];
    }
    if (total <= 0) { continue; }
    u.busy += (total - d[3] - d[4]) / total;
    u.softirq += d[6] / total;
    u.system += (d[2] + d[5]) / total;
    u.user += (d[0] + d[1]) / total;
    ++u.cpus;
  }
  return u;
}

/// Samples the NIC's received bytes and the pinned staging held, every few milliseconds.
class sampler {
 public:
  struct sample {
    double t;
    std::uint64_t rx;
    std::uint64_t staging;
    std::uint64_t gpu;  ///< the most any one GPU space has allocated
  };

  /// @param counter The NIC counter sampled as `rx`: rx_bytes, or tx_bytes for writes.
  sampler(std::string interface,
          cmem::fixed_size_host_memory_resource const* host,
          std::vector<cmem::reservation_aware_resource_adaptor const*> gpus,
          std::string const& counter = "rx_bytes")
    : _rx_path(interface.empty() ? std::string{}
                                 : "/sys/class/net/" + interface + "/statistics/" + counter),
      _host(host),
      _gpus(std::move(gpus))
  {
  }

  void start(clock_type::time_point origin)
  {
    _samples.clear();
    _stop   = false;
    _origin = origin;
    _thread = std::thread([this] {
      while (!_stop.load(std::memory_order_relaxed)) {
        take();
        std::this_thread::sleep_for(std::chrono::milliseconds{20});
      }
      take();
    });
  }

  std::vector<sample> stop()
  {
    _stop = true;
    if (_thread.joinable()) { _thread.join(); }
    return std::move(_samples);
  }

 private:
  void take()
  {
    sample s{};
    s.t       = seconds_between(_origin, clock_type::now());
    s.rx      = _rx_path.empty() ? 0 : read_u64(_rx_path);
    s.staging = _host != nullptr ? _host->get_total_allocated_bytes() : 0;
    s.gpu     = 0;
    for (auto const* g : _gpus) {
      s.gpu = std::max<std::uint64_t>(s.gpu, g->get_total_allocated_bytes());
    }
    _samples.push_back(s);
  }

  std::string _rx_path;
  cmem::fixed_size_host_memory_resource const* _host;
  std::vector<cmem::reservation_aware_resource_adaptor const*> _gpus;
  std::vector<sample> _samples;
  std::atomic<bool> _stop{false};
  clock_type::time_point _origin;
  std::thread _thread;
};

//===----------------------------------------------------------------------===//
// Runtime: memory spaces, drivers with their planners, task threads.
//===----------------------------------------------------------------------===//

/// The GPU space's allocator as the device's current resource, for the allocations of cuDF that
/// do not go through the memory_resources it is given.  The space outlives every use.
class space_resource {
 public:
  explicit space_resource(rmm::device_async_resource_ref upstream) : _upstream(upstream) {}
  void* allocate(::cuda::stream_ref s, std::size_t b, std::size_t a = alignof(std::max_align_t))
  {
    return _upstream.allocate(s, b, a);
  }
  void deallocate(::cuda::stream_ref s,
                  void* p,
                  std::size_t b,
                  std::size_t a = alignof(std::max_align_t)) noexcept
  {
    _upstream.deallocate(s, p, b, a);
  }
  void* allocate_sync(std::size_t b, std::size_t a = alignof(std::max_align_t))
  {
    return allocate(::cuda::stream_ref{cudaStream_t{nullptr}}, b, a);
  }
  void deallocate_sync(void* p, std::size_t b, std::size_t a = alignof(std::max_align_t)) noexcept
  {
    deallocate(::cuda::stream_ref{cudaStream_t{nullptr}}, p, b, a);
  }
  bool operator==(space_resource const& other) const noexcept
  {
    return _upstream == other._upstream;
  }
  friend void get_property(space_resource const&, ::cuda::mr::device_accessible) noexcept {}

 private:
  rmm::device_async_resource_ref _upstream;
};

struct worker_slot {
  int device{0};
  std::size_t gpu{0};
  std::size_t index{0};  ///< among the GPU's threads
  std::vector<int> cpus;
  planner_type* planner{nullptr};         ///< --io planner
  cfile::io_executor* executor{nullptr};  ///< --io executor
  int set{0};                             ///< the thread's driver set of the executor's
  std::unique_ptr<rmm::cuda_stream> stream;
  cmem::memory_space* space{nullptr};
  std::unique_ptr<std::byte[]> host;  ///< --mode host: where the thread's tasks are read to
  std::size_t host_bytes{0};
};

struct runtime {
  cpu_layout cpus;
  std::unique_ptr<cmem::memory_reservation_manager> memory;
  cmem::fixed_size_host_memory_resource* host{nullptr};
  std::atomic<std::uint64_t> pressure{0};
  std::vector<std::unique_ptr<planner_type>> planners;
  std::unique_ptr<cfile::io_executor> executor;  ///< --io executor: in place of `planners`
  std::vector<worker_slot> workers;
  std::shared_ptr<rest::request_authorizer> authorizer;
  s3_location where;
};

[[nodiscard]] rest::config rest_config_of(options const& o)
{
  rest::config c;
  c.max_connections      = o.connections;
  c.queue_depth          = std::max<std::size_t>(1024, 2 * o.connections + 64);
  c.min_segment_bytes    = o.min_io;
  c.max_segment_bytes    = o.max_io;
  c.receive_buffer_bytes = o.receive_buffer;
  c.max_recv_iovecs      = o.recv_iovecs;
  c.recv_waitall         = o.recv_waitall;
  c.so_rcvbuf            = static_cast<int>(o.so_rcvbuf);
  c.min_mtu              = o.min_mtu;
  c.dns_max_addresses    = o.dns_max_addresses;
  c.dns_accumulate       = o.dns_accumulate;
  c.dns_ttl              = std::chrono::seconds{std::max(1, o.dns_ttl_ms / 1000)};
  c.conn_max_age         = std::chrono::seconds{o.conn_max_age_s};
  c.validate();
  return c;
}

void build_runtime(runtime& rt, options const& o, std::size_t expected_staging)
{
  cmem::topology_discovery discovery;
  if (!discovery.discover()) { throw std::runtime_error("topology discovery failed"); }
  std::vector<int> ids;
  for (int g = 0; g < o.n_gpu; ++g) {
    ids.push_back(g);
  }
  // Pools of 256 blocks; enough of them up front for the staging the drivers may hold.
  constexpr std::size_t pool_blocks = 256;
  auto const pool_bytes             = pool_blocks * o.host_block;
  auto const initial                = std::max<std::size_t>(
    1, (std::min(expected_staging, o.host_capacity) + pool_bytes - 1) / pool_bytes);
  cmem::reservation_manager_configurator builder;
  builder.set_gpu_ids(ids)
    .set_usage_limit_ratio_per_gpu(o.gpu_fraction)
    .use_numa_id_as_host_id()
    .set_per_numa_region_capacity(o.host_capacity)
    .set_host_pool_features(o.host_block, pool_blocks, initial);
  rt.memory =
    std::make_unique<cmem::memory_reservation_manager>(builder.build(discovery.get_topology()));
  auto hosts = rt.memory->get_memory_spaces_for_tier(cmem::Tier::HOST);
  if (hosts.empty()) { throw std::runtime_error("no HOST memory space"); }
  rt.host = hosts.front()->get_memory_resource_of<cmem::Tier::HOST>();
  if (rt.host == nullptr) { throw std::runtime_error("the HOST space has no fixed-size resource"); }

  auto const config        = rest_config_of(o);
  auto const nonirq        = rt.cpus.nonirq;
  std::size_t driver_index = 0;
  if (o.io == "executor") {
    // One node for the staging of every GPU, as the planners share one resource.
    cfile::io_executor_options eo;
    eo.nodes = {{0, rt.host, std::min(expected_staging, o.host_capacity)}};
    for (int g = 0; g < o.n_gpu; ++g) {
      eo.gpus.push_back({g, 0});
    }
    eo.object_chunk_bytes        = o.h2d_chunk;
    eo.object_staging_slots      = o.staging_slots;
    eo.object_staging_keep_bytes = o.staging_soft;
    eo.object_store.authorizer   = rt.authorizer;
    eo.object_store.config       = config;
    if (o.driver_cpus != "none") {
      eo.object_store.thread.cpus = cpu_set_of(o.driver_cpus, rt.cpus);
    }
    if (o.iowq_cpus != "inherit") {
      eo.object_store.thread.iowq_cpus = cpu_set_of(o.iowq_cpus, rt.cpus);
    }
    rt.executor = std::make_unique<cfile::io_executor>(std::move(eo));
    if (o.ticket_staging != 0) {
      rt.executor->staging().set_policy(cfile::store_kind::s3,
                                        [bytes = o.ticket_staging](cfile::staging_request const&) {
                                          return cfile::staging_size{bytes};
                                        });
    }
  }
  for (int g = 0; g < o.n_gpu; ++g) {
    auto* space = rt.memory->get_memory_space(cmem::Tier::GPU, g);
    if (space == nullptr) { throw std::runtime_error("no GPU space " + std::to_string(g)); }
    // cuDF allocations that do not go through the memory_resources it is given.
    std::ignore =
      rmm::mr::set_per_device_resource(rmm::cuda_device_id{g},
                                       ::cuda::mr::any_resource<::cuda::mr::device_accessible>{
                                         space_resource{space->get_default_allocator()}});

    auto const first = rt.planners.size();
    for (std::size_t r = 0; rt.executor == nullptr && r < o.readers_per_gpu; ++r, ++driver_index) {
      drv::rest_options ro;
      ro.authorizer  = rt.authorizer;
      ro.config      = config;
      ro.thread.name = "s3g" + std::to_string(g) + "r" + std::to_string(r);
      if (o.driver_cpus == "core") {
        ro.thread.cpus = {nonirq[nonirq.size() - 1 - driver_index % nonirq.size()]};
      } else if (o.driver_cpus != "none") {
        ro.thread.cpus = cpu_set_of(o.driver_cpus, rt.cpus);
      }
      if (o.iowq_cpus != "inherit") { ro.thread.iowq_cpus = cpu_set_of(o.iowq_cpus, rt.cpus); }
      drv::rest_planner_options po;
      po.device              = g;
      po.staging.slots       = o.staging_slots;
      po.staging.floor_bytes = o.staging_floor;
      po.staging.soft_bytes  = o.staging_soft;
      po.staging.max_bytes   = o.h2d_chunk;
      po.staging.pressure    = &rt.pressure;
      po.bridge_bytes        = o.bridge;
      po.trim_leases         = o.trim_leases;
      po.whole_runs          = o.whole_runs;
      po.copy_to_device      = o.mode != "io_host";
      rt.planners.push_back(std::make_unique<planner_type>(*rt.host, po, std::move(ro)));
    }
    auto const thread_set = cpu_set_of(o.thread_cpus, rt.cpus);
    for (std::size_t t = 0; t < o.n_threads; ++t) {
      worker_slot w;
      w.device   = g;
      w.gpu      = static_cast<std::size_t>(g);
      w.index    = t;
      w.space    = space;
      w.executor = rt.executor.get();
      w.set      = static_cast<int>(t % o.readers_per_gpu);
      if (rt.executor == nullptr) { w.planner = rt.planners[first + t % o.readers_per_gpu].get(); }
      if (o.thread_pin == "core" && !thread_set.empty()) {
        auto const k = static_cast<std::size_t>(g) * o.n_threads + t;
        w.cpus       = {thread_set[k % thread_set.size()]};
      } else {
        w.cpus = thread_set;
      }
      {
        rmm::cuda_set_device_raii const on{rmm::cuda_device_id{g}};
        w.stream = std::make_unique<rmm::cuda_stream>(rmm::cuda_stream::flags::non_blocking);
      }
      rt.workers.push_back(std::move(w));
    }
  }
}

//===----------------------------------------------------------------------===//
// One query run
//===----------------------------------------------------------------------===//

struct task_record {
  std::size_t task{0};
  int device{0};
  double start{0};   ///< since the query began
  double read{0};    ///< seconds until the futures were ready
  double decode{0};  ///< seconds of materialize + sync (io mode: the copies' sync)
  double end{0};
  std::uint64_t bytes{0};
  std::uint64_t rows{0};
  std::uint64_t out_bytes{0};
  std::string error;
};

constexpr std::size_t span_alignment = 256;

[[nodiscard]] std::size_t aligned(std::size_t bytes)
{
  return (bytes + span_alignment - 1) / span_alignment * span_alignment;
}

/// --mode host: the GETs of @p t into the thread's host buffer, through the driver alone.
void run_host_task(worker_slot& w,
                   scan_task const& t,
                   clock_type::time_point origin,
                   task_record& rec)
{
  std::size_t total = 0;
  for (auto const& r : t.ranges) {
    total += aligned(static_cast<std::size_t>(r.size()));
  }
  if (w.host_bytes < total) {
    w.host       = std::make_unique<std::byte[]>(total);  // zeroed: its pages are touched
    w.host_bytes = total;
  }
  std::vector<std::vector<drv::segment>> segments(t.slices.size());
  std::size_t at = 0;
  for (std::size_t i = 0; i < t.ranges.size(); ++i) {
    auto const size = static_cast<std::size_t>(t.ranges[i].size());
    if (size != 0) {
      segments[t.range_slice[i]].push_back(
        {static_cast<std::uint64_t>(t.ranges[i].offset()), size, w.host.get() + at});
    }
    at += aligned(size);
  }
  for (auto& list : segments) {  // as the planner does: neighbours in the file, one GET
    std::sort(list.begin(), list.end(), [](drv::segment const& a, drv::segment const& b) {
      return a.offset < b.offset;
    });
  }
  auto const t0 = clock_type::now();
  rec.start     = seconds_between(origin, t0);
  std::vector<cucascade::exec::semi_future<std::span<drv::segment>>> reads;
  for (std::size_t s = 0; s < t.slices.size(); ++s) {
    reads.push_back(w.planner->reader().enqueue({&t.slices[s].file->object, segments[s]}));
  }
  std::exception_ptr failed;
  for (auto& f : reads) {
    try {
      for (auto const& seg : std::move(f).get()) {
        rec.bytes += seg.size;
      }
    } catch (...) {
      if (!failed) { failed = std::current_exception(); }
    }
  }
  auto const t1 = clock_type::now();
  if (failed) { std::rethrow_exception(failed); }
  rec.read   = seconds_between(t0, t1);
  rec.decode = 0;
  rec.end    = seconds_between(origin, t1);
}

/// Read @p t and, with @p decode, materialize its columns.  With @p keep the decoded table is
/// handed over (written on the worker's stream, which is synchronized) instead of dropped.
void run_task(worker_slot& w,
              scan_task const& t,
              bool decode,
              clock_type::time_point origin,
              task_record& rec,
              std::unique_ptr<cudf::table>* keep = nullptr)
{
  auto const& stream = *w.stream;
  auto const mr      = w.space->get_default_allocator();

  std::vector<std::size_t> offsets(t.ranges.size());
  std::size_t total = 0;
  for (std::size_t i = 0; i < t.ranges.size(); ++i) {
    offsets[i] = total;
    total += aligned(static_cast<std::size_t>(t.ranges[i].size()));
  }
  std::optional<rmm::device_buffer> buffer;
  buffer.emplace(
    std::max<std::size_t>(total, 1), ::cuda::stream_ref{cudaStream_t{stream.value()}}, mr);
  auto* const base = static_cast<std::uint8_t*>(buffer->data());

  std::vector<std::vector<drv::segment>> segments(t.slices.size());
  std::vector<cudf::device_span<std::uint8_t const>> spans;
  spans.reserve(t.ranges.size());
  for (std::size_t i = 0; i < t.ranges.size(); ++i) {
    auto const size = static_cast<std::size_t>(t.ranges[i].size());
    spans.emplace_back(base + offsets[i], size);
    if (size != 0) {
      segments[t.range_slice[i]].push_back(
        {static_cast<std::uint64_t>(t.ranges[i].offset()), size, base + offsets[i]});
    }
  }
  // The readers outside the timing: they only hold metadata.
  std::optional<hs::hybrid_scan_reader> single;
  std::optional<hs::hybrid_scan_multifile> multi;
  std::vector<pq::FileMetaData> metas;
  std::vector<std::vector<cudf::size_type>> groups;
  if (decode) {
    if (t.slices.size() == 1) {
      single.emplace(*t.slices.front().file->meta, *t.options);
    } else {
      for (auto const& s : t.slices) {
        metas.push_back(*s.file->meta);
        groups.push_back(s.row_groups);
      }
      multi.emplace(cudf::host_span<pq::FileMetaData const>(metas.data(), metas.size()),
                    *t.options);
    }
  }

  // What the scan knows of its files before it reads them.
  std::vector<cfile::file_identity> identities;
  if (w.executor != nullptr) {
    for (auto const& s : t.slices) {
      auto const& object = s.file->object;
      cfile::file_identity known{"s3://" + object.bucket + "/" + object.key, {}};
      known.id.size = object.size;
      if (drv::strong_etag(object.etag)) {
        known.id.kind    = cucascade::io::identity_kind::object_tag;
        known.id.version = object.etag;
      }
      identities.push_back(std::move(known));
    }
  }

  auto const t0 = clock_type::now();
  rec.start     = seconds_between(origin, t0);
  // Through the executor: the task's ticket, its context, and its files by their identities.
  std::unique_ptr<cfile::io_context> context;
  if (w.executor != nullptr) {
    context = w.executor->acquire_io_context(
      w.executor->acquire_ticket(cfile::io_capabilities::DEVICE,
                                 cfile::io_intent::IN,
                                 cfile::io_priority::TASK,
                                 total,
                                 t.ranges.size(),
                                 cfile::placement{.gpu = w.device, .kind = cfile::store_kind::s3}));
  }
  std::vector<cucascade::exec::semi_future<std::size_t>> reads;
  reads.reserve(t.slices.size());
  for (std::size_t s = 0; s < t.slices.size(); ++s) {
    reads.push_back(
      context
        ? context->device_readv_async(context->open(identities[s]), segments[s], stream.value())
        : w.planner->device_readv_async(t.slices[s].file->object, segments[s], stream.value()));
  }
  std::exception_ptr failed;
  for (auto& f : reads) {
    try {
      rec.bytes += std::move(f).get();
    } catch (...) {
      if (!failed) { failed = std::current_exception(); }
    }
  }
  context.reset();  // the copies are queued: the ticket's staging is another task's
  auto const t1 = clock_type::now();
  if (failed) { std::rethrow_exception(failed); }

  cudf::io::table_with_metadata out;
  if (decode) {
#if CUCASCADE_CUDF_MEMORY_RESOURCES
    cudf::memory_resources resources{mr, mr};
#else
    rmm::device_async_resource_ref resources = mr;
#endif
    if (single) {
      out = single->materialize_all_columns(
        t.slices.front().row_groups,
        std::span<cudf::device_span<std::uint8_t const> const>(spans.data(), spans.size()),
        *t.options,
        ::cuda::stream_ref{cudaStream_t{stream.value()}},
        resources);
    } else {
      out = multi->materialize_all_columns(
        cudf::host_span<std::vector<cudf::size_type> const>(groups.data(), groups.size()),
        cudf::host_span<cudf::device_span<std::uint8_t const> const>(spans.data(), spans.size()),
        *t.options,
        ::cuda::stream_ref{cudaStream_t{stream.value()}},
        resources);
    }
  }
  stream.synchronize();
  auto const t2 = clock_type::now();
  rec.read      = seconds_between(t0, t1);
  rec.decode    = seconds_between(t1, t2);
  rec.end       = seconds_between(origin, t2);
  if (out.tbl) {
    rec.rows      = static_cast<std::uint64_t>(out.tbl->num_rows());
    rec.out_bytes = static_cast<std::uint64_t>(out.tbl->alloc_size());
  }
  if (keep != nullptr) {
    *keep = std::move(out.tbl);
  } else {
    out.tbl.reset();
  }
  buffer.reset();
  stream.synchronize();
}

[[nodiscard]] double percentile(std::vector<double> v, double p)
{
  if (v.empty()) { return 0; }
  std::sort(v.begin(), v.end());
  auto const at = static_cast<std::size_t>(std::llround(p * static_cast<double>(v.size() - 1)));
  return v[std::min(at, v.size() - 1)];
}

struct run_result {
  int query{0};
  int iteration{0};
  bool warmup{false};
  std::size_t tasks{0};
  std::size_t errors{0};
  std::string first_error;
  double wall{0};
  std::uint64_t bytes{0};
  std::uint64_t uncompressed{0};
  std::uint64_t rows{0};
  std::uint64_t out_bytes{0};
  std::uint64_t nic_bytes{0};
  double steady_gib_s{0};  ///< NIC, between 10% and 90% of the bytes
  double peak_gib_s{0};    ///< NIC, best 1 s window
  std::uint64_t staging_peak{0};
  std::uint64_t staging_start{0};
  std::uint64_t gpu_peak{0};    ///< most allocated in one GPU space
  std::uint64_t leased_max{0};  ///< staging out in leases at once: the most of one driver,
  std::uint64_t leased_sum{0};  ///< and the drivers' peaks summed
  double read_p50{0}, read_p90{0}, read_max{0}, decode_p50{0}, decode_p90{0};
  double busy_threads{0};  ///< mean tasks in flight
  cpu_usage cpu_irq, cpu_other, cpu_all;
  std::map<std::string, std::uint64_t> ena;  ///< allowance counters' growth
  drv::rest_driver_stats drivers;            ///< summed over the drivers: growth in the run
  std::vector<task_record> records;
};

[[nodiscard]] run_result run_query(
  query_plan const& plan, runtime& rt, options const& o, int iteration, bool warmup)
{
  run_result res;
  res.query     = plan.query;
  res.iteration = iteration;
  res.warmup    = warmup;
  res.tasks     = plan.tasks.size();
  res.records.resize(plan.tasks.size());
  bool const decode = o.mode == "decode";

  std::vector<cmem::reservation_aware_resource_adaptor const*> gpus;
  for (int g = 0; g < o.n_gpu; ++g) {
    gpus.push_back(
      rt.memory->get_memory_space(cmem::Tier::GPU, g)->get_memory_resource_of<cmem::Tier::GPU>());
  }
  sampler monitor(rt.cpus.interface, rt.host, gpus);
  auto driver_stats = [&] {
    drv::rest_driver_stats sum;
    for (auto const& p : rt.planners) {
      auto const s = p->reader().stats();
      sum.gets += s.gets;
      sum.get_bytes += s.get_bytes;
      sum.get_ns += s.get_ns;
      sum.attempts += s.attempts;
      sum.retries += s.retries;
      sum.throttled += s.throttled;
      sum.connects += s.connects;
      sum.ktls_sessions += s.ktls_sessions;
      sum.userspace_tls_sessions += s.userspace_tls_sessions;
      sum.mtu_rejects += s.mtu_rejects;
      sum.timeouts += s.timeouts;
      sum.errors += s.errors;
      sum.mss_min = sum.mss_min == 0 ? s.mss_min : std::min(sum.mss_min, s.mss_min);
      sum.mss_max = std::max(sum.mss_max, s.mss_max);
    }
    return sum;
  };
  auto const drivers_before = driver_stats();
  for (auto& p : rt.planners) {
    std::ignore = p->take_staging_peak();
  }
  auto const ena_before = ethtool_stats(rt.cpus.interface);
  auto const cpu_before = read_cpu_times();
  auto const origin     = clock_type::now();
  monitor.start(origin);

  std::atomic<std::size_t> next{0};
  std::vector<std::thread> threads;
  for (auto& w : rt.workers) {
    threads.emplace_back([&, slot = &w] {
      pin_current_thread(slot->cpus);
      std::ignore = cudaSetDevice(slot->device);
      if (slot->executor != nullptr) {
        cfile::io_executor::register_thread(slot->device, slot->set);
      }
      for (;;) {
        auto const i = next.fetch_add(1);
        if (i >= plan.tasks.size()) { return; }
        auto& rec  = res.records[i];
        rec.task   = i;
        rec.device = slot->device;
        try {
          if (o.mode == "host") {
            run_host_task(*slot, plan.tasks[i], origin, rec);
          } else {
            run_task(*slot, plan.tasks[i], decode, origin, rec);
          }
        } catch (std::exception const& e) {
          rec.error = e.what();
          rec.end   = seconds_between(origin, clock_type::now());
        }
      }
    });
  }
  for (auto& t : threads) {
    t.join();
  }
  auto const done      = clock_type::now();
  auto samples         = monitor.stop();
  auto const cpu_after = read_cpu_times();
  auto const ena_after = ethtool_stats(rt.cpus.interface);
  std::this_thread::sleep_for(std::chrono::milliseconds{20});  // the drivers publish as they idle
  auto const drivers_after = driver_stats();
  for (auto& p : rt.planners) {
    auto const peak = p->take_staging_peak().first;
    res.leased_max  = std::max<std::uint64_t>(res.leased_max, peak);
    res.leased_sum += peak;
  }
  res.drivers               = drivers_after;
  res.drivers.gets          = drivers_after.gets - drivers_before.gets;
  res.drivers.get_bytes     = drivers_after.get_bytes - drivers_before.get_bytes;
  res.drivers.get_ns        = drivers_after.get_ns - drivers_before.get_ns;
  res.drivers.attempts      = drivers_after.attempts - drivers_before.attempts;
  res.drivers.retries       = drivers_after.retries - drivers_before.retries;
  res.drivers.throttled     = drivers_after.throttled - drivers_before.throttled;
  res.drivers.connects      = drivers_after.connects - drivers_before.connects;
  res.drivers.ktls_sessions = drivers_after.ktls_sessions - drivers_before.ktls_sessions;
  res.drivers.userspace_tls_sessions =
    drivers_after.userspace_tls_sessions - drivers_before.userspace_tls_sessions;
  res.drivers.mtu_rejects = drivers_after.mtu_rejects - drivers_before.mtu_rejects;
  res.drivers.timeouts    = drivers_after.timeouts - drivers_before.timeouts;
  res.drivers.errors      = drivers_after.errors - drivers_before.errors;

  res.wall = seconds_between(origin, done);
  std::vector<double> reads, decodes;
  double busy = 0;
  for (std::size_t i = 0; i < res.records.size(); ++i) {
    auto const& r = res.records[i];
    if (!r.error.empty()) {
      if (res.errors++ == 0) { res.first_error = r.error; }
      continue;
    }
    res.bytes += r.bytes;
    res.uncompressed += plan.tasks[i].uncompressed;
    res.rows += r.rows;
    res.out_bytes += r.out_bytes;
    reads.push_back(r.read);
    decodes.push_back(r.decode);
    busy += r.end - r.start;
  }
  res.busy_threads = res.wall > 0 ? busy / res.wall : 0;
  res.read_p50     = percentile(reads, 0.5);
  res.read_p90     = percentile(reads, 0.9);
  res.read_max     = percentile(reads, 1.0);
  res.decode_p50   = percentile(decodes, 0.5);
  res.decode_p90   = percentile(decodes, 0.9);

  if (!samples.empty()) {
    auto const rx0    = samples.front().rx;
    auto const rx1    = samples.back().rx;
    res.nic_bytes     = rx1 - rx0;
    res.staging_start = samples.front().staging;
    for (auto const& s : samples) {
      res.staging_peak = std::max(res.staging_peak, s.staging);
      res.gpu_peak     = std::max(res.gpu_peak, s.gpu);
    }
    auto const total = static_cast<double>(res.nic_bytes);
    double t10       = -1;
    double t90       = -1;
    for (auto const& s : samples) {
      auto const got = static_cast<double>(s.rx - rx0);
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
      auto const rate =
        to_gib(static_cast<double>(samples[j].rx - samples[i].rx)) / (samples[j].t - samples[i].t);
      res.peak_gib_s = std::max(res.peak_gib_s, rate);
    }
  }
  res.cpu_irq   = usage_of(cpu_before, cpu_after, rt.cpus.irq_core);
  res.cpu_other = usage_of(cpu_before, cpu_after, rt.cpus.nonirq);
  res.cpu_all   = usage_of(cpu_before, cpu_after, rt.cpus.online);
  for (auto const& [name, after] : ena_after) {
    if (name.find("allowance_exceeded") == std::string::npos) { continue; }
    auto const it     = ena_before.find(name);
    auto const before = it == ena_before.end() ? 0 : it->second;
    if (after > before) { res.ena[name] = after - before; }
  }
  return res;
}

void print_result(run_result const& r, std::size_t drivers)
{
  auto const gibs = r.wall > 0 ? to_gib(r.bytes) / r.wall : 0;
  auto const nic  = r.wall > 0 ? to_gib(r.nic_bytes) / r.wall : 0;
  std::cout << std::fixed << std::setprecision(2) << "q" << r.query << (r.warmup ? " warmup" : "")
            << " #" << r.iteration << ": " << r.tasks << " tasks, " << format_bytes(r.bytes)
            << " in " << r.wall << " s = " << gibs << " GiB/s (nic " << nic << ", steady "
            << r.steady_gib_s << ", peak1s " << r.peak_gib_s << ")\n"
            << "    task read p50/p90/max " << r.read_p50 << "/" << r.read_p90 << "/" << r.read_max
            << " s, decode p50/p90 " << r.decode_p50 << "/" << r.decode_p90
            << " s, tasks in flight " << std::setprecision(1) << r.busy_threads << "\n"
            << "    staging leased: max " << format_bytes(r.leased_max) << "/driver, sum of peaks "
            << format_bytes(r.leased_sum) << "; held peak " << format_bytes(r.staging_peak) << " ("
            << format_bytes(drivers != 0 ? r.staging_peak / drivers : 0) << "/driver), GPU peak "
            << format_bytes(r.gpu_peak) << ", out " << format_bytes(r.out_bytes) << ", " << r.rows
            << " rows\n    cpu: irq " << r.cpu_irq.busy << " busy (" << r.cpu_irq.softirq
            << " softirq) of " << r.cpu_irq.cpus << ", other " << r.cpu_other.busy << " ("
            << r.cpu_other.system << " sys, " << r.cpu_other.softirq << " softirq) of "
            << r.cpu_other.cpus << "\n";
  auto const& d    = r.drivers;
  auto const get_s = static_cast<double>(d.get_ns) * 1e-9;
  std::cout << "    GETs " << d.gets << " (mean "
            << format_bytes(d.gets != 0 ? d.get_bytes / d.gets : 0) << ", " << std::setprecision(0)
            << (d.gets != 0 ? 1e3 * get_s / static_cast<double>(d.gets) : 0) << " ms, "
            << (r.wall > 0 ? get_s / r.wall : 0) << " in flight, " << std::setprecision(1)
            << (get_s > 0 ? static_cast<double>(d.get_bytes) / get_s / static_cast<double>(MiB) : 0)
            << " MiB/s each), retries " << d.retries << " (" << d.throttled
            << " throttled), connects " << d.connects << ", mtu rejects " << d.mtu_rejects
            << ", user-space TLS " << d.userspace_tls_sessions << ", timeouts " << d.timeouts
            << "\n";
  if (!r.ena.empty()) {
    std::cout << "    ENA:";
    for (auto const& [k, v] : r.ena) {
      std::cout << " " << k << "+" << v;
    }
    std::cout << "\n";
  }
  if (r.errors != 0) {
    std::cout << "    " << r.errors << " tasks failed; first: " << r.first_error << "\n";
  }
  std::cout << std::flush;
}

void write_cpu(json_writer& w, std::string_view name, cpu_usage const& u)
{
  w.key(name)
    .begin_object()
    .field("busy", u.busy)
    .field("softirq", u.softirq)
    .field("system", u.system)
    .field("user", u.user)
    .field("cpus", u.cpus)
    .end_object();
}

void write_json(options const& o,
                runtime const& rt,
                std::vector<query_plan> const& plans,
                std::vector<run_result> const& results)
{
  if (o.json.empty()) { return; }
  json_writer w;
  w.begin_object();
  w.field("label", o.label);
  w.key("args").begin_object();
  for (auto const& [k, v] : o.given) {
    w.field(k, v);
  }
  w.end_object();
  w.key("config")
    .begin_object()
    .field("dataset", o.dataset)
    .field("n_gpu", o.n_gpu)
    .field("n_threads", o.n_threads)
    .field("readers_per_gpu", o.readers_per_gpu)
    .field("io", o.io)
    .field("ticket_staging", o.ticket_staging)
    .field("connections", o.connections)
    .field("min_io", o.min_io)
    .field("max_io", o.max_io)
    .field("h2d_chunk", o.h2d_chunk)
    .field("staging_slots", o.staging_slots == 0 ? o.connections : o.staging_slots)
    .field("staging_floor", o.staging_floor)
    .field("staging_soft", o.staging_soft)
    .field("bridge", o.bridge)
    .field("trim_leases", o.trim_leases)
    .field("whole_runs", o.whole_runs)
    .field("host_block", o.host_block)
    .field("batch_size", o.batch_size)
    .field("mode", o.mode)
    .field("thread_cpus", o.thread_cpus)
    .field("thread_pin", o.thread_pin)
    .field("driver_cpus", o.driver_cpus)
    .field("iowq_cpus", o.iowq_cpus)
    .field("min_mtu", o.min_mtu)
    .field("receive_buffer", o.receive_buffer)
    .field("recv_iovecs", o.recv_iovecs)
    .field("recv_waitall", o.recv_waitall)
    .field("so_rcvbuf", o.so_rcvbuf)
    .field("dns_max_addresses", o.dns_max_addresses)
    .field("dns_accumulate", o.dns_accumulate)
    .field("dns_ttl_ms", o.dns_ttl_ms)
    .field("dns_spread_ms", o.dns_spread_ms)
    .field("conn_max_age_s", o.conn_max_age_s)
    .field("cuda_sync", o.cuda_sync)
    .field("drivers", rt.planners.size())
    .field("irq_cpus", cmem::format_cpu_list(rt.cpus.irq))
    .field("nonirq_cpus", cmem::format_cpu_list(rt.cpus.nonirq))
    .end_object();
  w.key("plans").begin_array();
  for (auto const& p : plans) {
    w.begin_object()
      .field("query", p.query)
      .field("tasks", p.tasks.size())
      .field("compressed", p.compressed)
      .field("uncompressed", p.uncompressed)
      .field("table_bytes", p.table_bytes)
      .field("ranges", p.ranges)
      .field("runs", p.runs)
      .end_object();
  }
  w.end_array();
  w.key("runs").begin_array();
  for (auto const& r : results) {
    w.begin_object()
      .field("query", r.query)
      .field("iteration", r.iteration)
      .field("warmup", r.warmup)
      .field("tasks", r.tasks)
      .field("errors", r.errors)
      .field("first_error", r.first_error)
      .field("wall_s", r.wall)
      .field("bytes", r.bytes)
      .field("uncompressed", r.uncompressed)
      .field("rows", r.rows)
      .field("out_bytes", r.out_bytes)
      .field("nic_bytes", r.nic_bytes)
      .field("gib_s", r.wall > 0 ? to_gib(r.bytes) / r.wall : 0.0)
      .field("nic_gib_s", r.wall > 0 ? to_gib(r.nic_bytes) / r.wall : 0.0)
      .field("steady_gib_s", r.steady_gib_s)
      .field("peak_gib_s", r.peak_gib_s)
      .field("staging_peak", r.staging_peak)
      .field("staging_start", r.staging_start)
      .field("gpu_peak", r.gpu_peak)
      .field("leased_max", r.leased_max)
      .field("leased_sum", r.leased_sum)
      .field("read_p50", r.read_p50)
      .field("read_p90", r.read_p90)
      .field("read_max", r.read_max)
      .field("decode_p50", r.decode_p50)
      .field("decode_p90", r.decode_p90)
      .field("tasks_in_flight", r.busy_threads);
    write_cpu(w, "cpu_irq", r.cpu_irq);
    write_cpu(w, "cpu_other", r.cpu_other);
    write_cpu(w, "cpu_all", r.cpu_all);
    w.key("drivers")
      .begin_object()
      .field("gets", r.drivers.gets)
      .field("get_bytes", r.drivers.get_bytes)
      .field("get_s", static_cast<double>(r.drivers.get_ns) * 1e-9)
      .field("attempts", r.drivers.attempts)
      .field("retries", r.drivers.retries)
      .field("throttled", r.drivers.throttled)
      .field("connects", r.drivers.connects)
      .field("mtu_rejects", r.drivers.mtu_rejects)
      .field("userspace_tls", r.drivers.userspace_tls_sessions)
      .field("timeouts", r.drivers.timeouts)
      .field("errors", r.drivers.errors)
      .end_object();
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

}  // namespace tpch_s3
