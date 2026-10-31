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

#include "io/rest/errc.hpp"
#include "io/rest/reactor_placement.hpp"
#include "io/rest/s3/multipart.hpp"
#include "io/rest/shared_services.hpp"
#include "io/rest/write/upload.hpp"

#include <cucascade/exec/thread_util.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/rest/rest_ioctx.hpp>
#include <cucascade/io/uri_parser.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/net_topology.hpp>
#include <cucascade/memory/topology_discovery.hpp>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace cucascade::io::rest {

// Lets the context be destroyed on one of its reactors' workers (see ~templated_ioctx).
static_assert(reactor_reports_worker_thread<rest_reactor>);

namespace {

/// Plan per-GPU socket bindings and use the chosen NIC's own IRQ CPUs for reactor placement.
/// Auto-sizing assigns at least one reactor per GPU, then fills each used NIC's IRQ-based target
/// with additional reactors for the GPUs already assigned to it.
detail::pool_placement plan_routed_pool(bool automatic,
                                        config const& cfg,
                                        std::vector<reactor_affinity> affinities,
                                        std::vector<memory::routed_nic> nics)
{
  detail::pool_placement out;
  out.affinities   = std::move(affinities);
  out.routed_nics  = std::move(nics);
  auto const& gpus = memory::process_topology().gpus;
  std::map<int, std::vector<std::string>> bridges_by_device;
  for (auto const& gpu : gpus) {
    bridges_by_device.emplace(static_cast<int>(gpu.id), memory::pci_bridge_path(gpu.pci_bus_id));
  }

  std::vector<std::size_t> assigned(out.routed_nics.size());
  std::vector<std::vector<reactor_affinity>> gpus_by_nic(out.routed_nics.size());
  out.nic_indices.reserve(out.affinities.size());
  for (auto const& affinity : out.affinities) {
    auto const i =
      memory::choose_routed_nic(
        out.routed_nics, affinity.numa_node, bridges_by_device[affinity.device], assigned)
        .value();
    out.nic_indices.push_back(i);
    ++assigned[i];
    gpus_by_nic[i].push_back(affinity);
  }

  std::vector<rest_pool_plan> nic_plans(out.routed_nics.size());
  out.plan.configured = !automatic;
  out.plan.reason     = "topology NIC bindings:";
  for (std::size_t i = 0; i < assigned.size(); ++i) {
    if (assigned[i] == 0) { continue; }
    auto const& nic = out.routed_nics[i].topology;
    auto& plan      = nic_plans[i];
    // Ask for the IRQ-based target even for an explicit count: this gives the list of usable
    // IRQ CPUs exactly once. Explicit counts still produce exactly the requested reactors.
    plan = plan_rest_pool(0, cfg.pin_to_irq_cpus, nic);
    if (automatic) {
      out.plan.from_irqs |= plan.from_irqs;
      auto const& mapped = gpus_by_nic[i];
      for (std::size_t k = assigned[i]; k < plan.n_reactors; ++k) {
        out.affinities.push_back(mapped[k % mapped.size()]);
        out.nic_indices.push_back(i);
      }
      assigned[i] = std::max(assigned[i], plan.n_reactors);
    }
    out.plan.reason += " " + nic.interface + "=" + std::to_string(assigned[i]);
  }

  out.plan.n_reactors = out.affinities.size();
  out.plan.pin_cpus.resize(out.affinities.size(), -1);
  std::vector<std::size_t> next_irq(out.routed_nics.size());
  for (std::size_t j = 0; j < out.affinities.size(); ++j) {
    auto const i     = out.nic_indices[j];
    auto const& cpus = nic_plans[i].pin_cpus;
    bool const explicit_mask =
      !cfg.workers.empty() && !cfg.workers[j % cfg.workers.size()].cpus.empty();
    auto const gpu_node = out.affinities[j].numa_node;
    auto const& nic     = out.routed_nics[i].topology;
    if (!cpus.empty() && !explicit_mask && (gpu_node < 0 || gpu_node == nic.numa_node)) {
      auto const cpu = cpus[next_irq[i]++ % cpus.size()];
      if (gpu_node < 0 || std::ranges::find(nic.node_cpus, cpu) != nic.node_cpus.end()) {
        out.plan.pin_cpus[j] = cpu;
      }
    }
  }
  if (std::ranges::all_of(out.plan.pin_cpus, [](int cpu) { return cpu < 0; })) {
    out.plan.pin_cpus.clear();
  }
  return out;
}

/// Size the pool (rest_n_reactors 0 = auto from the egress NIC's IRQ steering) and compute the
/// placement every reactor applies to its own thread before it creates its ring.  Also checks
/// the dispatch fan-out against the reactor count.
/// The egress NIC (rest.interface, else the default route's) and the pool plan for it, from the
/// calling thread's affinity.  Shared by rest_ioctx and planned_reactor_cpus so both see the
/// same placement.
detail::pool_placement discover_and_plan(std::size_t n_reactors, config const& cfg)
{
  auto affinities = plan_reactor_affinities(std::max<std::size_t>(1, n_reactors), cfg.devices);
  if (cfg.topology_nic_binding && cfg.interface.empty() &&
      std::ranges::any_of(affinities, [](auto const& affinity) { return affinity.device >= 0; })) {
    auto nics = memory::discover_routed_nics();
    if (!nics.empty()) {
      return plan_routed_pool(n_reactors == 0, cfg, std::move(affinities), std::move(nics));
    }
    CUCASCADE_LOG_WARN("rest: no usable PCI NICs for topology binding; using normal routing");
  }
  std::optional<memory::nic_topology> nic;
  try {
    if (auto const iface = memory::select_egress_interface(cfg.interface); iface.has_value()) {
      nic = memory::discover_nic(*iface);
    }
  } catch (...) {
    nic.reset();  // no NIC information: the default count, unpinned
  }
  auto plan = plan_rest_pool(n_reactors == 0 ? 0 : affinities.size(), cfg.pin_to_irq_cpus, nic);
  // Automatic sizing is a pool-wide NIC target, with at least one worker per GPU.
  auto const initial_size = affinities.size();
  affinities.reserve(std::max(initial_size, plan.n_reactors));
  for (std::size_t i = initial_size; i < plan.n_reactors; ++i) {
    affinities.push_back(affinities[i % initial_size]);
  }
  if (!plan.pin_cpus.empty()) {
    // An IRQ pin wins only inside the GPU's local CPU mask. Other workers keep
    // their NUMA mask. Explicit profiles supersede IRQ pinning.  The IRQ CPUs are dealt
    // round-robin over the reactors that do pin, so reactors of a GPU on another node do not
    // consume a slot and leave some steered IRQ CPUs without a reactor.
    auto const irq_cpus = plan.pin_cpus;
    plan.pin_cpus.resize(affinities.size());
    std::size_t next_irq = 0;
    for (std::size_t i = 0; i < affinities.size(); ++i) {
      auto const local = memory::cpus_of_numa_node(affinities[i].numa_node);
      auto const cpu   = irq_cpus[next_irq % irq_cpus.size()];
      bool const explicit_mask =
        !cfg.workers.empty() && !cfg.workers[i % cfg.workers.size()].cpus.empty();
      bool const local_irq =
        local.empty() || std::find(local.begin(), local.end(), cpu) != local.end();
      bool const pin   = !explicit_mask && local_irq;
      plan.pin_cpus[i] = pin ? cpu : -1;
      if (pin) { ++next_irq; }
    }
    if (std::ranges::all_of(plan.pin_cpus, [](int cpu) { return cpu < 0; })) {
      plan.pin_cpus.clear();
    }
  }
  plan.n_reactors = affinities.size();
  return {std::move(plan), std::move(nic), std::move(affinities)};
}

std::shared_ptr<detail::pool_placement const> plan_pool(
  std::size_t n_reactors, std::shared_ptr<rest_reactor::reactor_context> const& ctx)
{
  if (!ctx) { throw std::invalid_argument("rest_ioctx: reactor_context must be non-null"); }
  auto const& cfg = ctx->cfg();
  cfg.validate();
  auto placement = discover_and_plan(n_reactors, cfg);
  if (n_reactors > 0 && cfg.fan_out > placement.plan.n_reactors &&
      cfg.fan_out != config{}.fan_out) {
    throw std::invalid_argument("rest_ioctx: rest.fan_out (" + std::to_string(cfg.fan_out) +
                                ") exceeds the reactor count (" +
                                std::to_string(placement.plan.n_reactors) + ")");
  }
  return std::make_shared<detail::pool_placement const>(std::move(placement));
}

}  // namespace

rest_ioctx::rest_ioctx(std::size_t n_reactors, std::shared_ptr<rest_reactor::reactor_context> ctx)
  : rest_ioctx(plan_pool(n_reactors, ctx), ctx)
{
}

std::vector<int> planned_reactor_cpus(std::size_t n_reactors, config const& cfg)
{
  auto cpus = discover_and_plan(n_reactors, cfg).plan.pin_cpus;
  std::erase(cpus, -1);
  std::sort(cpus.begin(), cpus.end());
  cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
  return cpus;
}

std::vector<int> planned_nic_irq_cpus(std::size_t n_reactors, config const& cfg)
{
  auto const placement = discover_and_plan(n_reactors, cfg);
  auto const allowed   = cucascade::exec::thread_util::get_current_thread_affinity();
  std::vector<int> cpus;
  auto const add = [&](memory::nic_topology const& nic) {
    // Unsteered IRQs land on (nearly) every CPU of the node: nothing can be kept off them.
    if (!nic.irqs_steered()) { return; }
    for (int const cpu : nic.irq_cpus) {
      if (std::find(allowed.begin(), allowed.end(), cpu) != allowed.end()) { cpus.push_back(cpu); }
    }
  };
  if (!placement.routed_nics.empty()) {
    std::vector<bool> used(placement.routed_nics.size());
    for (auto const i : placement.nic_indices) {
      if (i < used.size()) { used[i] = true; }
    }
    for (std::size_t i = 0; i < used.size(); ++i) {
      if (used[i]) { add(placement.routed_nics[i].topology); }
    }
  } else if (placement.nic.has_value()) {
    add(*placement.nic);
  }
  std::sort(cpus.begin(), cpus.end());
  cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
  return cpus;
}

rest_ioctx::rest_ioctx(std::shared_ptr<detail::pool_placement const> placement,
                       std::shared_ptr<rest_reactor::reactor_context> ctx)
  : templated_ioctx<rest_reactor>(placement->plan.n_reactors,
                                  [ctx = std::move(ctx), placement, i = std::size_t{0}]() mutable {
                                    auto const index = i++;
                                    return std::make_unique<rest_reactor>(
                                      ctx, "rest-" + std::to_string(index), index, placement);
                                  }),
    _placement(std::move(placement)),
    _lister(
      [this](std::string_view bucket, std::string_view prefix, std::string_view canonical_query) {
        if (_reactors.empty()) {
          throw std::runtime_error("rest_ioctx::list_objects: no reactors");
        }
        return control_reactor().list_page(bucket, prefix, canonical_query);
      },
      _reactors.empty() ? s3::default_max_scanned_objects
                        : _reactors.front()->get_config().list_max_scanned,
      _reactors.empty() ? s3::default_max_list_objects
                        : _reactors.front()->get_config().list_max_matches,
      "rest_ioctx::list_objects")
{
  {
    std::vector<rest_reactor*> pool;
    pool.reserve(_reactors.size());
    for (auto const& reactor : _reactors) {
      pool.push_back(reactor.get());
    }
    _abort_sink = std::make_shared<detail::abort_sink>(std::move(pool));
  }
  // An auto-sized pool may be smaller than the configured fan-out: dispatch spans all of it.
  _config.fan_out =
    std::clamp<std::size_t>(_config.fan_out, 1, std::max<std::size_t>(1, _reactors.size()));
  // Created once here and never reassigned: payload leases capture it by
  // shared_ptr (so they may outlive this ioctx) and the stash gauges read it
  // without the coordination mutex.
  if (std::size_t const inflight = footer_resolve_inflight_cap(); inflight > 0) {
    auto const& cfg   = _reactors.front()->get_config();
    std::size_t bytes = cfg.footer_resolve_stash_budget;
    if (bytes == config::footer_resolve_auto) { bytes = 2 * inflight * cfg.footer_probe_bytes; }
    _footer_budget = std::make_shared<exec::admission_control>(std::max<std::size_t>(bytes, 1));
  }
}

rest_reactor& rest_ioctx::control_reactor()
{
  if (_reactors.empty()) { throw std::runtime_error("rest_ioctx: no reactors"); }
  // The least-backlogged reactor, ties rotated: control-plane calls (HEAD, footer probe, LIST,
  // footer batches) spread over the pool instead of all landing on reactor 0.
  auto const count = _reactors.size();
  auto const start = _control_next.fetch_add(1, std::memory_order_relaxed) % count;
  std::size_t best = start;
  for (std::size_t d = 1; d < count; ++d) {
    auto const i = (start + d) % count;
    if (_reactors[i]->queued_bytes() < _reactors[best]->queued_bytes()) { best = i; }
  }
  return *_reactors[best];
}

transport_stats rest_ioctx::stats() const noexcept
{
  transport_stats total;
  for (auto const& reactor : _reactors) {
    if (reactor) { total.merge(reactor->stats()); }
  }
  return total;
}

std::size_t rest_ioctx::footer_stash_reserved_bytes() const noexcept
{
  return _footer_budget ? _footer_budget->reserved() : 0;
}

std::size_t rest_ioctx::footer_stash_reserved_peak_bytes() const noexcept
{
  return _footer_budget ? _footer_budget->peak_reserved() : 0;
}

std::size_t rest_ioctx::footer_resolve_inflight_cap() const
{
  if (_reactors.empty()) { return 0; }
  auto const& cfg = _reactors.front()->get_config();
  // A batch runs on one reactor's connections: the automatic cap is that reactor's
  // max_connections (more would only queue in its intake while holding stash budget).  An
  // explicit cap is honoured as given.
  if (cfg.footer_resolve_max_inflight == config::footer_resolve_auto) {
    return std::max<std::size_t>(1, cfg.max_connections);
  }
  return cfg.footer_resolve_max_inflight;
}

void rest_ioctx::resolve_footer_objects(std::span<std::string const> paths,
                                        std::function<void(footer_resolve_result)> const& on_result,
                                        std::stop_token stop)
{
  if (paths.empty()) {
    throw std::invalid_argument("rest_ioctx::resolve_footer_objects: empty batch");
  }
  if (_reactors.empty()) {
    throw std::runtime_error("rest_ioctx::resolve_footer_objects: no reactors");
  }
  std::size_t const max_inflight = footer_resolve_inflight_cap();
  if (max_inflight == 0 || !_footer_budget) {
    throw std::invalid_argument(
      "rest_ioctx::resolve_footer_objects: disabled (footer_resolve_max_inflight == 0)");
  }
  if (_footer_budget->budget() < _reactors.front()->get_config().footer_probe_bytes) {
    // A budget below one probe window cannot admit any entry without
    // over-committing past the cap, so it cannot be honored as a hard cap.
    throw std::invalid_argument(
      "rest_ioctx::resolve_footer_objects: footer_resolve_stash_budget smaller than "
      "footer_probe_bytes");
  }

  // Parse up front; a bad scheme is a per-entry error (isolation), not a
  // batch error.  Every path is copied here, once (into `valid_paths` or its parse error), and
  // the cancellation error is built once: a cancel sweep then delivers each entry by moving,
  // without allocating, so it completes even while allocation keeps failing.
  struct parse_error {
    std::size_t index;
    std::string path;
    std::exception_ptr error;
  };
  std::vector<std::string> valid_paths;
  std::vector<object_ref> valid_objects;
  std::vector<std::size_t> valid_indices;
  std::vector<parse_error> parse_errors;
  valid_paths.reserve(paths.size());
  valid_objects.reserve(paths.size());
  valid_indices.reserve(paths.size());
  parse_errors.reserve(paths.size());
  for (std::size_t i = 0; i < paths.size(); ++i) {
    try {
      auto parsed = cucascade::io::parse(paths[i]);
      if (parsed.scheme != "s3") {
        throw std::invalid_argument("rest_ioctx::resolve_footer_objects: unsupported scheme '" +
                                    parsed.scheme + "'");
      }
      valid_paths.push_back(paths[i]);
      valid_objects.push_back(object_ref{std::move(parsed.host), std::move(parsed.path)});
      valid_indices.push_back(i);
    } catch (...) {
      // A malformed path joins bad-scheme paths as a per-entry error —
      // parsing must never cost the batch its exactly-once delivery.
      parse_errors.push_back(parse_error{i, {}, std::current_exception()});
      parse_errors.back().path = paths[i];
    }
  }

  std::exception_ptr callback_error;
  auto deliver_guarded = [&](std::size_t index, std::string&& path, std::exception_ptr error) {
    footer_resolve_result r;
    r.index = index;
    r.path  = std::move(path);
    r.error = std::move(error);
    try {
      on_result(std::move(r));
    } catch (...) {
      // First exception wins; later throws during a cancel sweep are
      // suppressed.
      if (!callback_error) { callback_error = std::current_exception(); }
    }
  };
  std::exception_ptr canceled;
  try {
    canceled =
      std::make_exception_ptr(std::system_error(std::make_error_code(std::errc::operation_canceled),
                                                "rest_ioctx::resolve_footer_objects: canceled"));
  } catch (...) {
    canceled = std::current_exception();  // the allocation failure is the error delivered
  }
  // Every entry not yet delivered, as canceled (allocation-free).
  auto cancel_from = [&](std::size_t parse_pos) {
    for (std::size_t p = parse_pos; p < parse_errors.size(); ++p) {
      deliver_guarded(parse_errors[p].index, std::move(parse_errors[p].path), canceled);
    }
    for (std::size_t v = 0; v < valid_indices.size(); ++v) {
      deliver_guarded(valid_indices[v], std::move(valid_paths[v]), canceled);
    }
  };

  // FIFO admission: one active batch per ioctx; the wait is stop-aware, so a
  // queued batch whose token fires is removed without ever becoming active.
  {
    std::unique_lock lk(_footer_resolve_mutex);
    std::uint64_t const ticket = _footer_resolve_next_ticket++;
    _footer_resolve_queue.push_back(ticket);
    bool const admitted = _footer_resolve_cv.wait(lk, stop, [&] {
      return !_footer_resolve_active && !_footer_resolve_queue.empty() &&
             _footer_resolve_queue.front() == ticket;
    });
    if (!admitted) {
      std::erase(_footer_resolve_queue, ticket);
      lk.unlock();
      _footer_resolve_cv.notify_all();
      cancel_from(0);
      if (callback_error) { std::rethrow_exception(callback_error); }
      return;
    }
    _footer_resolve_active = true;
    _footer_resolve_queue.pop_front();
  }

  struct gate_release {
    rest_ioctx* self;
    ~gate_release()
    {
      {
        std::lock_guard lk(self->_footer_resolve_mutex);
        self->_footer_resolve_active = false;
      }
      self->_footer_resolve_cv.notify_all();
    }
  } release{this};

  // Deliver parse failures first (serial, on this thread); if a callback
  // throws, every not-yet-delivered entry is swept as canceled and the first
  // exception is rethrown — same rule as the engine.
  std::size_t parse_pos = 0;
  for (; parse_pos < parse_errors.size() && !callback_error; ++parse_pos) {
    auto& e = parse_errors[parse_pos];
    deliver_guarded(e.index, std::move(e.path), std::move(e.error));
  }
  if (callback_error) {
    cancel_from(parse_pos);
    std::rethrow_exception(callback_error);
  }

  if (valid_indices.empty()) { return; }

  control_reactor().resolve_footer_batch(
    valid_paths, valid_objects, valid_indices, max_inflight, _footer_budget, on_result, stop);
}

void rest_ioctx::list_objects_paged(
  std::string_view bucket,
  std::string_view prefix,
  std::size_t page_size,
  std::function<bool(s3::list_objects_v2_page const&)> const& sink,
  std::optional<std::size_t> max_scanned)
{
  if (_reactors.empty()) { throw std::runtime_error("rest_ioctx::list_objects: no reactors"); }
  _lister.list_objects_paged(bucket, prefix, page_size, sink, max_scanned);
}

std::vector<s3::list_entry> rest_ioctx::list_objects(std::string_view bucket,
                                                     std::string_view prefix,
                                                     std::size_t page_size,
                                                     std::optional<std::size_t> max_keys)
{
  return _lister.list_objects(bucket, prefix, page_size, max_keys);
}

std::size_t rest_ioctx::list_max_matches() const { return _lister.list_max_matches(); }

std::shared_ptr<io_object> rest_ioctx::create_io_object(std::string path)
{
  auto parsed = cucascade::io::parse(path);
  if (parsed.scheme != "s3") {
    throw std::invalid_argument("rest_ioctx::create_io_object: unsupported scheme '" +
                                parsed.scheme + "'");
  }
  if (_reactors.empty()) { throw std::runtime_error("rest_ioctx::create_io_object: no reactors"); }

  // A blocking HEAD (a one-time metadata round-trip) on the least-backlogged reactor (ties
  // rotated): on its connections while its worker accepts work; before start, after shutdown or
  // from a reactor thread, on a private helper transport.
  auto head = control_reactor().head_object(parsed.host, parsed.path);
  return warn_if_no_strong_etag(std::make_shared<rest_io_object>(std::move(path),
                                                                 std::move(parsed.host),
                                                                 std::move(parsed.path),
                                                                 head.object_size,
                                                                 std::move(head.etag)));
}

std::shared_ptr<io_object> rest_ioctx::warn_if_no_strong_etag(std::shared_ptr<io_object> obj)
{
  if (rest_io_object::is_strong_tag(obj->validation_tag())) { return obj; }
  constexpr std::size_t k_max_warned_paths = 64;
  auto const& path                         = obj->object_path();
  {
    std::lock_guard lk(_weak_etag_mtx);
    if (std::ranges::find(_weak_etag_paths, path) != _weak_etag_paths.end()) { return obj; }
    if (_weak_etag_paths.size() == k_max_warned_paths) { _weak_etag_paths.clear(); }
    _weak_etag_paths.push_back(path);
  }
  auto const tag = obj->validation_tag();
  CUCASCADE_LOG_WARN(
    "rest_ioctx: '{}' opened with {} ETag; its bytes and metadata are cached only within this open",
    path,
    tag.empty()             ? "no"
    : tag.starts_with("W/") ? "a weak"
                            : "a malformed");
  return obj;
}

std::shared_ptr<io_object> rest_ioctx::create_io_object(std::string path, open_hint hint)
{
  if (hint == open_hint::parquet_footer_probe) {
    return create_footer_probe_object(std::move(path));
  }
  return create_io_object(std::move(path));
}

std::shared_ptr<io_object> rest_ioctx::create_io_object(std::string path, std::uint64_t known_size)
{
  auto parsed = cucascade::io::parse(path);
  if (parsed.scheme != "s3") {
    throw std::invalid_argument("rest_ioctx::create_io_object: unsupported scheme '" +
                                parsed.scheme + "'");
  }
  // The size came from a ListObjectsV2 response: build the io_object with zero
  // network — no HEAD, no probe.
  return warn_if_no_strong_etag(std::make_shared<rest_io_object>(std::move(path),
                                                                 std::move(parsed.host),
                                                                 std::move(parsed.path),
                                                                 static_cast<size_t>(known_size)));
}

namespace {

/// The bucket out of an @c s3:// URL, whether or not it names an object.
///
/// @c io::parse cannot serve this: it rejects a bucket-only URL with "empty
/// object key", which is exactly the shape a warm-up takes -- warming is about
/// the endpoint, and naming a data file to reach it would be beside the point.
std::optional<std::string> bucket_of(std::string_view url)
{
  constexpr std::string_view k_scheme = "s3://";
  if (url.size() <= k_scheme.size()) { return std::nullopt; }
  for (std::size_t i = 0; i < k_scheme.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(url[i])) != k_scheme[i]) { return std::nullopt; }
  }
  auto const rest   = url.substr(k_scheme.size());
  auto const bucket = rest.substr(0, rest.find('/'));
  if (bucket.empty()) { return std::nullopt; }
  return std::string{bucket};
}

}  // namespace

void rest_ioctx::warmup(std::string_view bucket_url) noexcept
{
  try {
    // Only the bucket is read: an object key, if the caller passed one, names
    // nothing the connection pool cares about.
    auto const bucket = bucket_of(bucket_url);
    if (!bucket.has_value()) { return; }

    // Connections are per-endpoint, so the bucket -- not the object -- is the
    // identity that decides whether a warm-up is redundant. A thousand-file
    // scan calling this per file collapses to one round.
    {
      std::lock_guard lk{_warm_mtx};
      auto const now = std::chrono::steady_clock::now();
      // conn_max_age of 0 means "no idle cutoff", which leaves no honest staleness horizon;
      // fall back to a minute rather than re-warm forever.
      auto const stale_after =
        _config.conn_max_age.count() > 0
          ? std::chrono::duration_cast<std::chrono::steady_clock::duration>(_config.conn_max_age)
          : std::chrono::duration_cast<std::chrono::steady_clock::duration>(
              std::chrono::seconds{60});
      bool const same_bucket = _warmed_bucket == *bucket;
      if (same_bucket && _warmed_at.has_value() && now - *_warmed_at < stale_after) { return; }
      _warmed_bucket = *bucket;
      _warmed_at     = now;
    }

    for (auto& reactor : _reactors) {
      if (reactor) { reactor->warmup(*bucket); }
    }
  } catch (...) {  // NOLINT(bugprone-empty-catch)
    // Warming is an optimization; a query that would have run without it still
    // runs. Nothing here is worth failing a read over.
  }
}

void rest_ioctx::trim_staging() noexcept
{
  for (auto& reactor : _reactors) {
    if (reactor) { reactor->trim_staging(); }
  }
}

std::shared_ptr<io_object> rest_ioctx::create_footer_probe_object(std::string path)
{
  auto parsed = cucascade::io::parse(path);
  if (parsed.scheme != "s3") {
    throw std::invalid_argument("rest_ioctx::create_io_object: unsupported scheme '" +
                                parsed.scheme + "'");
  }
  if (_reactors.empty()) { throw std::runtime_error("rest_ioctx::create_io_object: no reactors"); }

  // One suffix-range GET resolves the size and stashes the footer; cuDF's
  // trailer/footer reads are then served from the stash by host_read.
  auto& reactor = control_reactor();
  footer_probe probe =
    reactor.fetch_footer_suffix(parsed.host, parsed.path, reactor.get_config().footer_probe_bytes);
  if (!probe.bytes) {
    // Unusable suffix response (200 full body, 416, missing / "*" Content-Range):
    // fall back to a plain HEAD for the size, with no stash.
    auto head = reactor.head_object(parsed.host, parsed.path);
    return warn_if_no_strong_etag(std::make_shared<rest_io_object>(std::move(path),
                                                                   std::move(parsed.host),
                                                                   std::move(parsed.path),
                                                                   head.object_size,
                                                                   std::move(head.etag)));
  }
  return warn_if_no_strong_etag(std::make_shared<rest_io_object>(std::move(path),
                                                                 std::move(parsed.host),
                                                                 std::move(parsed.path),
                                                                 probe.object_size,
                                                                 probe.window_lo,
                                                                 probe.bytes,
                                                                 std::move(probe.etag)));
}

// ---------------------------------------------------------------------------
// Writes
// ---------------------------------------------------------------------------

namespace {

/// The part size unit: write_split_bytes rounded down to the write granule (templated_ioctx cuts
/// write slices at its multiples).
std::size_t write_piece(config const& cfg)
{
  auto const granule = write_granule();
  return std::max(granule, cfg.write_split_bytes - cfg.write_split_bytes % granule);
}

}  // namespace

rest_ioctx::~rest_ioctx()
{
  // Aborts posted by uploads destroyed from now on are dropped (the reactors go next), and the
  // write objects still alive give back their part buffers while the host memory resource lives.
  if (_abort_sink != nullptr) { _abort_sink->close(); }
}

std::shared_ptr<io_object> rest_ioctx::create_io_object_for_write(std::string path,
                                                                  write_open_options options)
{
  auto parsed = cucascade::io::parse(path);
  if (parsed.scheme != "s3") {
    throw std::invalid_argument("rest_ioctx::create_io_object_for_write: unsupported scheme '" +
                                parsed.scheme + "'");
  }
  if (_reactors.empty()) {
    throw std::runtime_error("rest_ioctx::create_io_object_for_write: no reactors");
  }
  if (options.mode == write_mode::create_or_open || options.mode == write_mode::open_existing) {
    throw std::system_error(std::make_error_code(std::errc::not_supported),
                            "rest_ioctx: an S3 object cannot be modified in place ('" + path +
                              "' opened in a mode that keeps its content)");
  }
  // The part size is the write split (templated_ioctx cuts every write slice at its multiples,
  // so one write operation never spans two parts), or a multiple of it when size_hint needs
  // more than 10000 parts.  No request is sent here.
  auto const split = write_piece(_config);
  s3::upload_state::options opts;
  opts.part_size  = s3::choose_part_size(split, options.size_hint, split);
  opts.create_new = options.mode == write_mode::create_new;
  auto upload     = std::make_shared<detail::upload_session>(
    object_ref{parsed.host, parsed.path}, path, opts, _abort_sink);
  _abort_sink->track(upload);
  return std::make_shared<rest_write_object>(
    std::move(path), std::move(parsed.host), std::move(parsed.path), std::move(upload));
}

void rest_ioctx::flush_io(io_object const& object)
{
  // One flush slice through the reactors (the commit runs on the least-backlogged one); the
  // path is invalidated before the caller sees the outcome (flush_async_io).
  flush_async_io(object, io_priority::high).get();
}

exec::semi_future<void> rest_ioctx::flush_async_io(io_object const& object,
                                                   io_priority priority) noexcept
{
  // The commit is where the written bytes become the object readers see: drop what the cache
  // and metadata store hold for the path once it settled (succeeded or not), before the caller
  // sees it, as a local write does when its bytes land.  The callback runs on the completing
  // reactor thread, and this ioctx joins its reactors before it is destroyed.
  try {
    if (dynamic_cast<rest_write_object const*>(&object) == nullptr) {
      throw std::system_error(
        std::make_error_code(std::errc::bad_file_descriptor),
        "rest_ioctx::flush: '" + object.object_path() + "' was not opened for writing");
    }
    exec::promise<void> bridge;
    auto result         = bridge.get_semi_future();
    using terminal_type = exec::invocable<void(exec::try_t<void>&&)>;
    terminal_type terminal{[self   = this,
                            path   = std::string{object.object_path()},
                            bridge = std::move(bridge)](exec::try_t<void>&& outcome) mutable {
      self->invalidate_cached(path);
      bridge.set_try(std::move(outcome));
    }};
    auto backend = templated_ioctx<rest_reactor>::flush_async_io(object, priority);
    try {
      std::move(backend).install_callback(std::move(terminal));
    } catch (...) {
      if (!backend.valid() || !terminal) { throw; }
      terminal(std::move(backend).get_try());
    }
    return result;
  } catch (...) {
    return exec::make_semi_future<void>(exec::try_t<void>(std::current_exception()));
  }
}

exec::semi_future<void> rest_ioctx::remove_io_object_async_io(std::string path,
                                                              io_priority priority) noexcept
{
  try {
    auto parsed = cucascade::io::parse(path);
    if (parsed.scheme != "s3") {
      throw std::invalid_argument("rest_ioctx::remove_io_object: unsupported scheme '" +
                                  parsed.scheme + "'");
    }
    return control_reactor().delete_object_async(
      std::move(parsed.host), std::move(parsed.path), priority);
  } catch (...) {
    return exec::make_semi_future<void>(exec::try_t<void>(std::current_exception()));
  }
}

exec::semi_future<std::size_t> rest_ioctx::mixed_writev_async_io(
  io_object const& object, std::vector<prepared_io_slice>&& slices) noexcept
{
  // The base cuts only slices larger than the split, at its multiples; a smaller one may still
  // straddle a multiple.  Part sizes are multiples of the split (create_io_object_for_write), so
  // cutting at every multiple keeps each write operation inside one part.  A slice whose range
  // or source is invalid is left alone: the base's validation rejects it.
  try {
    auto const piece = write_piece(_config);
    std::vector<prepared_io_slice> cut;
    cut.reserve(slices.size() + 1);
    for (auto& slice : slices) {
      auto const begin     = slice.offset();
      auto const size      = slice.size();
      auto* const host     = std::get_if<std::uint8_t*>(&slice.h_buffer.buffer);
      bool const source    = slice.has_device_request() || (host != nullptr && *host != nullptr);
      bool const straddles = slice.is_write() && source && size > 1 && size <= piece &&
                             size - 1 <= std::numeric_limits<std::size_t>::max() - begin &&
                             begin / piece != (begin + size - 1) / piece;
      if (!straddles) {
        cut.push_back(std::move(slice));
        continue;
      }
      auto const boundary = begin - begin % piece + piece;
      auto tail           = slice;
      slice.rng           = range{begin, boundary - begin};
      tail.rng            = range{boundary, begin + size - boundary};
      if (tail.has_device_request()) {
        tail.d_buffer.data += boundary - begin;
      } else {
        tail.h_buffer.buffer = *host + (boundary - begin);
      }
      cut.push_back(std::move(slice));
      cut.push_back(std::move(tail));
    }
    slices = std::move(cut);
  } catch (...) {
    return exec::make_semi_future<std::size_t>(std::current_exception());
  }
  return templated_ioctx<rest_reactor>::mixed_writev_async_io(object, std::move(slices));
}

bool may_be_commit_outcome_unknown(std::error_code ec) noexcept
{
  return ec == make_error_code(errc::io_error);
}

}  // namespace cucascade::io::rest
