/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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

#include "io/rest/staging_arena.hpp"

#include <rmm/error.hpp>

#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <string>
#include <tuple>

// Invariant (I): free blocks >= floor * (slots - attached leases).
//
// A lease is attached while its GET occupies a connection, and every lease holds at least the
// floor, so (I) says that each connection without a lease still has its floor waiting in the
// arena.  acquire() runs for a connection that has no lease, so it always finds the floor there.
//  - acquire() leaves the floor of every other lease-less connection behind;
//  - a released attached lease brings at least the floor back with it;
//  - detach() frees a connection only once its floor is covered again;
//  - shrink_to() never returns blocks (I) needs.

namespace cucascade::io::rest::detail {

namespace {

[[nodiscard]] std::size_t blocks_for(std::size_t bytes, std::size_t block_size) noexcept
{
  return bytes / block_size + (bytes % block_size != 0 ? 1 : 0);
}

}  // namespace

staging_arena::staging_arena(resource_type& mr, staging_arena_options const& options)
  : _mr(mr),
    _block_size(mr.get_block_size()),
    _backoff_min(std::max(options.backoff_min, std::chrono::milliseconds{1})),
    _backoff_max(std::max(options.backoff_max, options.backoff_min)),
    _backoff(_backoff_min),
    _pressure(options.pressure),
    _pressure_seen(options.pressure != nullptr ? options.pressure->load(std::memory_order_relaxed)
                                               : 0),
    _decay_window(std::max(options.decay_window, std::chrono::milliseconds{1})),
    _window_start(std::chrono::steady_clock::now())
{
  if (options.slots == 0) { throw std::invalid_argument("staging_arena: no connections"); }
  if (options.floor_bytes == 0) { throw std::invalid_argument("staging_arena: zero floor"); }
  if (_block_size == 0) { throw std::invalid_argument("staging_arena: zero block size"); }
  _floor = blocks_for(options.floor_bytes, _block_size);
  _soft  = std::max(_floor, blocks_for(options.soft_bytes, _block_size));
  _max   = std::max(_soft, blocks_for(options.max_bytes, _block_size));

  // All the bookkeeping first: nothing below may allocate once blocks are held, and nothing
  // after construction allocates at all (growth aside, which asks the resource).
  std::size_t const rows = 2 * options.slots;  // attached leases plus as many detached ones
  _free.reserve(options.slots * _max);
  _rows.resize(rows * _max, nullptr);
  _free_rows.reserve(rows);

  // The floor, for as many connections as the resource can cover.
  std::size_t slots = options.slots;
  while (slots != 0) {
    try {
      auto allocation   = _mr.allocate_multiple_blocks(slots * _floor * _block_size);
      auto const blocks = allocation->get_blocks();
      _free.insert(_free.end(), blocks.begin(), blocks.end());
      auto const taken = allocation->release_blocks();  // the arena owns them now
      break;
    } catch (rmm::out_of_memory const&) {
      std::size_t const fits = _mr.get_available_memory() / (_floor * _block_size);
      slots                  = fits < slots ? fits : slots / 2;
    }
  }
  if (slots == 0) {
    throw rmm::out_of_memory("staging_arena: the host resource cannot cover a " +
                             std::to_string(_floor * _block_size) +
                             "-byte staging floor for even one connection");
  }
  _slots      = slots;
  _soft_total = _slots * _soft;
  _cap        = _slots * _max;
  _retain     = _soft_total;
  _held       = _free.size();
  for (std::size_t r = 2 * _slots; r-- != 0;) {
    _free_rows.push_back(static_cast<std::uint32_t>(r));
  }
  _stats.peak_held = _held;
}

staging_arena::~staging_arena()
{
  // Every lease is back by now (the worker drains before it goes); a lease that is not keeps its
  // blocks charged to the resource rather than have them reused under a reader.
  assert(_attached == 0 && _detached == 0);
  if (!_free.empty()) { _mr.return_blocks(_free); }
}

staging_lease staging_arena::acquire(std::size_t bytes) noexcept
{
  staging_lease lease;
  if (_attached >= _slots || _free_rows.empty()) { return lease; }
  std::size_t const need       = std::clamp<std::size_t>(blocks_for(bytes, _block_size), 1, _max);
  std::size_t const idle_after = _slots - _attached - 1;
  std::size_t const reserve    = idle_after * _floor;
  // What this lease may take of the free blocks.  Normally everything the other connections'
  // floors do not need: the resource covers whoever comes next.  While it cannot, no more than
  // an even share of what the arena holds, so that the leases settle at one size instead of
  // each connection inheriting what its previous GET happened to get.
  auto const local = [&]() noexcept {
    std::size_t const spare = _free.size() - reserve;
    return _pressured ? std::min(spare, std::max(_floor, _held / _slots)) : spare;
  };
  std::size_t take = std::min(need, local());
  if (take < need) {
    std::size_t want = need - take;
    // Below soft, grow by more than one lease's worth: the arena keeps it anyway.
    if (_held < _soft_total) { want = std::max(want, std::min(_soft_total - _held, _max)); }
    std::ignore = grow(want);
    take        = std::min(need, local());
  }
  // At least the floor, used or not: it is this connection's either way, and a lease that holds
  // it brings it back (invariant I).
  take = std::max(take, _floor);
  assert(take <= _free.size() - reserve);

  auto const row_index = _free_rows.back();
  _free_rows.pop_back();
  std::copy_n(_free.end() - static_cast<std::ptrdiff_t>(take), take, row(row_index));
  _free.resize(_free.size() - take);
  ++_attached;
  ++_stats.leases;
  if (take * _block_size < bytes) { ++_stats.short_leases; }
  _stats.leased += take;
  note_need();

  lease._arena = this;
  lease._row   = row_index;
  lease._count = static_cast<std::uint32_t>(take);
  // Now, not before: what is still free with this lease served is what a short peer may have.
  heed();
  return lease;
}

bool staging_arena::detach(staging_lease& lease) noexcept
{
  if (lease._arena != this || lease._detached) { return false; }
  // The connection it leaves must find its floor again, and a later lease its row.
  if (_detached >= _slots) { return false; }
  std::size_t const need_free = (_slots - _attached + 1) * _floor;
  if (_free.size() < need_free) { std::ignore = grow(need_free - _free.size()); }
  if (_free.size() < need_free) { return false; }
  lease._detached = true;
  --_attached;
  ++_detached;
  note_need();
  return true;
}

void staging_arena::release(std::uint32_t row_index, std::uint32_t count, bool detached) noexcept
{
  auto* const blocks = row(row_index);
  _free.insert(_free.end(), blocks, blocks + count);  // within capacity: cannot allocate
  _free_rows.push_back(row_index);
  if (detached) {
    --_detached;
  } else {
    --_attached;
  }
  _stats.leased -= count;
  // A trim is pending: what it could not return while leased goes back now.
  if (_trimming) {
    shrink_to(_retain);
    _trimming = _held > _retain;
  }
}

std::uint32_t staging_arena::give_back(std::uint32_t row_index,
                                       std::uint32_t count,
                                       std::uint32_t keep,
                                       bool detached) noexcept
{
  // An attached lease stands for a connection's floor (invariant I): it keeps that much.
  if (!detached) { keep = std::max<std::uint32_t>(keep, static_cast<std::uint32_t>(_floor)); }
  if (keep >= count) { return count; }
  auto* const blocks = row(row_index);
  _free.insert(_free.end(), blocks + keep, blocks + count);  // within capacity: cannot allocate
  _stats.leased -= count - keep;
  if (_trimming) {
    shrink_to(_retain);
    _trimming = _held > _retain;
  }
  return keep;
}

std::size_t staging_arena::grow(std::size_t blocks) noexcept
{
  if (_pressured && std::chrono::steady_clock::now() < _retry_at) { return 0; }
  std::size_t n = std::min(blocks, _cap - std::min(_cap, _held));
  if (n == 0) { return 0; }  // at the cap: not the resource's doing
  // A refusal is the resource's slowest path (it settles every shard's credit and throws), so
  // ask only for what it reports free.
  n = std::min(n, _mr.get_available_memory() / _block_size);
  if (n == 0) {
    refused();
    return 0;
  }
  try {
    auto allocation   = _mr.allocate_multiple_blocks(n * _block_size);
    auto const blocks = allocation->get_blocks();
    n                 = std::min(blocks.size(), _free.capacity() - _free.size());
    _free.insert(_free.end(), blocks.begin(), blocks.begin() + static_cast<std::ptrdiff_t>(n));
    if (n == blocks.size()) {
      auto const taken = allocation->release_blocks();  // the arena owns them now
    } else {
      allocation->trim_to(0);  // never: the request was within the cap
      _free.resize(_free.size() - n);
      n = 0;
    }
  } catch (...) {
    refused();
    return 0;
  }
  _held += n;
  _stats.peak_held = std::max(_stats.peak_held, _held);
  ++_stats.refills;
  _pressured = false;
  _trimming  = false;
  _backoff   = _backoff_min;
  _retain    = _soft_total;
  return n;
}

void staging_arena::refused() noexcept
{
  ++_stats.refill_failures;
  _backoff   = _pressured ? std::min(_backoff * 2, _backoff_max) : _backoff_min;
  _pressured = true;
  _retry_at  = std::chrono::steady_clock::now() + _backoff;
  // Tell the peers: one of them may hold, unused, what this arena is short of.  This arena's own
  // bump is not news to it.
  if (_pressure != nullptr) {
    _pressure_seen = _pressure->fetch_add(1, std::memory_order_relaxed) + 1;
  }
  // Nothing is returned here: being refused is this arena wanting more, not anyone wanting what
  // it has.  (Returning what it held above soft left a lone worker on half of a resource that
  // had no other taker: it shed, grew back and was refused again.)
}

void staging_arena::heed_peer() noexcept
{
  _pressure_seen = _pressure->load(std::memory_order_relaxed);
  // What is free above the kept size goes back for the peer to take.  Nothing else changes:
  // leased blocks are in use and stay, and this arena keeps growing when it needs to.  (Treating
  // a peer's refusal as its own, shedding as leases return and pausing growth, left half of a
  // contended resource unused: every arena kept falling back to soft.)
  if (_held > _retain) { shrink_to(_retain); }
}

void staging_arena::decay(std::chrono::steady_clock::time_point now) noexcept
{
  if (now - _window_start < _decay_window) { return; }
  // Two windows, so that a peak just before a window turned still counts.
  std::size_t const used = std::max(_prev_peak, _window_peak);
  _prev_peak             = _window_peak;
  _window_peak           = 0;
  _window_start          = now;
  note_need();
  shrink_to(std::max(_retain, used));
}

void staging_arena::shrink_to(std::size_t target) noexcept
{
  std::size_t const reserve = (_slots - _attached) * _floor;
  if (_held <= target || _free.size() <= reserve) { return; }
  std::size_t const n = std::min(_held - target, _free.size() - reserve);
  _mr.return_blocks(std::span<std::byte* const>{_free}.last(n));
  _free.resize(_free.size() - n);
  _held -= n;
  _stats.returned += n;
}

void staging_arena::trim(bool to_floor) noexcept
{
  // Also a pause in growth, or the next GET would take straight back what this returns.
  _pressured = true;
  _backoff   = _backoff_max;
  _retry_at  = std::chrono::steady_clock::now() + _backoff_max;
  _retain    = to_floor ? _slots * _floor : _soft_total;
  shrink_to(_retain);
  _trimming = _held > _retain;  // the rest follows as leases return
}

void staging_arena::settle() noexcept { shrink_to(_retain); }

staging_arena_stats staging_arena::stats() const noexcept
{
  auto s = _stats;
  s.held = _held;
  return s;
}

}  // namespace cucascade::io::rest::detail
