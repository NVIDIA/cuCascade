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

#include <cucascade/io/column_admission.hpp>

#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace cucascade::io {

namespace {

/// Eviction priority of a column's chunks: 1 + 2 x rank, capped. 0 stays reserved for chunks with
/// no ranked column.
constexpr double max_eviction_priority = 250.0;

/// Whether [@p offset, @p offset + @p size) can be held by a @c byte_range, whose offset and size
/// are signed 64-bit.
constexpr bool fits_offset(std::uint64_t offset, std::uint64_t size) noexcept
{
  constexpr auto max = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
  return offset <= max && size <= max - offset;
}

}  // namespace

column_admission::column_admission(column_admission_config config) : _config(config)
{
  if (_config.chunk_bytes == 0) {
    throw std::invalid_argument("column_admission: chunk_bytes must be positive");
  }
}

column_admission::piece_key column_admission::key_of(std::uint32_t column,
                                                     std::uint32_t file) noexcept
{
  return (static_cast<piece_key>(column) << 32) | file;
}

std::uint32_t column_admission::refs(layout const& file, std::uint64_t chunk)
{
  auto const it = file.chunk_refs.find(chunk);
  return it == file.chunk_refs.end() ? 0U : it->second;
}

double column_admission::rank(std::uint32_t column) const
{
  auto const& c = _columns[column];
  return c.registered == 0 ? 0.0
                           : static_cast<double>(c.requested) / static_cast<double>(c.registered);
}

std::vector<std::uint64_t> column_admission::piece_chunks(layout const& file,
                                                          std::uint32_t column) const
{
  // Segments are sorted, non-empty and do not overlap, so the chunks come out in ascending order
  // and only the previous segment's last chunk can repeat.
  auto const chunk = static_cast<std::uint64_t>(_config.chunk_bytes);
  std::vector<std::uint64_t> chunks;
  for (auto const& seg : file.segments) {
    if (seg.column != column) { continue; }
    auto first = seg.begin / chunk;
    if (!chunks.empty() && chunks.back() == first) { ++first; }  // shared with the previous segment
    for (auto c = first; c <= (seg.end - 1) / chunk; ++c) {
      chunks.push_back(c);
    }
  }
  return chunks;
}

std::uint64_t column_admission::uncovered_bytes(layout const& file,
                                                std::vector<std::uint64_t> const& chunks) const
{
  auto const uncovered = std::ranges::count_if(chunks, [&](auto c) { return refs(file, c) == 0; });
  return static_cast<std::uint64_t>(uncovered) * _config.chunk_bytes;
}

column_admission::release_plan column_admission::plan_release(std::uint32_t column) const
{
  release_plan plan;
  plan.reserve(_columns[column].admitted_pieces.size());
  for (auto const piece : _columns[column].admitted_pieces) {
    plan.emplace_back(piece, piece_chunks(*_layout_of_file[piece & 0xffffffffU], column));
  }
  return plan;
}

void column_admission::release(std::uint32_t column, release_plan const& plan) noexcept
{
  for (auto const& [piece, chunks] : plan) {
    auto& file = *_layout_of_file[piece & 0xffffffffU];
    for (auto const c : chunks) {
      // Admitting the piece created the entry, and entries are never erased.
      if (--file.chunk_refs.find(c)->second == 0) { _admitted_total -= _config.chunk_bytes; }
    }
    _admitted.erase(piece);
  }
  auto& state              = _columns[column];
  state.admitted_footprint = 0;
  state.admitted_pieces.clear();
}

void column_admission::register_layout(std::string const& path,
                                       std::string const& table,
                                       std::vector<std::string> const& columns,
                                       std::span<std::uint32_t const> column_of_chunk,
                                       std::span<std::uint64_t const> offsets,
                                       std::span<std::uint64_t const> sizes)
{
  if (column_of_chunk.size() != offsets.size() || offsets.size() != sizes.size()) {
    throw std::invalid_argument("column_admission: chunk arrays must have the same length");
  }
  if (std::ranges::any_of(column_of_chunk, [&](auto c) { return c >= columns.size(); })) {
    throw std::invalid_argument("column_admission: column index out of range");
  }
  for (std::size_t k = 0; k < offsets.size(); ++k) {
    if (!fits_offset(offsets[k], sizes[k])) {
      throw std::invalid_argument("column_admission: column chunk range overflows");
    }
  }
  std::lock_guard lock(_mutex);
  if (_layouts.contains(path)) { return; }

  // Stage everything that allocates, then publish it with operations that cannot fail, so a failed
  // registration leaves no trace and a later one can try again.
  auto const base = static_cast<std::uint32_t>(_columns.size());
  decltype(_column_ids) new_ids;
  std::vector<std::uint32_t> ids(columns.size());
  for (std::size_t i = 0; i < columns.size(); ++i) {
    column_key key{table, columns[i]};
    if (auto const it = _column_ids.find(key); it != _column_ids.end()) {
      ids[i] = it->second;
      continue;
    }
    auto const id = base + static_cast<std::uint32_t>(new_ids.size());
    ids[i]        = new_ids.try_emplace(std::move(key), id).first->second;
  }
  std::vector<column_state> new_columns(new_ids.size());
  for (auto const& [key, id] : new_ids) {
    new_columns[id - base].name = key.first + "/" + key.second;
  }

  layout entry{
    .file = static_cast<std::uint32_t>(_layouts.size()), .segments = {}, .chunk_refs = {}};
  entry.segments.reserve(offsets.size());
  for (std::size_t k = 0; k < offsets.size(); ++k) {
    if (sizes[k] == 0) { continue; }  // holds no bytes, so nothing to rank or advise
    entry.segments.push_back({offsets[k], offsets[k] + sizes[k], ids[column_of_chunk[k]]});
  }
  std::ranges::sort(entry.segments,
                    [](segment const& a, segment const& b) { return a.begin < b.begin; });
  for (std::size_t k = 1; k < entry.segments.size(); ++k) {
    if (entry.segments[k].begin < entry.segments[k - 1].end) {
      throw std::invalid_argument("column_admission: column chunks overlap");
    }
  }
  decltype(_layouts) staged;
  staged.emplace(path, std::move(entry));
  auto node = staged.extract(path);
  _layouts.reserve(_layouts.size() + 1);
  _layout_of_file.reserve(_layout_of_file.size() + 1);
  _columns.reserve(_columns.size() + new_columns.size());

  // Nothing below allocates.
  auto const placed = _layouts.insert(std::move(node)).position;
  _layout_of_file.push_back(&placed->second);
  for (auto& column : new_columns) {
    _columns.push_back(std::move(column));
  }
  _column_ids.merge(new_ids);
  for (auto const& seg : placed->second.segments) {
    _columns[seg.column].registered += seg.end - seg.begin;
  }
}

bool column_admission::has_layout(std::string const& path) const
{
  std::lock_guard lock(_mutex);
  return _layouts.contains(path);
}

std::vector<std::pair<std::uint32_t, column_admission::release_plan>>
column_admission::replacement_victims(std::uint32_t column,
                                      layout const& file,
                                      std::vector<std::uint64_t> const& chunks,
                                      std::span<std::uint32_t const> in_read) const
{
  auto const column_rank = rank(column);
  std::vector<std::uint32_t> candidates;
  for (std::uint32_t c = 0; c < _columns.size(); ++c) {
    if (c == column || _columns[c].admitted_pieces.empty() ||
        std::ranges::find(in_read, c) != in_read.end()) {
      continue;
    }
    if (column_rank > rank(c) * _config.rank_margin) { candidates.push_back(c); }
  }
  std::ranges::stable_sort(candidates, {}, [this](std::uint32_t c) { return rank(c); });

  // Release the candidates one by one on paper, counting the chunks that no admitted piece would
  // cover any more, until the new piece fits. A chunk of the new piece is needed while it is
  // covered, so `needed` only grows, when a release uncovers one of them.
  std::map<std::pair<std::uint32_t, std::uint64_t>, std::uint32_t> dropped;  // (file, chunk)
  std::uint64_t freed  = 0;
  std::uint64_t needed = uncovered_bytes(file, chunks);
  std::vector<std::pair<std::uint32_t, release_plan>> victims;
  for (auto const victim : candidates) {
    auto plan = plan_release(victim);
    for (auto const& [piece, victim_chunks] : plan) {
      auto const f = static_cast<std::uint32_t>(piece & 0xffffffffU);
      for (auto const c : victim_chunks) {
        if (++dropped[{f, c}] != refs(*_layout_of_file[f], c)) { continue; }
        freed += _config.chunk_bytes;
        if (f == file.file && std::ranges::binary_search(chunks, c)) {
          needed += _config.chunk_bytes;
        }
      }
    }
    victims.emplace_back(victim, std::move(plan));
    if (_admitted_total - freed + needed <= _config.budget_bytes) { return victims; }
  }
  return {};
}

bool column_admission::admit(std::uint32_t column,
                             layout& file,
                             std::span<std::uint32_t const> in_read)
{
  auto const key = key_of(column, file.file);
  if (_admitted.contains(key)) { return true; }
  // A piece is all of one column in one file, however little of it this read touches.
  auto const chunks = piece_chunks(file, column);
  if (chunks.size() * _config.chunk_bytes > _config.budget_bytes) { return false; }
  std::vector<std::pair<std::uint32_t, release_plan>> victims;
  if (_admitted_total + uncovered_bytes(file, chunks) > _config.budget_bytes) {
    victims = replacement_victims(column, file, chunks, in_read);
    if (victims.empty()) { return false; }
  }

  // Allocate all the bookkeeping before changing any count, so that an allocation failure leaves
  // the policy as it was. A reference count entry of 0 means the same as no entry.
  for (auto const c : chunks) {
    file.chunk_refs.try_emplace(c, 0);
  }
  decltype(_admitted) staged{key};
  auto node = staged.extract(key);
  _admitted.reserve(_admitted.size() + 1);
  auto& state = _columns[column];
  state.admitted_pieces.reserve(state.admitted_pieces.size() + 1);

  // Nothing below allocates.
  for (auto const& [victim, plan] : victims) {
    release(victim, plan);
  }
  auto const bytes = uncovered_bytes(file, chunks);
  for (auto const c : chunks) {
    ++file.chunk_refs.find(c)->second;
  }
  _admitted.insert(std::move(node));
  state.admitted_pieces.push_back(key);
  state.admitted_footprint += bytes;
  _admitted_total += bytes;
  return true;
}

admission_advice column_admission::advise(std::string const& path,
                                          std::uint64_t offset,
                                          std::uint64_t size,
                                          std::uint64_t object_bytes)
{
  if (!fits_offset(offset, size) || !fits_offset(object_bytes, 0)) {
    throw std::invalid_argument("column_admission: read range overflows");
  }
  admission_advice advice;
  // Only the part of the read inside the object holds bytes; an empty read asks for nothing.
  auto const end = std::min(offset + size, object_bytes);
  if (offset >= end) { return advice; }
  auto const chunk = static_cast<std::uint64_t>(_config.chunk_bytes);
  std::vector<byte_range> wanted;

  {
    std::lock_guard lock(_mutex);
    auto const it = _layouts.find(path);
    if (it == _layouts.end()) {
      // An unregistered read is not charged to the budget, so advise it only if it fits in what the
      // admitted columns leave free: a larger one would evict cached data to make room, then could
      // not be cached anyway.
      auto const footprint = ((end - 1) / chunk + 1 - offset / chunk) * chunk;
      if (_admitted_total + footprint <= _config.budget_bytes) {
        wanted.emplace_back(static_cast<std::int64_t>(offset),
                            static_cast<std::int64_t>(end - offset));
      }
    } else {
      auto& file           = it->second;
      auto const& segments = file.segments;
      // Segments do not overlap, so they are sorted by end as well as by start.
      auto seg = std::ranges::upper_bound(
        segments, offset, std::less{}, [](segment const& s) { return s.end; });
      // Columns this read admitted, which a later column of the same read must not replace. The
      // vectors are sized first, so that nothing allocates once a column has been admitted.
      auto const last = std::ranges::lower_bound(
        seg, segments.end(), end, std::less{}, [](segment const& s) { return s.begin; });
      auto const n_segments = static_cast<std::size_t>(last - seg);
      std::vector<std::uint32_t> in_read;
      in_read.reserve(n_segments);
      wanted.reserve(n_segments);
      advice.ranges.reserve(n_segments);
      for (; seg != last; ++seg) {
        auto const begin = std::max(offset, seg->begin);
        auto const stop  = std::min(end, seg->end);
        if (stop <= begin) { continue; }
        auto& col = _columns[seg->column];
        col.requested += stop - begin;
        if (admit(seg->column, file, in_read)) {
          if (std::ranges::find(in_read, seg->column) == in_read.end()) {
            in_read.push_back(seg->column);
          }
          wanted.emplace_back(static_cast<std::int64_t>(begin),
                              static_cast<std::int64_t>(stop - begin));
          col.admitted += stop - begin;
          auto const priority = std::min(max_eviction_priority, 1.0 + 2.0 * rank(seg->column));
          advice.eviction_priority =
            std::max(advice.eviction_priority, static_cast<std::uint8_t>(priority));
        } else {
          col.refused += stop - begin;
        }
      }
    }
  }

  // Widen to whole cache chunks (clipped to the object) and merge ranges that now touch. Every end
  // is at most INT64_MAX (checked above), so rounding it up in unsigned arithmetic cannot wrap.
  auto const object = static_cast<std::int64_t>(object_bytes);
  for (auto const& range : wanted) {
    auto const range_end = static_cast<std::uint64_t>(range.offset() + range.size());
    auto begin =
      static_cast<std::int64_t>(static_cast<std::uint64_t>(range.offset()) / chunk * chunk);
    auto stop = static_cast<std::int64_t>(
      std::min((range_end + chunk - 1) / chunk * chunk, static_cast<std::uint64_t>(object)));
    if (!advice.ranges.empty()) {
      auto const& last = advice.ranges.back();
      if (begin <= last.offset() + last.size()) {
        stop  = std::max(stop, last.offset() + last.size());
        begin = last.offset();
        advice.ranges.pop_back();
      }
    }
    advice.ranges.emplace_back(begin, stop - begin);
  }
  return advice;
}

std::vector<column_stats> column_admission::stats() const
{
  std::lock_guard lock(_mutex);
  std::vector<column_stats> out;
  out.reserve(_columns.size());
  for (std::uint32_t c = 0; c < _columns.size(); ++c) {
    auto const& col = _columns[c];
    out.push_back({.name               = col.name,
                   .registered         = col.registered,
                   .requested          = col.requested,
                   .admitted           = col.admitted,
                   .refused            = col.refused,
                   .admitted_footprint = col.admitted_footprint,
                   .rank               = rank(c)});
  }
  return out;
}

}  // namespace cucascade::io
