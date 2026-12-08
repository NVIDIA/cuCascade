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
#include <new>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace cucascade::io {

namespace {

/// Eviction priority of the most-read column's chunks. Other columns get 1 + 249 x their rank
/// relative to it. 0 stays reserved for chunks with no ranked column.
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

column_admission::piece_key column_admission::key_of(std::uint32_t segment,
                                                     std::uint32_t file) noexcept
{
  return (static_cast<piece_key>(segment) << 32) | file;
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

std::uint8_t column_admission::priority(std::uint32_t column) const
{
  if (_max_rank <= 0.0) { return 1; }
  auto const relative = std::min(1.0, rank(column) / _max_rank);
  return static_cast<std::uint8_t>(1.0 + (max_eviction_priority - 1.0) * relative);
}

void column_admission::request(std::uint32_t column,
                               std::uint64_t begin,
                               std::uint64_t end) noexcept
{
  _columns[column].requested += end - begin;
  _max_rank = std::max(_max_rank, rank(column));
}

void column_admission::refresh_max_rank() noexcept
{
  _max_rank = 0.0;
  for (std::uint32_t c = 0; c < _columns.size(); ++c) {
    _max_rank = std::max(_max_rank, rank(c));
  }
}

std::pair<std::uint64_t, std::uint64_t> column_admission::piece_chunks(layout const& file,
                                                                       std::uint32_t segment) const
{
  auto const chunk = static_cast<std::uint64_t>(_config.chunk_bytes);
  auto const& seg  = file.segments[segment];
  return {seg.begin / chunk, (seg.end - 1) / chunk};
}

std::uint64_t column_admission::uncovered_bytes(layout const& file,
                                                std::uint64_t first,
                                                std::uint64_t last) const
{
  std::uint64_t uncovered = 0;
  for (auto c = first; c <= last; ++c) {
    if (refs(file, c) == 0) { ++uncovered; }
  }
  return uncovered * _config.chunk_bytes;
}

std::uint64_t column_admission::drop_piece(piece_key piece,
                                           std::vector<file_chunk>* released) noexcept
{
  auto const f        = static_cast<std::uint32_t>(piece & 0xffffffffU);
  auto& file          = *_layout_of_file[f];
  auto const [lo, hi] = piece_chunks(file, static_cast<std::uint32_t>(piece >> 32));
  for (auto c = lo; c <= hi; ++c) {
    // Admitting the piece created the entry, and entries are never erased.
    if (--file.chunk_refs.find(c)->second == 0) {
      _admitted_total -= _config.chunk_bytes;
      if (released != nullptr) { released->emplace_back(f, c); }
    }
  }
  auto const it    = _admitted.find(piece);
  auto const bytes = it->second;
  _admitted.erase(it);
  return bytes;
}

void column_admission::release(std::uint32_t column) noexcept
{
  auto& state = _columns[column];
  for (auto const piece : state.admitted_pieces) {
    std::ignore = drop_piece(piece, nullptr);
  }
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
    new_columns[id - base].table  = key.first;
    new_columns[id - base].column = key.second;
  }

  // File indices are never reused, so a forgotten file's index cannot name another file.
  layout entry{.file       = static_cast<std::uint32_t>(_layout_of_file.size()),
               .path       = nullptr,
               .segments   = {},
               .chunk_refs = {}};
  entry.segments.reserve(offsets.size());
  for (std::size_t k = 0; k < offsets.size(); ++k) {
    // Holds no bytes, or too few to be advised: nothing to rank or cache.
    if (sizes[k] == 0 || sizes[k] < _config.min_chunk_bytes) { continue; }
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
  auto const placed   = _layouts.insert(std::move(node)).position;
  placed->second.path = &placed->first;
  _layout_of_file.push_back(&placed->second);
  for (auto& column : new_columns) {
    _columns.push_back(std::move(column));
  }
  _column_ids.merge(new_ids);
  for (auto const& seg : placed->second.segments) {
    _columns[seg.column].registered += seg.end - seg.begin;
  }
  refresh_max_rank();
}

bool column_admission::has_layout(std::string const& path) const
{
  std::lock_guard lock(_mutex);
  return _layouts.contains(path);
}

std::vector<byte_range> column_admission::forget_layout(std::string const& path)
{
  std::lock_guard lock(_mutex);
  auto const it = _layouts.find(path);
  if (it == _layouts.end()) { return {}; }
  auto& file = it->second;

  // Size everything first, so that nothing allocates once a count has changed.
  std::size_t n_chunks = 0;
  std::size_t n_ranges = 0;
  for (std::uint32_t s = 0; s < file.segments.size(); ++s) {
    if (!_admitted.contains(key_of(s, file.file))) { continue; }
    auto const [lo, hi] = piece_chunks(file, s);
    n_chunks += hi - lo + 1;
    ++n_ranges;
  }
  std::vector<file_chunk> released;
  released.reserve(n_chunks);
  std::vector<byte_range> ranges;
  ranges.reserve(n_ranges);

  // Nothing below allocates.
  for (std::uint32_t s = 0; s < file.segments.size(); ++s) {
    auto const key = key_of(s, file.file);
    if (!_admitted.contains(key)) { continue; }
    auto& state = _columns[file.segments[s].column];
    state.admitted_footprint -= drop_piece(key, &released);
    std::erase(state.admitted_pieces, key);
  }
  for (auto const& seg : file.segments) {
    _columns[seg.column].registered -= seg.end - seg.begin;
  }
  _layout_of_file[file.file] = nullptr;
  _layouts.erase(it);
  refresh_max_rank();

  // Segments are sorted, so the released chunks come out in ascending order; merge touching ones.
  auto const chunk = static_cast<std::int64_t>(_config.chunk_bytes);
  for (auto const& [f, c] : released) {
    auto const begin = static_cast<std::int64_t>(c) * chunk;
    if (!ranges.empty() && ranges.back().offset() + ranges.back().size() == begin) {
      ranges.back() = byte_range(ranges.back().offset(), ranges.back().size() + chunk);
    } else if (ranges.size() < ranges.capacity()) {
      ranges.emplace_back(begin, chunk);
    }
  }
  return ranges;
}

column_admission::replacement column_admission::replacement_victims(
  std::uint32_t column,
  layout const& file,
  std::uint64_t first,
  std::uint64_t last,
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
  std::map<file_chunk, std::uint32_t> dropped;
  std::uint64_t freed  = 0;
  std::uint64_t needed = uncovered_bytes(file, first, last);
  replacement result;
  for (auto const victim : candidates) {
    for (auto const piece : _columns[victim].admitted_pieces) {
      auto const f          = static_cast<std::uint32_t>(piece & 0xffffffffU);
      auto const& victim_of = *_layout_of_file[f];
      auto const [lo, hi]   = piece_chunks(victim_of, static_cast<std::uint32_t>(piece >> 32));
      for (auto c = lo; c <= hi; ++c) {
        if (++dropped[{f, c}] != refs(victim_of, c)) { continue; }
        freed += _config.chunk_bytes;
        if (f == file.file && c >= first && c <= last) {
          needed += _config.chunk_bytes;  // the new piece covers it again
        } else {
          result.released.emplace_back(f, c);
        }
      }
    }
    result.victims.push_back(victim);
    if (_admitted_total - freed + needed <= _config.budget_bytes) { return result; }
  }
  return {};
}

bool column_admission::admit(std::uint32_t segment,
                             layout& file,
                             std::span<std::uint32_t const> in_read,
                             std::vector<file_chunk>& released)
{
  auto const key = key_of(segment, file.file);
  if (_admitted.contains(key)) { return true; }
  auto const column   = file.segments[segment].column;
  auto const [lo, hi] = piece_chunks(file, segment);
  // Counted before anything is sized by it, so a corrupt column chunk size costs nothing.
  if (hi - lo + 1 > _config.budget_bytes / _config.chunk_bytes) { return false; }
  replacement plan;
  if (_admitted_total + uncovered_bytes(file, lo, hi) > _config.budget_bytes) {
    plan = replacement_victims(column, file, lo, hi, in_read);
    if (plan.victims.empty()) { return false; }
  }

  // Allocate all the bookkeeping before changing any count, so that an allocation failure leaves
  // the policy as it was. A reference count entry of 0 means the same as no entry.
  for (auto c = lo; c <= hi; ++c) {
    file.chunk_refs.try_emplace(c, 0);
  }
  decltype(_admitted) staged;
  staged.try_emplace(key, 0);
  auto node = staged.extract(key);
  _admitted.reserve(_admitted.size() + 1);
  auto& state = _columns[column];
  state.admitted_pieces.reserve(state.admitted_pieces.size() + 1);
  released.reserve(released.size() + plan.released.size());

  // Nothing below allocates.
  for (auto const victim : plan.victims) {
    release(victim);
  }
  auto const bytes = uncovered_bytes(file, lo, hi);
  for (auto c = lo; c <= hi; ++c) {
    ++file.chunk_refs.find(c)->second;
  }
  node.mapped() = bytes;
  _admitted.insert(std::move(node));
  state.admitted_pieces.push_back(key);
  state.admitted_footprint += bytes;
  _admitted_total += bytes;
  released.insert(released.end(), plan.released.begin(), plan.released.end());
  return true;
}

std::pair<std::vector<column_admission::segment>::const_iterator,
          std::vector<column_admission::segment>::const_iterator>
column_admission::overlapping(layout const& file, std::uint64_t offset, std::uint64_t end)
{
  auto const& segments = file.segments;
  // Segments do not overlap, so they are sorted by end as well as by start.
  auto const first =
    std::ranges::upper_bound(segments, offset, std::less{}, [](segment const& s) { return s.end; });
  auto const last = std::ranges::lower_bound(
    first, segments.end(), end, std::less{}, [](segment const& s) { return s.begin; });
  return {first, last};
}

void column_admission::record(std::string const& path,
                              std::uint64_t offset,
                              std::uint64_t size,
                              std::uint64_t object_bytes)
{
  if (!fits_offset(offset, size) || !fits_offset(object_bytes, 0)) {
    throw std::invalid_argument("column_admission: read range overflows");
  }
  auto const end = std::min(offset + size, object_bytes);
  if (offset >= end) { return; }
  std::lock_guard lock(_mutex);
  auto const it = _layouts.find(path);
  if (it == _layouts.end()) { return; }
  auto const [first, last] = overlapping(it->second, offset, end);
  for (auto seg = first; seg != last; ++seg) {
    auto const begin = std::max(offset, seg->begin);
    auto const stop  = std::min(end, seg->end);
    if (stop > begin) { request(seg->column, begin, stop); }
  }
}

admission_advice column_admission::advise(std::string const& path,
                                          std::uint64_t offset,
                                          std::uint64_t size,
                                          std::uint64_t object_bytes,
                                          released_fn const& on_released)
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
      auto& file               = it->second;
      auto const [first, last] = overlapping(file, offset, end);
      // Columns this read admitted, which a later column of the same read must not replace. The
      // vectors are sized first, so that nothing allocates once a column has been admitted.
      auto const n_segments = static_cast<std::size_t>(last - first);
      std::vector<std::uint32_t> in_read;
      in_read.reserve(n_segments);
      wanted.reserve(n_segments);
      advice.ranges.reserve(n_segments);
      std::vector<file_chunk> released;
      for (auto seg = first; seg != last; ++seg) {
        auto const begin = std::max(offset, seg->begin);
        auto const stop  = std::min(end, seg->end);
        if (stop <= begin) { continue; }
        auto& col = _columns[seg->column];
        request(seg->column, begin, stop);
        auto const index = static_cast<std::uint32_t>(seg - file.segments.begin());
        if (admit(index, file, in_read, released)) {
          if (std::ranges::find(in_read, seg->column) == in_read.end()) {
            in_read.push_back(seg->column);
          }
          wanted.emplace_back(static_cast<std::int64_t>(begin),
                              static_cast<std::int64_t>(stop - begin));
          col.admitted += stop - begin;
          advice.eviction_priority = std::max(advice.eviction_priority, priority(seg->column));
        } else {
          col.refused += stop - begin;
        }
      }
      // Group the released chunks by file, as chunk-aligned ranges, merging touching ones. The
      // admissions above are already made, and the list is only a hint for the cache, so failing
      // to build it drops the hint instead of failing the read.
      try {
        std::ranges::sort(released);
        for (auto const& [f, c] : released) {
          auto const begin = static_cast<std::int64_t>(c * chunk);
          auto const& name = *_layout_of_file[f]->path;
          if (advice.released.empty() || advice.released.back().path != name) {
            advice.released.push_back({name, {}});
          }
          auto& ranges = advice.released.back().ranges;
          if (!ranges.empty() && ranges.back().offset() + ranges.back().size() == begin) {
            ranges.back() = byte_range(ranges.back().offset(),
                                       ranges.back().size() + static_cast<std::int64_t>(chunk));
          } else {
            ranges.emplace_back(begin, static_cast<std::int64_t>(chunk));
          }
        }
      } catch (std::bad_alloc const&) {
        advice.released.clear();
      }
      // Under the lock: another read could otherwise admit a released chunk again, and raise its
      // priority, before this one lowers it.
      if (on_released) {
        for (auto const& file_ranges : advice.released) {
          try {
            on_released(file_ranges.path, file_ranges.ranges);
          } catch (...) {  // a hint: the admissions above stand
          }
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
    out.push_back({.table              = col.table,
                   .column             = col.column,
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
