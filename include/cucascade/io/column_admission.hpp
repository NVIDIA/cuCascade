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

#include <cucascade/io/byte_range.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cucascade::io {

/// Default size of one cache chunk, in bytes. 256 KiB measured best on S3: smaller chunks cost more
/// in per-chunk bookkeeping than they save in padding.
inline constexpr std::size_t default_cache_chunk_bytes = 256UL << 10;

/// Settings of a @ref column_admission policy.
struct column_admission_config {
  /// Cache footprint, in bytes, that admitted columns may fill. Footprints are counted in whole
  /// cache chunks, because a column chunk that ends mid-chunk still occupies the whole chunk. A
  /// chunk that two admitted columns share is counted once.
  std::size_t budget_bytes{0};

  /// Size of one cache chunk (see @c cache::fs_cache::chunk_size), used to count footprints and to
  /// widen advised
  /// ranges to whole chunks: a cached chunk cannot be widened later, so a partly filled one makes
  /// the neighbouring range miss on every repeat.
  std::size_t chunk_bytes{default_cache_chunk_bytes};

  /// A column replaces the lowest-ranked admitted column only if its rank exceeds that column's
  /// rank by this factor, so near-equal columns do not displace each other.
  double rank_margin{1.5};

  /// Column chunks smaller than this are not registered, as empty ones are not. An @c
  /// advising_reader takes it as the smallest read it advises, so such chunks could never be
  /// cached, and counting their bytes as registered but never requested would rank their columns
  /// below how often they are read. 0 registers every non-empty chunk.
  std::size_t min_chunk_bytes{0};
};

/// Chunk-aligned ranges of one file whose cache chunks no admitted piece covers any more.
struct released_ranges {
  std::string path;                ///< object path the file was registered under
  std::string version;             ///< the version its layout describes (see @c adopt_version)
  std::vector<byte_range> ranges;  ///< chunk-aligned; may run past the end of the object
};

/// The layout a version switch forgot (see @c column_admission::adopt_version).
struct forgotten_layout {
  std::string version;               ///< the version the forgotten layout described
  std::vector<byte_range> released;  ///< as @c column_admission::forget_layout returns
};

/// What the cache should keep of one read.
struct admission_advice {
  /// Chunk-aligned ranges to advise to the cache. Empty if the read should bypass the cache.
  std::vector<byte_range> ranges;

  /// Eviction priority of the chunks in @ref ranges (see @c
  /// cache::cached_chunk::eviction_priority). It is per read, not per column: a read that spans
  /// several admitted columns gives all of its chunks the highest priority among them, and since a
  /// chunk's priority is never lowered, a colder column read together with a hotter one keeps the
  /// hotter one's priority.
  std::uint8_t eviction_priority{0};

  /// Chunks that columns replaced by this read had admitted and that nothing admitted covers now.
  /// They keep the priority of their last read until it is lowered (see @c
  /// cache::fs_cache::lower_eviction_priority); otherwise the evictor reclaims the newly admitted
  /// chunks first. @ref column_admission::advise passes them to its @c on_released callback.
  std::vector<released_ranges> released;

  /// How many times the policy had released chunks when it gave this advice. @ref
  /// column_admission::settle compares it to find releases that came after.
  std::uint64_t epoch{0};
};

/// Per-column accounting, in bytes.
struct column_stats {
  std::string table;            ///< the table the column belongs to
  std::string column;           ///< the column's name
  std::uint64_t registered{0};  ///< size of the column in every registered file
  std::uint64_t requested{0};   ///< bytes of the column that reads asked for
  std::uint64_t admitted{0};    ///< requested bytes the policy asked the cache to keep
  std::uint64_t refused{0};     ///< requested bytes the policy left uncached
  /// Cache footprint charged to the column when its pieces were admitted. A chunk that an earlier
  /// admitted piece already held is charged to that piece alone, and stays charged to nobody else
  /// when that piece is released, so the sum over columns can be below the footprint in use.
  std::uint64_t admitted_footprint{0};
  double rank{0.0};  ///< requested / registered: how often the column is read in full
};

/**
 * @brief Column-aware admission for the parquet reads of a cache that cannot hold everything.
 *
 * The cache keeps a chunk only if some request advised it, and evicts oldest-first. A scan that
 * reads many columns, only a few of which every query shares, would fill the cache with data that
 * is read once. This policy decides which column chunks of a read to advise, and at which
 * eviction priority, from how often each column has been read so far.
 *
 * Callers register the byte ranges of every column chunk of a file with @ref register_layout (from
 * the parquet footer), then pass every read to @ref advise, or to @ref record if it will not be
 * advised. A column's rank is the bytes of it that reads asked for divided by the bytes
 * registered, that is how often it is read in full. Admitted chunks get an eviction priority from
 * 1 to 250 in proportion to their column's rank relative to the highest rank, so the most-read
 * column is always evicted last.
 *
 * A piece is one column chunk: one column of one row group of one file, so a read that row-group
 * pruning narrows is charged only for the row groups it reads. Admission is sticky: a piece that
 * was admitted stays admitted, because the cache's oldest-first eviction would otherwise evict hot
 * chunks when the policy changed its mind. A new piece is admitted while the admitted footprint
 * fits @ref column_admission_config::budget_bytes. When it does not, a column replaces admitted
 * columns that it ranks clearly above (by @ref column_admission_config::rank_margin),
 * lowest-ranked first, as many as the piece needs to fit; the advice lists the chunks they
 * released. If even all of those would not make room, nothing is replaced. A column that the same
 * read admitted is never replaced by it.
 *
 * An object that can be overwritten has versions (@c io_object::identity_cache_key for a strong
 * tag). The policy records the current version of each path (@ref adopt_version), and a layout
 * describes the version that was current when it was registered; one registered before any version
 * was recorded describes the first version recorded. A read of another version is neither advised
 * nor counted, and the version switch, the layout it forgets and the reads it turns away are
 * ordered by the policy's lock. A path without a recorded version accepts reads of any version.
 *
 * Thread-safe.
 */
class column_admission {
 public:
  /// Called with chunks a replacement released, and the version of the file they belong to, while
  /// the policy's lock is held, so no other read can admit them again before they are handled. Must
  /// not call back into the policy.
  using released_fn = std::function<void(
    std::string const& path, std::string const& version, std::span<byte_range const>)>;

  explicit column_admission(column_admission_config config);

  /// @ref column_admission_config::min_chunk_bytes.
  [[nodiscard]] std::size_t min_chunk_bytes() const noexcept { return _config.min_chunk_bytes; }

  /**
   * @brief Record @p version as the current version of @p path, if @p is_current, called under the
   * policy's lock, still holds. If a layout of another version is registered, it is forgotten as by
   * @ref forget_layout; a layout registered before any version was recorded describes @p version.
   *
   * @p is_current lets the caller check, in the same critical section, that the handle it opened
   * is still the newest one, so that an older handle that reaches here late does not replace the
   * version a newer open recorded. It must not call back into the policy. Does nothing if @p
   * version is already current.
   *
   * @return The layout that was forgotten, whose chunks the caller should lower; empty if none.
   */
  forgotten_layout adopt_version(std::string const& path,
                                 std::string const& version,
                                 std::function<bool()> const& is_current);

  /**
   * @brief Register the column chunks of one file. Registering a path again has no effect.
   *
   * The layout describes the version of @p path that is current (see @ref adopt_version). The
   * caller should have read the footer through a handle of that version.
   *
   * @param path Object path of the file.
   * @param table Name shared by the files of one table; columns are ranked across a table.
   * @param columns Column names.
   * @param column_of_chunk For each column chunk, its index into @p columns.
   * @param offsets For each column chunk, its byte offset in the file.
   * @param sizes For each column chunk, its size in bytes. Empty column chunks, and those smaller
   * than @ref column_admission_config::min_chunk_bytes, are ignored.
   * @throws std::invalid_argument If the arrays differ in length, a column index is out of range,
   * a column chunk's end does not fit in a signed 64-bit offset, or two non-empty column chunks
   * overlap. Nothing is registered then.
   */
  void register_layout(std::string const& path,
                       std::string const& table,
                       std::vector<std::string> const& columns,
                       std::span<std::uint32_t const> column_of_chunk,
                       std::span<std::uint64_t const> offsets,
                       std::span<std::uint64_t const> sizes);

  /// Whether @ref register_layout has seen @p path.
  [[nodiscard]] bool has_layout(std::string const& path) const;

  /**
   * @brief Forget the layout of @p path if it describes @p version, for example because a read
   * found that version overwritten, so that the next @ref register_layout of it takes effect. If
   * @p version is the current version of @p path, no version is current afterwards.
   *
   * Its admitted pieces are released and its column chunks no longer count towards their columns'
   * ranks. A layout of another version, which a newer open registered, is kept.
   *
   * @return The chunk-aligned ranges of the file whose chunks no admitted piece covers any more,
   * whose eviction priority the caller should lower. Empty if no layout of @p version of @p path is
   * registered.
   */
  std::vector<byte_range> forget_layout(std::string const& path, std::string const& version = {});

  /**
   * @brief Decide what the cache should keep of the read [@p offset, @p offset + @p size) of @p
   * path.
   *
   * The read is first clipped to the object; an empty read gets no advice. For a registered file
   * the read is split by column, each column is admitted or refused, and the admitted parts are
   * returned. For an unregistered file the whole read is advised if its chunks fit in the part of
   * the budget that admitted columns leave free, and nothing otherwise.
   *
   * @param object_bytes Size of the object, to clip the read and the chunk-aligned ranges.
   * @param on_released Called, under the policy's lock, for each file whose chunks this read's
   * replacements released (see @ref admission_advice::released). May be null.
   * @param version The version of @p path the read is of. A read of a version other than the
   * current one gets no advice.
   * @throws std::invalid_argument If the read's end or @p object_bytes does not fit in a signed
   * 64-bit offset.
   */
  [[nodiscard]] admission_advice advise(std::string const& path,
                                        std::uint64_t offset,
                                        std::uint64_t size,
                                        std::uint64_t object_bytes,
                                        released_fn const& on_released = {},
                                        std::string const& version     = {});

  /**
   * @brief Lower what was released between @p advice and now, after the caller raised the
   * priority of the advised chunks.
   *
   * A caller raises the chunks of its advice after @ref advise returns, outside the policy's lock,
   * so a replacement made by another read in between can release them first and have its lowering
   * undone. If chunks were released since @p advice was made, this passes to @p on_released, under
   * the lock, the chunks of @p advice.ranges that no admitted piece covers now. Otherwise it does
   * nothing, without taking the lock.
   *
   * @param path, version As passed to @ref advise for @p advice.
   */
  void settle(std::string const& path,
              admission_advice const& advice,
              released_fn const& on_released,
              std::string const& version = {});

  /**
   * @brief Count the read [@p offset, @p offset + @p size) of @p path towards its columns' ranks
   * without advising it, for a read too small to be worth caching. Clipped to @p object_bytes.
   * A read of a version other than the current one is not counted.
   *
   * @throws std::invalid_argument As @ref advise.
   */
  void record(std::string const& path,
              std::uint64_t offset,
              std::uint64_t size,
              std::uint64_t object_bytes,
              std::string const& version = {});

  /// Per-column accounting, one entry per column seen.
  [[nodiscard]] std::vector<column_stats> stats() const;

 private:
  /// A piece is one column chunk of one file: (segment << 32) | file.
  using piece_key = std::uint64_t;
  /// (table, column): kept apart, so that names containing '/' cannot collide.
  using column_key = std::pair<std::string, std::string>;
  /// A cache chunk of a file: (file, chunk index).
  using file_chunk = std::pair<std::uint32_t, std::uint64_t>;

  struct segment {
    std::uint64_t begin;
    std::uint64_t end;
    std::uint32_t column;  // index into _columns
  };
  struct layout {
    std::uint32_t file;             // index of the file in registration order
    std::string const* path;        // the map key this layout is stored under
    std::string version;            // the version of the file it describes
    std::vector<segment> segments;  // non-empty, sorted by offset, not overlapping
    /// For each cache chunk of the file that a piece was ever admitted on, how many admitted pieces
    /// cover it. Sparse, so a footer with a huge offset does not size anything by it.
    std::unordered_map<std::uint64_t, std::uint32_t> chunk_refs;
  };
  struct column_state {
    std::string table;
    std::string column;
    std::uint64_t registered{0};
    std::uint64_t requested{0};
    std::uint64_t admitted{0};
    std::uint64_t refused{0};
    std::uint64_t admitted_footprint{0};
    std::vector<piece_key> admitted_pieces;
  };

  /// The admitted columns that admitting a piece would replace, lowest rank first, and the chunks
  /// that replacing them releases.
  struct replacement {
    std::vector<std::uint32_t> victims;
    std::vector<file_chunk> released;
  };

  [[nodiscard]] static piece_key key_of(std::uint32_t segment, std::uint32_t file) noexcept;
  [[nodiscard]] double rank(std::uint32_t column) const;
  /// The eviction priority of a chunk of @p column.
  [[nodiscard]] std::uint8_t priority(std::uint32_t column) const;
  /// Count [@p begin, @p end) of @p column as requested.
  void request(std::uint32_t column, std::uint64_t begin, std::uint64_t end) noexcept;
  /// Recompute the highest rank, which falls when a registration adds bytes to a column.
  void refresh_max_rank() noexcept;
  /// How many admitted pieces of @p file cover @p chunk.
  [[nodiscard]] static std::uint32_t refs(layout const& file, std::uint64_t chunk);
  /// The first and last cache chunk of @p file that @p segment touches.
  [[nodiscard]] std::pair<std::uint64_t, std::uint64_t> piece_chunks(layout const& file,
                                                                     std::uint32_t segment) const;
  /// Bytes of the chunks [@p first, @p last] that no admitted piece of @p file covers yet.
  [[nodiscard]] std::uint64_t uncovered_bytes(layout const& file,
                                              std::uint64_t first,
                                              std::uint64_t last) const;
  /// Drop the admitted piece @p piece; append to @p released, whose capacity the caller reserved,
  /// the chunks no admitted piece covers any more. Returns the bytes the piece was charged.
  std::uint64_t drop_piece(piece_key piece, std::vector<file_chunk>* released) noexcept;
  /// Stop counting the pieces of @p column against the budget.
  void release(std::uint32_t column) noexcept;
  /// The admitted columns that admitting the chunks [@p first, @p last] of @p file for @p column
  /// would replace, or none if they cannot make room. Columns in @p in_read are kept.
  [[nodiscard]] replacement replacement_victims(std::uint32_t column,
                                                layout const& file,
                                                std::uint64_t first,
                                                std::uint64_t last,
                                                std::span<std::uint32_t const> in_read) const;
  /// Admit the piece (@p segment, @p file), replacing lower-ranked columns if the budget needs it,
  /// and append the chunks that released to @p released.
  bool admit(std::uint32_t segment,
             layout& file,
             std::span<std::uint32_t const> in_read,
             std::vector<file_chunk>& released);
  /// The segments of @p file that [@p offset, @p end) overlaps.
  [[nodiscard]] static std::pair<std::vector<segment>::const_iterator,
                                 std::vector<segment>::const_iterator>
  overlapping(layout const& file, std::uint64_t offset, std::uint64_t end);
  /// Whether @p version is the current version of @p path, or no version of it is recorded.
  [[nodiscard]] bool is_current(std::string const& path, std::string const& version) const;
  /// Whether @p file describes @p version: it was registered for it, or it was registered before
  /// any version of its path was recorded and none is recorded yet.
  [[nodiscard]] bool describes(layout const& file, std::string const& version) const;
  /// Forget the layout at @p it, as @ref forget_layout does.
  std::vector<byte_range> forget(std::unordered_map<std::string, layout>::iterator it);
  /// Group @p chunks by file into chunk-aligned ranges, merging touching ones, and pass each file's
  /// to @p on_released. Returns how many files' hints were dropped because grouping or the callback
  /// threw, and the message of the first failure.
  std::pair<std::size_t, std::string> hand_over(std::vector<file_chunk>& chunks,
                                                std::vector<released_ranges>& out,
                                                released_fn const& on_released) const;

  column_admission_config _config;
  mutable std::mutex _mutex;
  std::unordered_map<std::string, layout> _layouts;
  /// The current version of each path that has one (see @ref adopt_version).
  std::unordered_map<std::string, std::string> _current_version;
  /// How many times chunks were released, for @ref settle. Written under the lock.
  std::atomic<std::uint64_t> _release_epoch{0};
  std::map<column_key, std::uint32_t> _column_ids;
  std::vector<column_state> _columns;
  std::vector<layout*> _layout_of_file;  // by file index; the map's nodes do not move; null once
                                         // forgotten
  std::unordered_map<piece_key, std::uint64_t> _admitted;  // admitted piece -> bytes it was charged
  std::uint64_t _admitted_total{0};
  double _max_rank{0.0};
};

}  // namespace cucascade::io
