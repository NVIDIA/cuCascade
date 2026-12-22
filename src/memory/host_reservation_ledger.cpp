/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cucascade/error.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/host_reservation_ledger.hpp>

#include <rmm/error.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <format>
#include <limits>
#include <mutex>
#include <optional>
#include <source_location>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace cucascade {
namespace memory {

namespace {

/**
 * @brief The largest byte count @c reserved_arena::size() [int64_t] can represent; larger
 * reservations stay exact in the ledger and saturate @c size() here rather than wrapping negative.
 */
[[nodiscard]] constexpr std::int64_t clamp_arena_size(std::size_t bytes) noexcept
{
  constexpr auto max_i64 = static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());
  return static_cast<std::int64_t>(std::min(bytes, max_i64));
}

/**
 * @brief What @c reserve() does when the requested bytes do not fit under @c mem_limit.
 */
enum class reserve_mode {
  EXACT,  ///< Refuse the reservation.
  UP_TO   ///< Reserve the room that is left.
};

/**
 * @brief Formats and delivers an error record on a stack buffer so @c credit() never allocates on
 * the heap (to guarantee noexcept).
 */
template <typename... Args>
void log_credit_error(std::source_location const location,
                      std::format_string<Args...> fmt,
                      Args&&... args) noexcept
{
#if CUCASCADE_MIN_LOG_LEVEL <= 4
  if (!cucascade::log::is_enabled(cucascade::log::level::error)) { return; }
  try {
    std::array<char, 256> buf{};
    auto const res = std::format_to_n(buf.data(), buf.size(), fmt, std::forward<Args>(args)...);
    auto const len = std::min(buf.size(), static_cast<std::size_t>(res.out - buf.data()));
    cucascade::log::detail::deliver(
      cucascade::log::level::error, location, std::string_view{buf.data(), len});
  } catch (...) {
  }
#else
  CUCASCADE_LOG_NOOP(fmt, std::forward<Args>(args)...);
  (void)location;
#endif
}

}  // namespace

//===----------------------------------------------------------------------===//
// host_reservation_ledger::allocation_state
//===----------------------------------------------------------------------===//

/**
 * @brief Shared reservation and charge state for one @c reserved_arena, guarded by the owning
 * ledger's mutex (except @c ledger() / @c shared_ledger(), which are immutable).
 *
 * Retained by both the live @c arena and every @c charge_token minted for it. While the arena is
 * live its reserved size is @c S and this state contributes @c max(S, A) to the ledger's counter;
 * releasing the arena sets @c _reserved_bytes to 0 so any remaining charged bytes @c A stay
 * counted until credited through a @c charge_token.
 */
struct host_reservation_ledger::allocation_state {
  allocation_state(std::shared_ptr<impl> owner, std::size_t reserved) noexcept
    : _ledger(std::move(owner)), _reserved_bytes(reserved)
  {
  }

  [[nodiscard]] impl const* ledger() const noexcept { return _ledger.get(); }

  [[nodiscard]] std::shared_ptr<impl> const& shared_ledger() const noexcept { return _ledger; }

  [[nodiscard]] std::size_t reserved_bytes() const noexcept { return _reserved_bytes; }

  [[nodiscard]] std::size_t allocated_bytes() const noexcept { return _allocated_bytes; }

  void set_reserved_bytes(std::size_t bytes) noexcept { _reserved_bytes = bytes; }

  [[nodiscard]] std::size_t counted_bytes() const noexcept
  {
    return std::max(_reserved_bytes, _allocated_bytes);
  }

  /**
   * @brief Returns the reserved bytes not covered by charges, which releasing the arena takes off
   * the counter.
   */
  [[nodiscard]] std::size_t unused_bytes() const noexcept
  {
    return counted_bytes() - _allocated_bytes;
  }

  /**
   * @brief Returns how much the counter would be raised by charging @p bytes; @c
   * _allocated_bytes + @p bytes must not overflow @c std::size_t.
   */
  [[nodiscard]] std::size_t charge_increase(std::size_t bytes) const noexcept
  {
    assert(bytes <= std::numeric_limits<std::size_t>::max() - _allocated_bytes);
    return std::max(_reserved_bytes, _allocated_bytes + bytes) - counted_bytes();
  }

  void add_charge(std::size_t bytes) noexcept { _allocated_bytes += bytes; }

  /**
   * @brief Takes @p bytes off the charged bytes and returns how much that lowers the counter.
   */
  [[nodiscard]] std::size_t remove_charge(std::size_t bytes) noexcept
  {
    assert(bytes <= _allocated_bytes);
    auto const before = counted_bytes();
    _allocated_bytes -= bytes;
    return before - counted_bytes();
  }

  /**
   * @brief Returns how much growing the reservation to @p new_size would raise the counter.
   *
   * Bytes already charged past the reservation are counted, so growing over them adds nothing.
   */
  [[nodiscard]] std::size_t growth_increase(std::size_t new_size) const noexcept
  {
    return std::max(new_size, _allocated_bytes) - counted_bytes();
  }

  /**
   * @brief Shrinks the reservation to the charged bytes and returns the bytes released.
   */
  [[nodiscard]] std::size_t shrink_to_charged() noexcept
  {
    auto const unused = unused_bytes();
    _reserved_bytes -= unused;
    return unused;
  }

 private:
  std::shared_ptr<impl> const _ledger;
  std::size_t _reserved_bytes;
  std::size_t _allocated_bytes{0};
};

//===----------------------------------------------------------------------===//
// host_reservation_ledger::impl
//===----------------------------------------------------------------------===//

/**
 * @brief The state shared by every @c host_reservation_ledger handle.
 *
 * One mutex guards @c _accounting, @c _active_notifier, and the @c allocation_state of every
 * reservation. A reservation of size S with A bytes charged under it adds max(S, A) to the counter:
 * the bytes inside the reservation are counted once, and only the overflow past it is added.
 */
class host_reservation_ledger::impl : public std::enable_shared_from_this<impl> {
 public:
  class arena;

 private:
  /**
   * @brief Concrete, unsynchronized admission and byte-counter transitions for one ledger.
   *
   * Accessed under @c impl::_mutex (except immutable @c mem_limit()). Kept free of pool handles,
   * mutexes, and notification channels so accounting invariants stay localized in one place.
   */
  class reservation_accounting {
   public:
    struct credit_result {
      std::size_t counted_decrease{0};
      std::optional<std::size_t> clamped_to{};
    };

    reservation_accounting(std::size_t capacity, std::size_t mem_limit)
      : _capacity(capacity), _mem_limit(mem_limit)
    {
      if (_mem_limit == 0 || _mem_limit > _capacity) {
        CUCASCADE_FAIL("host_reservation_ledger: mem_limit must be between 1 and the pool's " +
                       std::to_string(_capacity) + " bytes, got " + std::to_string(_mem_limit));
      }
    }

    [[nodiscard]] std::size_t counted_bytes() const noexcept { return _counted_bytes; }

    [[nodiscard]] std::size_t reserved_bytes() const noexcept { return _reserved_bytes; }

    [[nodiscard]] std::size_t active_reservations() const noexcept { return _active_reservations; }

    [[nodiscard]] bool is_active() const noexcept
    {
      return _counted_bytes > 0 || _active_reservations > 0;
    }

    [[nodiscard]] std::size_t available_memory(std::size_t pool_allocated_bytes) const noexcept
    {
      auto const in_use = std::min(_capacity, std::max(_counted_bytes, pool_allocated_bytes));
      return _capacity - in_use;
    }

    void validate_reserve_size(std::size_t bytes, reserve_mode mode) const
    {
      if (mode == reserve_mode::EXACT && bytes > _mem_limit) {
        CUCASCADE_FAIL("host_reservation_ledger: reservation of " + std::to_string(bytes) +
                       " bytes exceeds the memory limit of " + std::to_string(_mem_limit) +
                       " bytes");
      }
    }

    [[nodiscard]] std::optional<std::size_t> try_admit_reservation(std::size_t bytes,
                                                                   reserve_mode mode) const noexcept
    {
      auto const room = _counted_bytes >= _mem_limit ? 0 : _mem_limit - _counted_bytes;
      if (mode == reserve_mode::UP_TO) { return std::min(bytes, room); }
      if (bytes <= room) { return bytes; }
      return std::nullopt;
    }

    void commit_reservation(std::size_t granted) noexcept
    {
      _counted_bytes += granted;
      _reserved_bytes += granted;
      ++_active_reservations;
    }

    [[nodiscard]] std::size_t validate_charge(std::size_t bytes,
                                              allocation_state const* state) const
    {
      if (state != nullptr && bytes > _capacity - state->allocated_bytes()) {
        throw_out_of_memory(bytes);
      }
      auto const increase = state != nullptr ? state->charge_increase(bytes) : bytes;
      if (increase > _capacity - _counted_bytes) { throw_out_of_memory(bytes); }
      return increase;
    }

    void commit_charge(std::size_t bytes, std::size_t increase, allocation_state* state) noexcept
    {
      if (state != nullptr) {
        state->add_charge(bytes);
      } else {
        _unreserved_bytes += bytes;
      }
      _counted_bytes += increase;
    }

    [[nodiscard]] credit_result credit(std::size_t bytes, allocation_state* state) noexcept
    {
      credit_result out;
      if (state != nullptr) {
        auto const allocated = state->allocated_bytes();
        assert(bytes <= allocated &&
               "host_reservation_ledger: crediting more bytes than are charged on this token");
        if (bytes > allocated) {
          out.clamped_to       = allocated;
          out.counted_decrease = state->remove_charge(allocated);
        } else {
          out.counted_decrease = state->remove_charge(bytes);
        }
      } else {
        assert(bytes <= _unreserved_bytes &&
               "host_reservation_ledger: crediting more unreserved bytes than are charged");
        if (bytes > _unreserved_bytes) {
          out.clamped_to       = _unreserved_bytes;
          out.counted_decrease = _unreserved_bytes;
          _unreserved_bytes    = 0;
        } else {
          _unreserved_bytes -= bytes;
          out.counted_decrease = bytes;
        }
      }

      assert(out.counted_decrease <= _counted_bytes &&
             "host_reservation_ledger: lowering the counter below 0");
      _counted_bytes -= out.counted_decrease;
      return out;
    }

    [[nodiscard]] bool grow(allocation_state& state, std::size_t additional_bytes) noexcept
    {
      if (additional_bytes == 0) { return true; }
      if (additional_bytes > _mem_limit - state.reserved_bytes()) { return false; }
      auto const new_size = state.reserved_bytes() + additional_bytes;
      auto const increase = state.growth_increase(new_size);
      // Refuse growth whenever the counter exceeds _mem_limit (even when increase == 0) so
      // temporary capacity-bounded overflow charges cannot be laundered into permanent reservations
      // whose sum exceeds _mem_limit once the overflow blocks are credited back.
      if (_counted_bytes > _mem_limit || increase > _mem_limit - _counted_bytes) { return false; }
      state.set_reserved_bytes(new_size);
      _counted_bytes += increase;
      _reserved_bytes += additional_bytes;
      return true;
    }

    [[nodiscard]] std::size_t shrink(allocation_state& state) noexcept
    {
      auto const freed = state.shrink_to_charged();
      assert(freed <= _counted_bytes && "host_reservation_ledger: lowering the counter below 0");
      assert(freed <= _reserved_bytes &&
             "host_reservation_ledger: lowering reserved bytes below 0");
      _counted_bytes -= freed;
      _reserved_bytes -= freed;
      return freed;
    }

    [[nodiscard]] std::size_t release(allocation_state& state) noexcept
    {
      auto const unused   = state.unused_bytes();
      auto const reserved = state.reserved_bytes();
      state.set_reserved_bytes(0);
      assert(unused <= _counted_bytes && "host_reservation_ledger: lowering the counter below 0");
      assert(reserved <= _reserved_bytes &&
             "host_reservation_ledger: lowering reserved bytes below 0");
      assert(_active_reservations >= 1 &&
             "host_reservation_ledger: lowering active reservations below 0");
      _counted_bytes -= unused;
      _reserved_bytes -= reserved;
      --_active_reservations;
      return unused;
    }

   private:
    [[noreturn]] void throw_out_of_memory(std::size_t bytes) const
    {
      throw rmm::out_of_memory{"host_reservation_ledger: charging " + std::to_string(bytes) +
                               " bytes would exceed the capacity of " + std::to_string(_capacity) +
                               " bytes; " + std::to_string(_counted_bytes) + " bytes are counted"};
    }

    std::size_t const _capacity;
    std::size_t const _mem_limit;
    std::size_t _counted_bytes{
      0};  ///< The total number of bytes counted (reserved + overflow + unreserved).
    std::size_t _reserved_bytes{0};       ///< The total number of bytes reserved.
    std::size_t _unreserved_bytes{0};     ///< Bytes charged outside any reservation.
    std::size_t _active_reservations{0};  ///< The number of active reservations (arenas).
  };

 public:
  impl(pinned_host_pool_memory_resource pool,
       std::size_t mem_limit,
       std::shared_ptr<notification_channel> channel)
    : _pool(std::move(pool)),
      _channel(std::move(channel)),
      _accounting(_pool.max_pool_bytes(), mem_limit)
  {
  }

  [[nodiscard]] pinned_host_pool_memory_resource const& pool() const noexcept { return _pool; }

  std::unique_ptr<reserved_arena> reserve(std::size_t bytes,
                                          std::unique_ptr<event_notifier> on_release,
                                          reserve_mode mode);
  [[nodiscard]] charge_token token_for(reserved_arena* reservation) const;
  void charge(std::size_t bytes, charge_token const& token);
  void credit(std::size_t bytes, charge_token const& token) noexcept;
  bool grow(arena& target, std::size_t additional_bytes);
  void shrink(arena& target) noexcept;
  void release(allocation_state& state) noexcept;

  [[nodiscard]] std::size_t total_reserved_bytes() const noexcept
  {
    std::scoped_lock lock(_mutex);
    return _accounting.reserved_bytes();
  }

  [[nodiscard]] std::size_t active_reservation_count() const noexcept
  {
    std::scoped_lock lock(_mutex);
    return _accounting.active_reservations();
  }

  [[nodiscard]] std::size_t counted_bytes() const noexcept
  {
    std::scoped_lock lock(_mutex);
    return _accounting.counted_bytes();
  }

  [[nodiscard]] std::size_t available_memory() const noexcept
  {
    CUCASCADE_FUNC_RANGE();
    auto const pool_allocated = _pool.allocated_bytes();
    std::scoped_lock lock(_mutex);
    return _accounting.available_memory(pool_allocated);
  }

 private:
  /**
   * @brief Packs the count of in-flight lock-free @c post() calls (upper bits) and a deferred-idle
   * flag (bit 0) into one atomic word so decrease paths never nest @c channel._mutex under
   * @c impl::_mutex and never heap-allocate.
   */
  class post_state {
   public:
    static constexpr std::uint64_t idle_pending_bit    = 1;
    static constexpr std::uint64_t in_flight_increment = 2;

    /// @brief Records the start of a lock-free @c post() call (called under @c impl::_mutex).
    void begin_post() noexcept { _bits.fetch_add(in_flight_increment, std::memory_order_acq_rel); }

    /**
     * @brief Records completion of an in-flight @c post() call and returns @c true if this was the
     * last in-flight post while an idle release was pending.
     */
    [[nodiscard]] bool end_post_needs_idle_release() noexcept
    {
      auto const prev = _bits.fetch_sub(in_flight_increment, std::memory_order_acq_rel);
      return prev == (in_flight_increment | idle_pending_bit);
    }

    /**
     * @brief Marks idle release pending if any @c post() call is still in flight.
     *
     * Must be called under @c impl::_mutex. Returns @c true when at least one post is still in
     * flight (leaving @c idle_pending_bit set for the last draining poster), or @c false when no
     * post is in flight (clearing @c idle_pending_bit and synchronizing-with the last poster's
     * release).
     */
    [[nodiscard]] bool defer_idle_if_in_flight() noexcept
    {
      if (_bits.load(std::memory_order_acquire) == 0) { return false; }
      auto const prev = _bits.fetch_or(idle_pending_bit, std::memory_order_acq_rel);
      if ((prev >> 1) == 0) {
        _bits.fetch_and(~idle_pending_bit, std::memory_order_relaxed);
        return false;
      }
      return true;
    }

    /// @brief Clears @c idle_pending_bit if set (called under @c impl::_mutex on reactivation).
    void cancel_idle_pending() noexcept
    {
      if ((_bits.load(std::memory_order_relaxed) & idle_pending_bit) != 0) {
        _bits.fetch_and(~idle_pending_bit, std::memory_order_acq_rel);
      }
    }

    [[nodiscard]] bool has_in_flight() const noexcept
    {
      return (_bits.load(std::memory_order_acquire) >> 1) != 0;
    }

    void clear_idle_pending_relaxed() noexcept
    {
      _bits.fetch_and(~idle_pending_bit, std::memory_order_relaxed);
    }

   private:
    std::atomic<std::uint64_t> _bits{0};
  };

  /// @brief Notification work decided under @c _mutex and executed after releasing @c _mutex.
  struct decrease_notification {
    event_notifier to_release;
    event_notifier const* pinned_notifier{nullptr};
    bool post_on_release{false};
  };

  /**
   * @brief Returns @p candidate as an arena of this ledger, or null if it is not one.
   */
  [[nodiscard]] arena* own_arena(reserved_arena* candidate) const noexcept;

  /**
   * @brief Decides under @c _mutex how to notify or release @c _active_notifier after a decrease.
   */
  [[nodiscard]] decrease_notification plan_decrease_notification(
    std::size_t counted_decrease) noexcept;

  /**
   * @brief Executes @p notification outside @c _mutex, completing any deferred idle release.
   */
  void deliver_decrease_notification(decrease_notification notification) noexcept;

  /**
   * @brief Applies the lowering operation @p compute under @c _mutex, then posts to the channel
   * after releasing @c _mutex whenever @p compute lowered the counted bytes.
   *
   * @param compute A @c noexcept callable, run under @c _mutex, that updates @c _accounting and
   * returns the decrease in counted bytes.
   */
  template <typename Compute>
  void apply_decrease(Compute&& compute) noexcept;

  pinned_host_pool_memory_resource _pool;
  std::shared_ptr<notification_channel> const _channel;

  mutable std::mutex _mutex;
  reservation_accounting _accounting;

  /**
   * @brief Active notifier keeping @c _channel non-IDLE while the ledger is active or draining.
   *
   * Coordinated with @c _post_state so decrease paths never nest @c channel._mutex under @c _mutex
   * and never heap-allocate:
   * - Only a thread holding @c _mutex may mutate @c _active_notifier, increment the in-flight post
   *   count, or set/clear the idle-pending flag.
   * - @c _active_notifier is never moved-from, reset, or overwritten while any post is in flight,
   *   pinning it in place for concurrent lock-free @c post() calls outside @c _mutex.
   * - If the ledger becomes idle while a post is in flight, @c _post_state records an idle-pending
   *   flag so the last draining poster releases @c _active_notifier outside @c _mutex after
   * posting.
   * - Every thread running @c apply_decrease() retains @c std::shared_ptr<impl> (through the
   *   ledger handle or arena), keeping @c _active_notifier alive for the duration of @c post().
   */
  event_notifier _active_notifier;
  post_state _post_state;
};

//===----------------------------------------------------------------------===//
// host_reservation_ledger::impl::arena <reserved_arena>
//===----------------------------------------------------------------------===//

/**
 * @brief A reservation admitted by a @c host_reservation_ledger.
 *
 * Resizing and releasing it go through the ledger.
 */
class host_reservation_ledger::impl::arena final : public reserved_arena {
 public:
  arena(std::size_t bytes,
        std::shared_ptr<allocation_state> state,
        std::unique_ptr<event_notifier> on_release) noexcept
    : reserved_arena(clamp_arena_size(bytes), std::move(on_release)),
      _ledger(state->shared_ledger()),
      _state(std::move(state))
  {
  }

  arena(arena const&)            = delete;
  arena& operator=(arena const&) = delete;
  arena(arena&&)                 = delete;
  arena& operator=(arena&&)      = delete;

  // The base class posts the per-arena notifier after this body has released the reservation.
  ~arena() override { _ledger->release(*_state); }

  bool grow_by(std::size_t additional_bytes) override
  {
    return _ledger->grow(*this, additional_bytes);
  }

  void shrink_to_fit() override { _ledger->shrink(*this); }

  [[nodiscard]] impl const* ledger() const noexcept { return _ledger.get(); }

  [[nodiscard]] std::shared_ptr<allocation_state> const& state() const noexcept { return _state; }

  void sync_size_from_state() noexcept { set_size(clamp_arena_size(_state->reserved_bytes())); }

 private:
  std::shared_ptr<impl> _ledger;
  std::shared_ptr<allocation_state> _state;
};

std::unique_ptr<reserved_arena> host_reservation_ledger::impl::reserve(
  std::size_t bytes, std::unique_ptr<event_notifier> on_release, reserve_mode mode)
{
  static_assert(std::is_nothrow_constructible_v<arena,
                                                std::size_t,
                                                std::shared_ptr<allocation_state>,
                                                std::unique_ptr<event_notifier>>);
  CUCASCADE_FUNC_RANGE();
  _accounting.validate_reserve_size(bytes, mode);

  // Declare rollback_notifier outside the lock scope so unwinding after an allocation failure
  // releases it without nesting channel._mutex under _mutex.
  event_notifier rollback_notifier;
  {
    std::scoped_lock lock(_mutex);
    auto const granted = _accounting.try_admit_reservation(bytes, mode);
    if (!granted.has_value()) { return nullptr; }

    // Prepare all potentially throwing resources before mutating ledger state; acquiring
    // _active_notifier before make_unique<arena> ensures ~arena() can never unwind while _mutex is
    // held.
    auto state          = std::make_shared<allocation_state>(shared_from_this(), *granted);
    bool const acquired = _channel != nullptr && !_active_notifier;
    if (acquired) { _active_notifier = event_notifier(*_channel); }
    std::unique_ptr<arena> result;
    try {
      result = std::make_unique<arena>(*granted, std::move(state), std::move(on_release));
    } catch (...) {
      if (acquired) { rollback_notifier = std::move(_active_notifier); }
      throw;
    }

    _accounting.commit_reservation(*granted);
    // Cancel any deferred idle release only after commit succeeds so a bad_alloc above leaves
    // idle_pending_bit intact for the draining poster to release _active_notifier.
    _post_state.cancel_idle_pending();
    return result;
  }
}

host_reservation_ledger::charge_token host_reservation_ledger::impl::token_for(
  reserved_arena* reservation) const
{
  CUCASCADE_FUNC_RANGE();
  if (reservation == nullptr) { return charge_token{}; }
  arena* const target = own_arena(reservation);
  if (target == nullptr) {
    CUCASCADE_FAIL("host_reservation_ledger: the arena was not reserved from this ledger");
  }
  return charge_token{target->state()};
}

void host_reservation_ledger::impl::charge(std::size_t bytes, charge_token const& token)
{
  CUCASCADE_FUNC_RANGE();
  allocation_state* const state = token._state.get();
  if (state != nullptr && state->ledger() != this) {
    CUCASCADE_FAIL("host_reservation_ledger: the charge_token was not created by this ledger");
  }

  std::scoped_lock lock(_mutex);
  auto const increase = _accounting.validate_charge(bytes, state);
  bool const will_be_active =
    _accounting.counted_bytes() + increase > 0 || _accounting.active_reservations() > 0;
  if (will_be_active && _channel != nullptr) {
    if (!_active_notifier) {
      _active_notifier = event_notifier(*_channel);
    } else {
      _post_state.cancel_idle_pending();
    }
  }
  _accounting.commit_charge(bytes, increase, state);
}

void host_reservation_ledger::impl::credit(std::size_t bytes, charge_token const& token) noexcept
{
  CUCASCADE_FUNC_RANGE();
  allocation_state* const state = token._state.get();
  if (state != nullptr && state->ledger() != this) {
    assert(false && "host_reservation_ledger: the charge_token was not created by this ledger");
    log_credit_error(
      std::source_location::current(),
      "host_reservation_ledger: ignoring credit of {} bytes with a charge_token from another "
      "ledger",
      bytes);
    return;
  }

  std::optional<std::size_t> clamped_to;
  apply_decrease([this, bytes, state, &clamped_to]() noexcept {
    auto const outcome = _accounting.credit(bytes, state);
    clamped_to         = outcome.clamped_to;
    return outcome.counted_decrease;
  });

  if (clamped_to.has_value()) {
    if (state != nullptr) {
      log_credit_error(
        std::source_location::current(),
        "host_reservation_ledger: credit of {0} bytes exceeds {1} bytes charged on charge_token; "
        "clamped to {1}",
        bytes,
        *clamped_to);
    } else {
      log_credit_error(
        std::source_location::current(),
        "host_reservation_ledger: unreserved credit of {0} bytes exceeds {1} unreserved bytes "
        "charged; clamped to {1}",
        bytes,
        *clamped_to);
    }
  }
}

bool host_reservation_ledger::impl::grow(arena& target, std::size_t additional_bytes)
{
  CUCASCADE_FUNC_RANGE();
  if (additional_bytes == 0) { return true; }
  std::scoped_lock lock(_mutex);
  if (!_accounting.grow(*target.state(), additional_bytes)) { return false; }
  target.sync_size_from_state();
  return true;
}

void host_reservation_ledger::impl::shrink(arena& target) noexcept
{
  CUCASCADE_FUNC_RANGE();
  apply_decrease([this, &target]() noexcept {
    auto const freed = _accounting.shrink(*target.state());
    target.sync_size_from_state();
    return freed;
  });
}

void host_reservation_ledger::impl::release(allocation_state& state) noexcept
{
  CUCASCADE_FUNC_RANGE();
  // Bytes still charged under the reservation stay counted on `state` until credited with its
  // charge_token.
  apply_decrease([this, &state]() noexcept { return _accounting.release(state); });
}

host_reservation_ledger::impl::arena* host_reservation_ledger::impl::own_arena(
  reserved_arena* candidate) const noexcept
{
  auto* const target = dynamic_cast<arena*>(candidate);
  return target != nullptr && target->ledger() == this ? target : nullptr;
}

host_reservation_ledger::impl::decrease_notification
host_reservation_ledger::impl::plan_decrease_notification(std::size_t counted_decrease) noexcept
{
  decrease_notification notification;
  if (!_active_notifier) { return notification; }

  bool const becomes_idle = !_accounting.is_active();
  if (becomes_idle && !_post_state.defer_idle_if_in_flight()) {
    notification.to_release      = std::move(_active_notifier);
    notification.post_on_release = (counted_decrease > 0);
  } else if (counted_decrease > 0) {
    _post_state.begin_post();
    notification.pinned_notifier = &_active_notifier;
  }
  return notification;
}

void host_reservation_ledger::impl::deliver_decrease_notification(
  decrease_notification notification) noexcept
{
  if (notification.to_release) {
    if (notification.post_on_release) {
      notification.to_release.post_and_release();
    } else {
      notification.to_release.reset();
    }
    return;
  }

  if (notification.pinned_notifier == nullptr) { return; }

  notification.pinned_notifier->post();
  if (_post_state.end_post_needs_idle_release()) {
    event_notifier deferred_release;
    {
      std::scoped_lock lock(_mutex);
      if (!_accounting.is_active() && !_post_state.has_in_flight() && _active_notifier) {
        _post_state.clear_idle_pending_relaxed();
        deferred_release = std::move(_active_notifier);
      }
    }
    // deferred_release destructs outside _mutex -> release_notifier().
  }
}

template <typename Compute>
void host_reservation_ledger::impl::apply_decrease(Compute&& compute) noexcept
{
  static_assert(std::is_nothrow_invocable_r_v<std::size_t, Compute>);
  auto notification = [&]() noexcept {
    std::scoped_lock lock(_mutex);
    return plan_decrease_notification(std::forward<Compute>(compute)());
  }();
  deliver_decrease_notification(std::move(notification));
}

//===----------------------------------------------------------------------===//
// host_reservation_ledger
//===----------------------------------------------------------------------===//

host_reservation_ledger::host_reservation_ledger(pinned_host_pool_memory_resource pool,
                                                 std::size_t mem_limit,
                                                 std::shared_ptr<notification_channel> channel)
  : _impl(std::make_shared<impl>(std::move(pool), mem_limit, std::move(channel)))
{
}

pinned_host_pool_memory_resource const& host_reservation_ledger::pool() const noexcept
{
  return _impl->pool();
}

std::unique_ptr<reserved_arena> host_reservation_ledger::reserve(
  std::size_t bytes, std::unique_ptr<event_notifier> on_release)
{
  return _impl->reserve(bytes, std::move(on_release), reserve_mode::EXACT);
}

std::unique_ptr<reserved_arena> host_reservation_ledger::reserve_upto(
  std::size_t bytes, std::unique_ptr<event_notifier> on_release)
{
  return _impl->reserve(bytes, std::move(on_release), reserve_mode::UP_TO);
}

host_reservation_ledger::charge_token host_reservation_ledger::token_for(
  reserved_arena* arena) const
{
  return _impl->token_for(arena);
}

void host_reservation_ledger::charge(std::size_t bytes, charge_token const& token)
{
  _impl->charge(bytes, token);
}

void host_reservation_ledger::credit(std::size_t bytes, charge_token const& token) noexcept
{
  _impl->credit(bytes, token);
}

std::size_t host_reservation_ledger::get_total_reserved_bytes() const noexcept
{
  return _impl->total_reserved_bytes();
}

std::size_t host_reservation_ledger::get_active_reservation_count() const noexcept
{
  return _impl->active_reservation_count();
}

std::size_t host_reservation_ledger::get_total_allocated_bytes() const noexcept
{
  return _impl->counted_bytes();
}

std::size_t host_reservation_ledger::get_available_memory() const noexcept
{
  return _impl->available_memory();
}

}  // namespace memory
}  // namespace cucascade
