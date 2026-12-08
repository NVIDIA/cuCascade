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

#include <cucascade/io/object_cache.hpp>

#include <catch2/catch_all.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using cucascade::io::io_object;
using cucascade::io::object_cache;

class fake_object : public io_object {
 public:
  explicit fake_object(std::string path) : _path(std::move(path)) {}
  [[nodiscard]] const std::string& raw_file_cache_id() const noexcept override { return _path; }
  [[nodiscard]] const std::string& object_path() const noexcept override { return _path; }
  [[nodiscard]] size_t size() const noexcept override { return 1; }

 private:
  std::string _path;
};

}  // namespace

TEST_CASE("an object is opened once and found again", "[io][object_cache]")
{
  object_cache cache;
  int opens         = 0;
  auto const object = std::make_shared<fake_object>("s3://b/a");
  auto const open   = [&] {
    ++opens;
    return object;
  };
  CHECK(cache.find_or_open("s3://b/a", open) == object);
  CHECK(cache.find_or_open("s3://b/a", open) == object);
  CHECK(opens == 1);
  CHECK(cache.size() == 1);
}

TEST_CASE("a failed open is not kept", "[io][object_cache]")
{
  object_cache cache;
  CHECK_THROWS_AS(cache.find_or_open("s3://b/a",
                                     []() -> std::shared_ptr<io_object> {
                                       throw std::runtime_error("unreachable endpoint");
                                     }),
                  std::runtime_error);
  CHECK(cache.size() == 0);
  auto const object = std::make_shared<fake_object>("s3://b/a");
  CHECK(cache.find_or_open("s3://b/a", [&] { return object; }) == object);
}

TEST_CASE("an open that returns null fails and is not kept", "[io][object_cache]")
{
  object_cache cache;
  CHECK_THROWS_AS(cache.find_or_open("s3://b/a", [] { return std::shared_ptr<io_object>{}; }),
                  std::runtime_error);
  CHECK(cache.size() == 0);
  auto const object = std::make_shared<fake_object>("s3://b/a");
  CHECK(cache.find_or_open("s3://b/a", [&] { return object; }) == object);
}

TEST_CASE("handles beyond the byte budget are dropped least recently used first",
          "[io][object_cache]")
{
  // Every handle holds 10 bytes; the budget keeps two.
  object_cache cache(25, [](io_object const&) { return std::size_t{10}; });
  int opens       = 0;
  auto const open = [&](std::string const& path) {
    return cache.find_or_open(path, [&] {
      ++opens;
      return std::make_shared<fake_object>(path);
    });
  };
  std::ignore = open("a");
  std::ignore = open("b");
  CHECK(cache.retained_bytes() == 20);
  std::ignore = open("a");  // a is now the most recently used
  std::ignore = open("c");  // drops b
  CHECK(cache.size() == 2);
  CHECK(cache.retained_bytes() == 20);
  CHECK(opens == 3);
  std::ignore = open("a");
  CHECK(opens == 3);
  std::ignore = open("b");  // opened again; drops c
  CHECK(opens == 4);
  std::ignore = open("a");
  CHECK(opens == 4);
}

TEST_CASE("a handle larger than the budget is returned but not kept", "[io][object_cache]")
{
  object_cache cache(5, [](io_object const&) { return std::size_t{10}; });
  auto const object = std::make_shared<fake_object>("s3://b/a");
  CHECK(cache.find_or_open("s3://b/a", [&] { return object; }) == object);
  CHECK(cache.size() == 0);
  CHECK(cache.retained_bytes() == 0);
}

TEST_CASE("a forgotten handle is opened again, and only its own handle is forgotten",
          "[io][object_cache]")
{
  object_cache cache(100, [](io_object const&) { return std::size_t{10}; });
  auto const old_version = std::make_shared<fake_object>("s3://b/a");
  auto const new_version = std::make_shared<fake_object>("s3://b/a");
  CHECK(cache.find_or_open("s3://b/a", [&] { return old_version; }) == old_version);
  cache.forget("s3://b/a", *old_version);
  CHECK(cache.size() == 0);
  CHECK(cache.retained_bytes() == 0);
  CHECK(cache.find_or_open("s3://b/a", [&] { return new_version; }) == new_version);
  // A late report about the old handle leaves the new one kept.
  cache.forget("s3://b/a", *old_version);
  cache.forget("s3://b/other", *old_version);
  CHECK(cache.size() == 1);
  CHECK(cache.retained_bytes() == 10);
  CHECK(cache.find_or_open("s3://b/a", [&] { return old_version; }) == new_version);
}

TEST_CASE("concurrent first opens of a path share one open", "[io][object_cache]")
{
  object_cache cache;
  std::atomic<int> opens{0};
  std::vector<std::thread> threads;
  std::vector<std::shared_ptr<io_object>> seen(8 * 100);
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([&, t] {
      for (int i = 0; i < 100; ++i) {
        auto const path                             = "s3://b/" + std::to_string(i);
        seen[static_cast<std::size_t>(t * 100 + i)] = cache.find_or_open(path, [&] {
          ++opens;
          std::this_thread::sleep_for(std::chrono::microseconds{50});
          return std::make_shared<fake_object>(path);
        });
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  CHECK(opens.load() == 100);
  CHECK(cache.size() == 100);
  for (int t = 1; t < 8; ++t) {
    for (int i = 0; i < 100; ++i) {
      CHECK(seen[static_cast<std::size_t>(t * 100 + i)] == seen[static_cast<std::size_t>(i)]);
    }
  }
  CHECK(seen[7]->object_path() == "s3://b/7");
}

namespace {

constexpr auto test_deadline = std::chrono::seconds{5};

/// Run @p f on a detached thread. A test that times out waiting on the result fails instead of
/// hanging; the thread is left behind, so it must own what it uses.
template <typename F>
auto run_detached(F f) -> std::future<decltype(f())>
{
  std::packaged_task<decltype(f())()> task(std::move(f));
  auto result = task.get_future();
  std::thread(std::move(task)).detach();
  return result;
}

/// Spin until @p flag is set or the test deadline passes; returns whether it was set.
bool wait_for_flag(std::atomic<bool> const& flag)
{
  auto const deadline = std::chrono::steady_clock::now() + test_deadline;
  while (!flag.load()) {
    if (std::chrono::steady_clock::now() > deadline) { return false; }
    std::this_thread::yield();
  }
  return true;
}

}  // namespace

TEST_CASE("callers waiting on a failed open get its error, and later opens do not hang",
          "[io][object_cache]")
{
  constexpr int n_waiters = 4;
  for (int round = 0; round < 50; ++round) {
    // Shared with the threads, which outlive the test if it times out.
    struct shared {
      object_cache cache;
      std::shared_ptr<io_object> object = std::make_shared<fake_object>("s3://b/a");
      std::atomic<bool> opening{false};
      std::atomic<int> waiting{0};
    };
    auto const state = std::make_shared<shared>();
    // 0: the open's error; 1: the object, opened again; 2: anything else.
    auto const open_again = [state] {
      try {
        auto const got = state->cache.find_or_open("s3://b/a", [&] { return state->object; });
        return got == state->object ? 1 : 2;
      } catch (std::runtime_error const& e) {
        return std::string{e.what()} == "unreachable endpoint" ? 0 : 2;
      }
    };
    auto opener = run_detached([state, round] {
      try {
        std::ignore = state->cache.find_or_open("s3://b/a", [&]() -> std::shared_ptr<io_object> {
          state->opening      = true;
          auto const deadline = std::chrono::steady_clock::now() + test_deadline;
          while (state->waiting.load() < n_waiters && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
          }
          // Vary how far the waiters are into their wait.
          std::this_thread::sleep_for(std::chrono::microseconds{round * 20});
          throw std::runtime_error("unreachable endpoint");
        });
      } catch (std::runtime_error const& e) {
        return std::string{e.what()};
      }
      return std::string{};
    });
    REQUIRE(wait_for_flag(state->opening));
    // Each waiter either waits on the failed open and gets its error, or, arriving after it was
    // dropped, opens again itself. None sees a broken promise or blocks for good.
    std::vector<std::future<int>> waiters;
    for (int w = 0; w < n_waiters; ++w) {
      waiters.push_back(run_detached([state, open_again] {
        ++state->waiting;
        return open_again();
      }));
    }
    REQUIRE(opener.wait_for(test_deadline) == std::future_status::ready);
    CHECK(opener.get() == "unreachable endpoint");
    for (auto& waiter : waiters) {
      REQUIRE(waiter.wait_for(test_deadline) == std::future_status::ready);
      CHECK(waiter.get() != 2);
    }
    CHECK(state->cache.find_or_open("s3://b/a", [&] { return state->object; }) == state->object);
  }
}

TEST_CASE("a handle the keep predicate refuses is returned but neither kept nor measured",
          "[io][object_cache]")
{
  int measured = 0;
  object_cache cache(
    10,
    [&](io_object const&) {
      ++measured;
      return std::size_t{10};
    },
    [](io_object const& object) { return object.object_path() != "s3://b/weak"; });
  auto const kept = std::make_shared<fake_object>("s3://b/a");
  CHECK(cache.find_or_open("s3://b/a", [&] { return kept; }) == kept);
  REQUIRE(cache.retained_bytes() == 10);
  // A refused handle does not push the kept one out of the full budget.
  auto const weak = std::make_shared<fake_object>("s3://b/weak");
  CHECK(cache.find_or_open("s3://b/weak", [&] { return weak; }) == weak);
  CHECK(measured == 1);
  CHECK(cache.size() == 1);
  CHECK(cache.find("s3://b/a") == kept);
  CHECK(cache.find("s3://b/weak") == nullptr);
  int opens   = 0;
  std::ignore = cache.find_or_open("s3://b/weak", [&] {
    ++opens;
    return weak;
  });
  CHECK(opens == 1);
}
