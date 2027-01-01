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

// Object identity and conditional reads for the REST backend, against the
// loopback server: which opens get a shareable cache id, which data GETs carry
// If-Match, and which responses fail the read with object_changed_error.  The
// byte cache is not involved; the cache-level behaviour that rests on these ids
// is covered by test/cudf/test_cache_object_identity.cpp.

#include "io/rest/reactor_test_hooks.hpp"
#include "loopback_range_server.hpp"
#include "mock_authorizer.hpp"
#include "rest_contract_test_utils.hpp"

#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/rest/rest_ioctx.hpp>
#include <cucascade/io/rest/s3/sigv4_authorizer.hpp>
#include <cucascade/io/rest/s3/static_credentials.hpp>
#include <cucascade/memory/numa_region_pinned_host_allocator.hpp>
#include <cucascade/utils/cleanup_utils.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using cucascade::io::object_changed_error;
using cucascade::io::open_hint;
using cucascade::io::rest::config;
using cucascade::io::rest::footer_resolve_result;
using cucascade::io::rest::mock_authorizer;
using cucascade::io::rest::rest_io_object;
using cucascade::io::rest::rest_ioctx;
using cucascade::io::rest::rest_reactor;
using cucascade::test::key_response_script;
using cucascade::test::list_capable_mock_authorizer;
using cucascade::test::loopback_range_server;
using cucascade::test::range_fault_policy;
using cucascade::test::scripted_response;
using namespace std::chrono_literals;

constexpr char const* object_path = "s3://bucket/object.bin";

std::vector<std::uint8_t> payload(std::size_t n)
{
  std::vector<std::uint8_t> bytes(n);
  for (std::size_t i = 0; i < n; ++i) {
    bytes[i] = static_cast<std::uint8_t>((i * 131U + 7U) & 0xffU);
  }
  return bytes;
}

config test_config()
{
  config cfg{};
  cfg.request_timeout_s       = 5;
  cfg.tls_verify              = false;
  cfg.max_retry_attempts      = 3;
  cfg.max_auth_retry_attempts = 1;
  cfg.retry_backoff_base      = 1ms;
  cfg.retry_jitter            = 0ms;
  cfg.honor_retry_after       = false;
  cfg.max_connections         = 1;
  return cfg;
}

/// How the context authorizes: a canned URL (no signing), SigV4 query-string
/// presigning, or SigV4 Authorization headers.
enum class signing { canned, presigned, header };

std::shared_ptr<rest_ioctx> make_ctx(
  loopback_range_server const& server,
  signing mode,
  config cfg                                             = test_config(),
  cucascade::memory::fixed_size_host_memory_resource* mr = nullptr)
{
  namespace s3 = cucascade::io::rest::s3;
  std::shared_ptr<cucascade::io::rest::request_authorizer> auth;
  s3::static_credentials creds{"rest-access-key", "rest-secret-key", {}, std::nullopt};
  switch (mode) {
    case signing::canned:
      auth = std::make_shared<mock_authorizer>(
        cucascade::io::rest::authorized_request{server.endpoint() + "/bucket/object.bin", {}});
      break;
    case signing::presigned:
      auth =
        std::make_shared<s3::sigv4_presigned_authorizer>(creds, "us-east-1", server.endpoint());
      break;
    case signing::header:
      auth = std::make_shared<s3::sigv4_header_authorizer>(creds, "us-east-1", server.endpoint());
      break;
  }
  auto ctx =
    std::make_shared<rest_ioctx>(1, std::make_shared<rest_reactor::reactor_context>(cfg, auth, mr));
  ctx->start();
  return ctx;
}

/// Open @p object_path against a server whose HEAD reports the strong tag
/// "opened-generation", read one range, and check what the data GET(s) looked
/// like on the wire (in both SigV4 modes) and whether the read failed with
/// object_changed_error carrying @p observed.
void verify_conditional_get(range_fault_policy fault,
                            bool expect_error,
                            std::string const& observed = {})
{
  std::string const expected = "\"opened-generation\"";
  fault.successful_head_etag = expected;
  auto const bytes_in        = payload(64U << 10);
  auto const offset          = fault.ignore_range_with_200 ? std::size_t{0} : std::size_t{17};
  auto const length          = fault.ignore_range_with_200 ? bytes_in.size() : std::size_t{4096};
  auto const attempts        = fault.fail_all_gets ? std::size_t{1} : fault.fail_first_gets + 1;
  for (auto mode : {signing::presigned, signing::header}) {
    DYNAMIC_SECTION("signing=" << (mode == signing::header ? "header" : "presigned"))
    {
      loopback_range_server server(bytes_in, fault);
      auto ctx = make_ctx(server, mode);
      auto obj = ctx->open_io_object(object_path);
      REQUIRE(obj->validation_tag() == expected);
      REQUIRE(server.head_count() == 1);
      REQUIRE(server.get_count() == 0);

      std::vector<std::uint8_t> out(length);
      if (expect_error) {
        bool caught = false;
        try {
          static_cast<void>(ctx->host_read(*obj, offset, length, out.data()));
        } catch (object_changed_error const& e) {
          caught = true;
          CHECK(e.object_path() == object_path);
          CHECK(e.expected_tag() == expected);
          CHECK(e.observed_tag() == observed);
        }
        REQUIRE(caught);
      } else {
        REQUIRE(ctx->host_read(*obj, offset, length, out.data()) == length);
        CHECK(std::equal(out.begin(), out.end(), bytes_in.begin() + static_cast<long>(offset)));
      }

      // A conditional failure is terminal; only a transient one is retried, and
      // the retry keeps the condition.
      CHECK(server.get_count() == attempts);
      auto const records = server.get_requests();
      REQUIRE(records.size() == attempts);
      auto const range =
        "bytes=" + std::to_string(offset) + "-" + std::to_string(offset + length - 1);
      for (auto const& r : records) {
        CHECK(r.if_match == std::vector<std::string>{expected});
        CHECK(r.ranges == std::vector<std::string>{range});
        CHECK(r.header_authorized == (mode == signing::header));
        CHECK(r.presigned == (mode == signing::presigned));
        CHECK(r.latest_version_params == 0);
      }
      ctx->shutdown();
    }
  }
}

}  // namespace

TEST_CASE("cache identity accepts only single strong entity tags", "[rest][cache_identity]")
{
  for (auto const* tag : {"\"abc\"", "\"\"", "\"multipart-5\"", "\"a,b\""}) {
    INFO(tag);
    CHECK(rest_io_object::is_strong_tag(tag));
  }
  for (auto const* tag :
       {"", "*", "W/\"x\"", "w/\"x\"", "open#1", "\"a\",\"b\"", "\"bad\tvalue\"", "\"unclosed"}) {
    INFO(tag);
    CHECK_FALSE(rest_io_object::is_strong_tag(tag));
  }
  std::string const path = "s3://cache-identity/key";
  CHECK(rest_io_object::generation_key(path, "\"abc\"") == path + '\x1f' + "\"abc\"");
}

TEST_CASE("cache identity isolates opens without a usable validator", "[rest][cache_identity]")
{
  // No ETag, a weak one, a wildcard, an unquoted token: none identifies a version.
  for (std::string const tag :
       {std::string{}, std::string{"W/\"x\""}, std::string{"*"}, std::string{"open#1"}}) {
    DYNAMIC_SECTION("tag=" << (tag.empty() ? "<none>" : tag))
    {
      range_fault_policy fault;
      fault.successful_head_etag = tag;
      // The GET answers with a different, strong tag: with nothing to hold it to,
      // the read must still succeed (such an open has no snapshot consistency).
      fault.successful_get_etag = "\"unrelated\"";
      loopback_range_server server(payload(8192), fault);
      auto ctx = make_ctx(server, signing::canned);

      auto a = ctx->open_io_object(object_path);
      auto b = ctx->open_io_object(object_path);
      CHECK(a->validation_tag() == tag);
      CHECK(a->raw_file_cache_id() != b->raw_file_cache_id());
      CHECK(a->object_path() == b->object_path());
      CHECK(a->raw_file_cache_id() != a->object_path());
      CHECK(a->raw_file_cache_id().starts_with(std::string{object_path} + '\x1f'));
      CHECK(server.head_count() == 2);

      std::vector<std::uint8_t> out(100);
      REQUIRE(ctx->host_read(*a, 10, 100, out.data()) == 100);
      REQUIRE(ctx->host_read(*b, 10, 100, out.data()) == 100);
      auto const records = server.get_requests();
      REQUIRE(records.size() == 2);
      for (auto const& r : records) {
        CHECK(r.if_match.empty());
        CHECK(r.ranges == std::vector<std::string>{"bytes=10-109"});
      }

      // An open with a known size does no HEAD and has no tag at all.
      auto c = ctx->open_io_object(object_path, std::uint64_t{8192});
      CHECK(server.head_count() == 2);
      CHECK(c->validation_tag().empty());
      CHECK(c->raw_file_cache_id() != a->raw_file_cache_id());
      CHECK(c->raw_file_cache_id() != b->raw_file_cache_id());
      REQUIRE(ctx->host_read(*c, 10, 100, out.data()) == 100);
      REQUIRE(server.get_requests().size() == 3);
      CHECK(server.get_requests().back().if_match.empty());
      ctx->shutdown();
    }
  }
}

TEST_CASE("cache identity reuses a strong generation across opens", "[rest][cache_identity]")
{
  range_fault_policy fault;
  fault.successful_head_etag = "\"same\"";
  fault.successful_get_etag  = "\"same\"";
  loopback_range_server server(payload(8192), fault);
  auto ctx = make_ctx(server, signing::canned);

  auto a = ctx->open_io_object(object_path);
  auto b = ctx->open_io_object(object_path);
  CHECK(a->raw_file_cache_id() == b->raw_file_cache_id());
  CHECK(a->raw_file_cache_id() == rest_io_object::generation_key(object_path, "\"same\""));
  CHECK(a->object_path() == object_path);
  // Sharing is keyed by path and tag, not by object identity or by context.
  CHECK(a.get() != b.get());
  ctx->shutdown();
}

TEST_CASE("cache identity gives a new strong tag a new generation", "[rest][cache_identity]")
{
  // The key is overwritten between the two opens: same path, different ETag.
  std::unordered_map<std::string, key_response_script> scripts;
  scripts["object.bin"].heads = {scripted_response{.etag = "\"v1\""},
                                 scripted_response{.etag = "\"v1\""},
                                 scripted_response{.etag = "\"v2\""}};
  loopback_range_server server(payload(8192), {}, {}, std::move(scripts));
  auto ctx = make_ctx(server, signing::canned);

  auto first  = ctx->open_io_object(object_path);
  auto again  = ctx->open_io_object(object_path);
  auto second = ctx->open_io_object(object_path);

  CHECK(first->validation_tag() == "\"v1\"");
  CHECK(again->raw_file_cache_id() == first->raw_file_cache_id());
  CHECK(second->validation_tag() == "\"v2\"");
  CHECK(second->raw_file_cache_id() != first->raw_file_cache_id());
  CHECK(second->object_path() == first->object_path());
  CHECK(second->raw_file_cache_id() == rest_io_object::generation_key(object_path, "\"v2\""));
  ctx->shutdown();
}

TEST_CASE("cache identity sends If-Match and does not retry 412", "[rest][cache_identity]")
{
  range_fault_policy fault;
  fault.fail_all_gets   = true;
  fault.fail_status     = 412;
  fault.failed_get_etag = "\"untrusted-412-tag\"";
  verify_conditional_get(fault, true);
}

TEST_CASE("cache identity does not retry a 412 with a truncated error body",
          "[rest][cache_identity]")
{
  range_fault_policy fault;
  fault.fail_all_gets       = true;
  fault.fail_status         = 412;
  fault.failed_get_etag     = "\"untrusted-412-tag\"";
  fault.truncate_error_body = true;
  verify_conditional_get(fault, true);
}

TEST_CASE("cache identity rejects a different ETag on full-object 200", "[rest][cache_identity]")
{
  range_fault_policy fault;
  fault.ignore_range_with_200 = true;
  fault.successful_get_etag   = "\"replacement\"";
  verify_conditional_get(fault, true, fault.successful_get_etag);
}

TEST_CASE("cache identity accepts a matching ETag on full-object 200", "[rest][cache_identity]")
{
  range_fault_policy fault;
  fault.ignore_range_with_200 = true;
  fault.successful_get_etag   = "\"opened-generation\"";
  verify_conditional_get(fault, false);
}

TEST_CASE("cache identity rejects a missing ETag on 206", "[rest][cache_identity]")
{
  verify_conditional_get({}, true);
}

TEST_CASE("cache identity rejects weak and different ETags on 206", "[rest][cache_identity]")
{
  for (std::string const observed : {"W/\"opened-generation\"", "\"replacement\""}) {
    DYNAMIC_SECTION("observed=" << observed)
    {
      range_fault_policy fault;
      fault.successful_get_etag = observed;
      verify_conditional_get(fault, true, observed);
    }
  }
}

TEST_CASE("cache identity retries 503 with the original If-Match", "[rest][cache_identity]")
{
  range_fault_policy fault;
  fault.fail_first_gets     = 1;
  fault.fail_status         = 503;
  fault.failed_get_etag     = "\"transient-response\"";
  fault.successful_get_etag = "\"opened-generation\"";
  verify_conditional_get(fault, false);
}

TEST_CASE("cache identity discards validators from earlier responses", "[rest][cache_identity]")
{
  SECTION("interim response does not supply the final validator")
  {
    range_fault_policy fault;
    fault.interim_get_etag = "\"opened-generation\"";
    verify_conditional_get(fault, true);
  }
  SECTION("retry response does not inherit the failed attempt validator")
  {
    range_fault_policy fault;
    fault.fail_first_gets = 1;
    fault.fail_status     = 503;
    fault.failed_get_etag = "\"opened-generation\"";
    verify_conditional_get(fault, true);
  }
}

TEST_CASE("cache identity conditions reads of a footer-probe object on the probe ETag",
          "[rest][cache_identity][footer_resolve]")
{
  range_fault_policy fault;
  fault.successful_get_etag = "\"probe-tag\"";
  loopback_range_server server(payload(64U << 10), fault);
  auto cfg               = test_config();
  cfg.footer_probe_bytes = 512;
  auto ctx               = make_ctx(server, signing::canned, cfg);

  auto obj = ctx->open_io_object(object_path, open_hint::parquet_footer_probe);
  CHECK(obj->validation_tag() == "\"probe-tag\"");
  CHECK(obj->raw_file_cache_id() == rest_io_object::generation_key(object_path, "\"probe-tag\""));

  std::vector<std::uint8_t> out(100);
  REQUIRE(ctx->host_read(*obj, 0, 100, out.data()) == 100);
  auto const records = server.get_requests();
  REQUIRE(records.size() == 2);  // the suffix probe, then the data GET
  CHECK(records[0].if_match.empty());
  CHECK(records[1].if_match == std::vector<std::string>{"\"probe-tag\""});
  ctx->shutdown();
}

TEST_CASE("cache identity gives a footer-probe object with a weak ETag its own generation",
          "[rest][cache_identity][footer_resolve]")
{
  range_fault_policy fault;
  fault.successful_get_etag = "W/\"probe-tag\"";
  loopback_range_server server(payload(64U << 10), fault);
  auto cfg               = test_config();
  cfg.footer_probe_bytes = 512;
  auto ctx               = make_ctx(server, signing::canned, cfg);

  auto a = ctx->open_io_object(object_path, open_hint::parquet_footer_probe);
  auto b = ctx->open_io_object(object_path, open_hint::parquet_footer_probe);
  CHECK(a->validation_tag() == "W/\"probe-tag\"");
  CHECK(a->raw_file_cache_id() != b->raw_file_cache_id());

  std::vector<std::uint8_t> out(100);
  REQUIRE(ctx->host_read(*a, 0, 100, out.data()) == 100);
  auto const records = server.get_requests();
  REQUIRE(records.size() == 3);  // two suffix probes, then one data GET
  CHECK(records.back().if_match.empty());
  ctx->shutdown();
}

TEST_CASE("cache identity conditions reads of a batch-resolved object on its footer ETag",
          "[rest][cache_identity][footer_resolve]")
{
  range_fault_policy fault;
  fault.successful_get_etag = "\"batch-tag\"";
  loopback_range_server server(payload(64U << 10), fault);
  auto cfg                        = test_config();
  cfg.footer_probe_bytes          = 512;
  cfg.footer_resolve_max_inflight = 2;
  cfg.footer_resolve_stash_budget = 4 * 512;
  auto authorizer = std::make_shared<list_capable_mock_authorizer>(server.endpoint());
  auto ctx        = std::make_shared<rest_ioctx>(
    1, std::make_shared<rest_reactor::reactor_context>(cfg, authorizer, nullptr));
  ctx->start();

  std::vector<std::string> const paths{"s3://bucket/a.parquet", "s3://bucket/b.parquet"};
  std::vector<footer_resolve_result> results;
  ctx->resolve_footer_objects(
    paths, [&](footer_resolve_result result) { results.push_back(std::move(result)); });
  REQUIRE(results.size() == paths.size());
  std::sort(
    results.begin(), results.end(), [](auto const& l, auto const& r) { return l.index < r.index; });

  for (auto const& result : results) {
    REQUIRE_FALSE(result.error);
    REQUIRE(result.object != nullptr);
    CHECK(result.object->validation_tag() == "\"batch-tag\"");
    CHECK(result.object->raw_file_cache_id() ==
          rest_io_object::generation_key(paths[result.index], "\"batch-tag\""));
  }
  auto const probes = server.get_requests().size();
  CHECK(probes == paths.size());

  std::vector<std::uint8_t> out(100);
  for (auto const& result : results) {
    // The batch object is stashless: this read goes over the network.
    REQUIRE(ctx->host_read(*result.object, 0, 100, out.data()) == 100);
  }
  auto const records = server.get_requests();
  REQUIRE(records.size() == probes + results.size());
  for (std::size_t i = 0; i < probes; ++i) {
    CHECK(records[i].if_match.empty());
  }
  for (std::size_t i = probes; i < records.size(); ++i) {
    CHECK(records[i].if_match == std::vector<std::string>{"\"batch-tag\""});
  }
  ctx->shutdown();
}

TEST_CASE("cache identity conditions reads of a batch object resolved by HEAD fallback",
          "[rest][cache_identity][footer_resolve]")
{
  range_fault_policy fault;
  fault.successful_head_etag = "\"head-tag\"";
  fault.successful_get_etag  = "\"head-tag\"";
  fault.failed_get_etag      = "\"discarded-probe-tag\"";
  // The probe (the first GET) answers with a malformed Content-Range, so the
  // batch falls back to HEAD; the data GET that follows is well-formed.
  std::unordered_map<std::string, key_response_script> scripts;
  scripts["fallback.parquet"].gets = {scripted_response{.malformed_content_range = true},
                                      scripted_response{}};
  loopback_range_server server(payload(64U << 10), fault, {}, std::move(scripts));
  auto cfg                        = test_config();
  cfg.footer_probe_bytes          = 512;
  cfg.footer_resolve_max_inflight = 1;
  cfg.footer_resolve_stash_budget = 4 * 512;
  auto authorizer = std::make_shared<list_capable_mock_authorizer>(server.endpoint());
  auto ctx        = std::make_shared<rest_ioctx>(
    1, std::make_shared<rest_reactor::reactor_context>(cfg, authorizer, nullptr));
  ctx->start();

  std::vector<std::string> const paths{"s3://bucket/fallback.parquet"};
  std::vector<footer_resolve_result> results;
  ctx->resolve_footer_objects(
    paths, [&](footer_resolve_result result) { results.push_back(std::move(result)); });
  REQUIRE(results.size() == 1);
  REQUIRE_FALSE(results.front().error);
  REQUIRE(results.front().object != nullptr);
  CHECK_FALSE(results.front().footer);
  CHECK(server.head_count() == 1);
  CHECK(results.front().object->validation_tag() == "\"head-tag\"");
  CHECK(results.front().object->raw_file_cache_id() ==
        rest_io_object::generation_key(paths.front(), "\"head-tag\""));

  std::vector<std::uint8_t> out(100);
  REQUIRE(ctx->host_read(*results.front().object, 0, 100, out.data()) == 100);
  auto const records = server.get_requests();
  REQUIRE(records.size() == 2);  // the unusable probe, then the data GET
  CHECK(records[0].if_match.empty());
  CHECK(records[1].if_match == std::vector<std::string>{"\"head-tag\""});
  ctx->shutdown();
}

TEST_CASE("rest range reads bind to the identity captured by HEAD or footer probe",
          "[rest][cache_identity][object_identity]")
{
  // The tag an open captured, from its HEAD or from its footer probe's GET, is
  // both the object's identity and the If-Match condition of its data GETs: a
  // replacement of the key after the open fails the read instead of serving
  // the new bytes under the old identity, and is not retried.
  bool const from_footer = GENERATE(false, true);
  bool replaced          = false;
  SECTION("an unchanged object accepts the captured tag") {}
  SECTION("a replacement rejects the captured tag without a retry") { replaced = true; }
  INFO((from_footer ? "footer probe" : "HEAD"));

  range_fault_policy fault;
  fault.successful_head_etag = "\"v1\"";
  fault.successful_get_etag  = "\"v1\"";
  std::unordered_map<std::string, key_response_script> scripts;
  if (replaced) {
    // The key changes right after the open: every data GET finds the
    // condition false.  A footer probe is the first GET and still sees v1.
    auto& gets = scripts["object.bin"].gets;
    if (from_footer) { gets.push_back(scripted_response{.etag = "\"v1\""}); }
    gets.push_back(scripted_response{.status = 412, .etag = "\"v2\""});
  }
  auto const bytes = payload(64U << 10);
  loopback_range_server server(bytes, fault, {}, std::move(scripts));
  auto cfg               = test_config();
  cfg.footer_probe_bytes = 512;
  auto ctx               = make_ctx(server, signing::canned, cfg);

  auto obj = from_footer ? ctx->open_io_object(object_path, open_hint::parquet_footer_probe)
                         : ctx->open_io_object(object_path);
  CHECK(obj->validation_tag() == "\"v1\"");
  auto const identity = obj->identity();
  CHECK(identity.kind == cucascade::io::identity_kind::object_tag);
  CHECK(identity.version == "\"v1\"");
  CHECK(identity.size == bytes.size());
  CHECK(server.head_count() == (from_footer ? 0U : 1U));
  auto const gets_after_open = server.get_count();
  CHECK(gets_after_open == (from_footer ? 1U : 0U));

  std::vector<std::uint8_t> out(128);
  if (replaced) {
    bool caught = false;
    try {
      static_cast<void>(ctx->host_read(*obj, 0, out.size(), out.data()));
    } catch (object_changed_error const& e) {
      caught = true;
      CHECK(e.object_path() == object_path);
      CHECK(e.expected_tag() == "\"v1\"");
      // A 412's own validator is not evidence of what the object now is.
      CHECK(e.observed_tag().empty());
    }
    CHECK(caught);
  } else {
    REQUIRE(ctx->host_read(*obj, 0, out.size(), out.data()) == out.size());
    CHECK(std::equal(out.begin(), out.end(), bytes.begin()));
  }
  // Exactly one data GET, conditioned on the captured tag.
  CHECK(server.get_count() == gets_after_open + 1);
  auto const records = server.get_requests();
  REQUIRE(!records.empty());
  CHECK(records.back().if_match == std::vector<std::string>{"\"v1\""});
  ctx->shutdown();
}

namespace {

constexpr auto tag_v2            = "\"version2\"";
constexpr auto expected_get_path = "/bucket/object.bin";

config split_config()
{
  auto cfg                        = test_config();
  cfg.footer_probe_bytes          = 512;
  cfg.footer_resolve_max_inflight = 1;
  cfg.footer_resolve_stash_budget = 512;
  cfg.max_retry_attempts          = 2;
  cfg.max_auth_retry_attempts     = 2;
  return cfg;
}

auto await_read(rest_ioctx& reader, cucascade::exec::semi_future<std::size_t> result)
{
  if (!std::move(result).wait(5s)) {
    // Drain before the caller releases the destination and completion state.
    reader.shutdown();
    FAIL("conditional read did not complete within 5s");
  }
  return std::move(result).get_try();
}

void check_attempts(loopback_range_server const& data, signing mode, std::vector<int> const& latest)
{
  auto const requests = data.get_requests();
  REQUIRE(requests.size() == latest.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    CAPTURE(i);
    auto const& r = requests[i];
    CHECK(r.path == expected_get_path);
    CHECK(r.if_match == std::vector<std::string>{tag_v2});
    CHECK(r.ranges == std::vector<std::string>{"bytes=17-4112"});
    CHECK(r.presigned == (mode == signing::presigned));
    CHECK(r.header_authorized == (mode == signing::header));
    CHECK_FALSE(r.unexpected_latest_version);
    CHECK(r.latest_version_params == static_cast<std::size_t>(latest[i]));
  }
}

}  // namespace

TEST_CASE("conditional read keeps the original generation and retry budgets",
          "[rest][conditional_read]")
{
  auto const mode = GENERATE(signing::presigned, signing::header);
  auto const gpu  = GENERATE(false, true);
  CAPTURE(static_cast<int>(mode), gpu);
  std::vector<scripted_response> replies;
  std::vector<int> expected;
  std::optional<std::string> observed_tag;
  bool success = true;
  auto cfg     = split_config();
  range_fault_policy probe;
  probe.successful_get_etag  = tag_v2;
  probe.successful_head_etag = tag_v2;
  scripted_response conflict{.status = 412};
  scripted_response busy{.status = 503};
  scripted_response denied{.status = 403};
  scripted_response cut{.body_xor = 0xff,
                        .body     = cucascade::test::response_body_policy{.drop_after_bytes = 512}};
  SECTION("direct") { expected = {0}; }
  SECTION("recover")
  {
    replies  = {conflict};
    expected = {0, 1};
  }
  SECTION("HEAD fallback")
  {
    probe.malformed_content_range = true;
    probe.failed_get_etag         = "\"discarded-probe-tag\"";
    replies                       = {conflict};
    expected                      = {0, 1};
  }
  SECTION("busy after conflict")
  {
    replies  = {conflict, busy};
    expected = {0, 1, 1};
  }
  SECTION("busy before and after conflict")
  {
    replies  = {busy, conflict, busy};
    expected = {0, 0, 1};
    success  = false;
  }
  SECTION("re-sign after conflict")
  {
    replies  = {conflict, denied};
    expected = {0, 1, 1};
  }
  SECTION("auth attempts do not reset")
  {
    replies  = {denied, conflict, denied};
    expected = {0, 0, 1};
    success  = false;
  }
  SECTION("second conflict")
  {
    replies      = {conflict, conflict};
    expected     = {0, 1};
    observed_tag = "";
    success      = false;
  }
  SECTION("bad refresh is terminal")
  {
    replies      = {conflict, scripted_response{.etag = "\"v3\""}};
    expected     = {0, 1};
    observed_tag = "\"v3\"";
    success      = false;
  }
  SECTION("wrong tag without refusal")
  {
    replies      = {scripted_response{.etag = "\"v1\""}};
    expected     = {0};
    observed_tag = "\"v1\"";
    success      = false;
  }
  SECTION("overwrite partial bytes")
  {
    replies  = {conflict, cut};
    expected = {0, 1, 1};
  }
  SECTION("exhausted short reads")
  {
    replies  = {conflict, cut, cut};
    expected = {0, 1, 1};
    success  = false;
  }

  auto const bytes = payload(64U << 10);
  loopback_range_server origin(bytes, probe);
  range_fault_policy fault;
  fault.successful_get_etag = tag_v2;
  std::unordered_map<std::string, key_response_script> scripts;
  // The server repeats its final step. A spare 206 exposes excess retries too.
  replies.emplace_back();
  scripts["object.bin"].gets = std::move(replies);
  CAPTURE(expected);
  loopback_range_server data(bytes, fault, {}, std::move(scripts));
  auto source = make_ctx(origin, signing::canned, cfg);
  cucascade::test::rest_shutdown_guard close_source{*source};
  constexpr std::size_t block = 1UL << 20;
  cucascade::memory::numa_region_pinned_host_memory_resource upstream{0};
  cucascade::memory::fixed_size_host_memory_resource mr{0, upstream, block, block, block, 4, 1};
  auto reader = make_ctx(data, mode, cfg, gpu ? &mr : nullptr);
  cucascade::test::rest_shutdown_guard close_reader{*reader};
  auto owner = std::make_shared<int>(1);
  footer_resolve_result opened;
  REQUIRE(source->resolve_footer_for_conditional_read(
    object_path, *reader, {owner, "latest-ver=true"}, [&](auto r) { opened = std::move(r); }));
  REQUIRE_FALSE(opened.error);
  REQUIRE(opened.object);
  CHECK(static_cast<bool>(opened.footer) == !probe.malformed_content_range);
  REQUIRE(opened.object->raw_file_cache_id() ==
          rest_io_object::generation_key(object_path, tag_v2));
  std::vector<std::uint8_t> out(4096, 0xa5);
  int completions  = 0;
  bool publishable = false;
  auto complete =
    std::make_shared<cucascade::io::prepared_io_completion>([&](auto, bool valid) noexcept {
      ++completions;
      publishable = valid;
    });
  auto read = [&] {
    namespace io = cucascade::io;
    auto perform = [&](auto buffer) {
      std::vector<io::prepared_io_slice> slices;
      slices.emplace_back(io::range{17, out.size()}, buffer);
      slices.back().on_complete = complete;
      return await_read(*reader,
                        reader->host_device_readv_async_io(*opened.object, std::move(slices)));
    };
    if (!gpu) { return perform(io::host_buffer{out.data()}); }
    rmm::cuda_stream stream;
    rmm::device_buffer dst(out.size(), stream);
    REQUIRE(cudaMemsetAsync(dst.data(), 0xa5, dst.size(), stream.value()) == cudaSuccess);
    stream.synchronize();
    auto const buffer = io::device_buffer{static_cast<std::uint8_t*>(dst.data()), stream};
    auto result       = perform(buffer);
    auto actual       = cucascade::test::rest_device_bytes(dst.data(), out.size(), stream.value());
    if (result.has_value()) {
      out = std::move(actual);
    } else {
      CHECK(actual == out);
    }
    return result;
  };
  auto const result = read();
  if (success) {
    REQUIRE(result.get_ref() == out.size());
    CHECK(std::equal(out.begin(), out.end(), bytes.begin() + 17));
  } else if (observed_tag) {
    try {
      static_cast<void>(result.get_ref());
      FAIL("expected a version conflict");
    } catch (object_changed_error const& e) {
      CHECK(e.object_path() == object_path);
      CHECK(e.expected_tag() == tag_v2);
      CHECK(e.observed_tag() == *observed_tag);
    }
  } else {
    REQUIRE_THROWS_AS(result.get_ref(), std::exception);
  }
  CHECK(completions == 1);
  CHECK(publishable == success);
  check_attempts(data, mode, expected);
  CHECK(data.head_count() == 0);
  CHECK(origin.get_count() == 1);
  CHECK(origin.head_count() == (probe.malformed_content_range ? 1U : 0U));
  opened = {};
  CHECK(source->footer_stash_reserved_bytes() == 0);
}

TEST_CASE("conditional recovery is confined to the selected open and data context",
          "[rest][conditional_read]")
{
  namespace testing = cucascade::io::rest::testing;
  enum class trigger { none, before_requeue, before_submit, backoff };
  auto when = trigger::none;
  std::stop_source stop;
  auto owner = std::make_shared<int>(1);
  auto cfg   = split_config();
  range_fault_policy fault;
  fault.successful_get_etag  = tag_v2;
  fault.successful_head_etag = tag_v2;
  loopback_range_server origin(payload(8192), fault);
  std::unordered_map<std::string, key_response_script> scripts;
  auto& responses = scripts["object.bin"].gets;
  responses.push_back(scripted_response{.status = 412});
  bool other_pool  = false;
  bool generic     = false;
  bool expired     = false;
  bool deadline    = false;
  bool unsupported = false;
  bool duplicate   = false;
  SECTION("duplicate option rejected before probe") { duplicate = true; }
  SECTION("different data context") { other_pool = true; }
  SECTION("ordinary open at the same generation") { generic = true; }
  SECTION("execution released") { expired = true; }
  SECTION("deadline expired") { deadline = true; }
  SECTION("stop on first refusal") { when = trigger::before_requeue; }
  SECTION("stop after signing before recovery submit") { when = trigger::before_submit; }
  SECTION("stop on recovery 503")
  {
    when                  = trigger::backoff;
    cfg.honor_retry_after = true;
    responses.push_back(scripted_response{.status = 503, .retry_after = GENERATE("0", "2")});
  }
  SECTION("old authorizer is unsupported before probe") { unsupported = true; }
  responses.emplace_back();
  loopback_range_server data(payload(8192), fault, {}, std::move(scripts));
  testing::reactor_events events;
  int starts               = 0;
  events.before_get_submit = [&](auto) {
    if (++starts == 2 && when == trigger::before_submit) { stop.request_stop(); }
  };
  using clock = std::chrono::steady_clock;
  clock::time_point stopped;
  events.on_get_finished = [&](auto, auto, unsigned status, auto) {
    if ((when == trigger::before_requeue && status == 412) ||
        (when == trigger::backoff && status == 503)) {
      stopped = clock::now();
      stop.request_stop();
    }
  };
  struct reset_events {
    ~reset_events() { testing::set_reactor_events(nullptr); }
  } reset;
  testing::set_reactor_events(&events);
  auto source = make_ctx(origin, signing::canned, cfg);
  cucascade::test::rest_shutdown_guard close_source{*source};
  auto reader = make_ctx(data, unsupported ? signing::canned : signing::header, cfg);
  cucascade::test::rest_shutdown_guard close_reader{*reader};
  footer_resolve_result opened;
  bool const supported = source->resolve_footer_for_conditional_read(
    object_path,
    *reader,
    {owner,
     duplicate ? "latest-ver=true&latest-ver=true" : "latest-ver=true",
     deadline ? clock::now() : clock::time_point::max()},
    [&](auto r) { opened = std::move(r); },
    stop.get_token());
  if (unsupported || duplicate) {
    CHECK_FALSE(supported);
    CHECK(origin.get_count() == 0);
    CHECK(origin.head_count() == 0);
    CHECK(data.get_count() == 0);
    return;
  }
  REQUIRE(supported);
  REQUIRE(opened.object);
  auto alternate = make_ctx(data, signing::header, cfg);
  cucascade::test::rest_shutdown_guard close_alternate{*alternate};
  if (expired) { owner.reset(); }
  auto file = generic ? reader->open_io_object(object_path) : opened.object;
  REQUIRE(file->raw_file_cache_id() == opened.object->raw_file_cache_id());
  auto& selected = other_pool ? alternate : reader;
  std::vector<std::uint8_t> out(4096);
  auto const result =
    await_read(*selected, selected->host_read_async(*file, 17, out.size(), out.data()));
  auto const finished = clock::now();
  REQUIRE(result.has_exception());
  if (when == trigger::backoff) {
    CHECK(finished - stopped < 500ms);
    try {
      static_cast<void>(result.get_ref());
    } catch (std::system_error const& e) {
      CHECK(e.code() == std::errc::operation_canceled);
    }
    // The worker publishes its final retry count after draining.
    selected->shutdown();
    CHECK(selected->stats().retries == 0);
  }
  check_attempts(
    data, signing::header, when == trigger::backoff ? std::vector<int>{0, 1} : std::vector<int>{0});
  CHECK(stop.stop_requested() == (when != trigger::none));
}

TEST_CASE("conditional refresh observes cancellation and deadlines during Retry-After",
          "[rest][conditional_read][refresh_wait]")
{
  using clock = std::chrono::steady_clock;
  using cucascade::io::rest::reactor_wait_mode;
  auto cfg              = split_config();
  cfg.wait_mode         = GENERATE(reactor_wait_mode::epoll, reactor_wait_mode::uring);
  cfg.honor_retry_after = true;
  enum class action { cancel, expire, retry };
  auto test = action::cancel;
  SECTION("cancel a queued retry") { test = action::cancel; }
  SECTION("deadline precedes retry") { test = action::expire; }
  SECTION("live retry respects Retry-After") { test = action::retry; }

  auto bytes = payload(8192);
  range_fault_policy fault;
  fault.successful_get_etag = tag_v2;
  loopback_range_server origin(bytes, fault);
  std::unordered_map<std::string, key_response_script> scripts;
  scripts["object.bin"].gets = {scripted_response{.status = 412},
                                scripted_response{.status = 503, .retry_after = "2"},
                                scripted_response{}};
  loopback_range_server data(bytes, fault, {}, scripts);
  auto source = make_ctx(origin, signing::canned, cfg);
  cucascade::test::rest_shutdown_guard close_source{*source};
  auto reader = make_ctx(data, signing::header, cfg);
  auto owner  = std::make_shared<int>(1);
  std::stop_source stop;
  footer_resolve_result opened;
  std::vector<std::uint8_t> out(4096);
  cucascade::test::rest_shutdown_guard close_reader{*reader};
  auto deadline = clock::time_point::max();
  if (test == action::expire) { deadline = clock::now() + 500ms; }
  if (test == action::retry) { deadline = clock::now() + 5s; }
  REQUIRE(source->resolve_footer_for_conditional_read(
    object_path,
    *reader,
    {owner, "latest-ver=true", deadline},
    [&](auto r) { opened = std::move(r); },
    test == action::cancel ? stop.get_token() : std::stop_token{}));
  REQUIRE(opened.object);

  auto const started = clock::now();
  auto result        = reader->host_read_async(*opened.object, 17, out.size(), out.data());
  // This data pool has only one request. Wait for the worker to publish the
  // scheduled retry, not just the 503 completion that precedes scheduling.
  while (reader->stats().retries == 0 && clock::now() < started + 1s) {
    std::this_thread::sleep_for(1ms);
  }
  REQUIRE(reader->stats().retries == 1);
  REQUIRE(data.get_count() == 2);
  REQUIRE_FALSE(result.is_ready());
  auto const queued = clock::now();
  REQUIRE(queued < deadline);
  if (test == action::retry) {
    REQUIRE(std::move(result).get(4s) == out.size());
    CHECK(clock::now() - started >= 2s);
    CHECK(std::equal(out.begin(), out.end(), bytes.begin() + 17));
    check_attempts(data, signing::header, {0, 1, 1});
    return;
  }
  if (test == action::cancel) { stop.request_stop(); }
  auto const trigger = test == action::expire ? deadline : queued;
  try {
    std::move(result).get(4s);
    FAIL("expected a canceled read");
  } catch (std::system_error const& e) {
    CHECK(e.code() == std::errc::operation_canceled);
  }
  auto const delay = clock::now() - trigger;
  CAPTURE(static_cast<int>(cfg.wait_mode),
          std::chrono::duration_cast<std::chrono::milliseconds>(delay).count());
  CHECK(delay >= 0ms);
  CHECK(delay < 500ms);
  check_attempts(data, signing::header, {0, 1});
}

TEST_CASE("conditional footer probes on one origin can complete out of order",
          "[rest][conditional_read][footer_resolve]")
{
  auto cfg                        = split_config();
  cfg.max_connections             = 2;
  cfg.footer_resolve_max_inflight = 2;
  cfg.footer_resolve_stash_budget = 2 * cfg.footer_probe_bytes;
  auto hold                       = std::make_shared<cucascade::test::range_response_control>();
  std::unordered_map<std::string, key_response_script> scripts;
  scripts["a.parquet"].gets = {scripted_response{
    .etag = "\"a\"",
    .body = cucascade::test::response_body_policy{.hold_after_bytes = 0, .control = hold}}};
  scripts["b.parquet"].gets = {scripted_response{.etag = "\"b\""}};
  loopback_range_server origin(payload(4096), {}, {}, std::move(scripts));
  loopback_range_server data(payload(4096));
  auto source = make_ctx(origin, signing::header, cfg);
  cucascade::test::rest_shutdown_guard close_source{*source};
  auto reader = make_ctx(data, signing::header, cfg);
  cucascade::test::rest_shutdown_guard close_reader{*reader};
  std::stop_source stop;
  auto probe = [&](std::string const& path) {
    auto owner = std::make_shared<int>(1);
    footer_resolve_result result;
    bool const admitted = source->resolve_footer_for_conditional_read(
      path,
      *reader,
      {owner, "latest-ver=true"},
      [&](auto r) { result = std::move(r); },
      stop.get_token());
    if (!admitted || result.error || result.path != path || !result.footer || !result.object) {
      return std::string{};
    }
    return std::string{result.object->validation_tag()};
  };

  // On failure, cancel queued opens and release the body before either future joins.
  std::future<std::string> second;
  auto first   = std::async(std::launch::async, probe, "s3://bucket/a.parquet");
  auto cleanup = cucascade::utils::on_scope_exit{[&]() noexcept {
    stop.request_stop();
    hold->release_all();
  }};
  REQUIRE(hold->wait_for_holds(1, 2s));
  second = std::async(std::launch::async, probe, "s3://bucket/b.parquet");
  REQUIRE(second.wait_for(2s) == std::future_status::ready);
  CHECK(second.get() == "\"b\"");
  CHECK(first.wait_for(0s) == std::future_status::timeout);
  hold->release_all();
  REQUIRE(first.wait_for(2s) == std::future_status::ready);
  CHECK(first.get() == "\"a\"");
  CHECK(origin.get_count() == 2);
  CHECK(origin.head_count() == 0);
}

TEST_CASE("two concurrent physical ranges recover independently", "[rest][conditional_read]")
{
  auto cfg              = split_config();
  cfg.min_segment_bytes = cfg.max_segment_bytes = 1U << 20;
  cfg.max_connections                           = 2;
  range_fault_policy fault;
  fault.successful_get_etag = tag_v2;
  auto bytes                = payload(2U << 20);
  // The payload repeats every 256 bytes. Make swapped 1 MiB segments detectable.
  for (std::size_t i = bytes.size() / 2; i < bytes.size(); ++i) {
    bytes[i] ^= 0x80;
  }
  loopback_range_server origin(bytes, fault);
  fault.fail_first_gets      = 2;
  fault.fail_status          = 412;
  fault.get_response_barrier = 2;
  loopback_range_server data(bytes, fault);
  auto source = make_ctx(origin, signing::canned, cfg);
  cucascade::test::rest_shutdown_guard close_source{*source};
  auto reader = make_ctx(data, signing::header, cfg);
  auto owner  = std::make_shared<int>(1);
  footer_resolve_result opened;
  REQUIRE(source->resolve_footer_for_conditional_read(
    object_path, *reader, {owner, "latest-ver=true"}, [&](auto r) { opened = std::move(r); }));
  REQUIRE(opened.object);
  std::vector<std::uint8_t> out(bytes.size());
  cucascade::test::rest_shutdown_guard close_reader{*reader};
  auto result      = reader->host_read_async(*opened.object, 0, out.size(), out.data());
  bool const ready = std::move(result).wait(3s);
  if (!ready) { data.stop(); }  // Also releases a stranded barrier.
  REQUIRE(ready);
  REQUIRE(std::move(result).get() == out.size());
  CHECK(std::equal(out.begin(), out.end(), bytes.begin()));
  auto reqs = data.get_requests();
  REQUIRE(reqs.size() == 4);
  CHECK(data.peak_active_gets() == 2);
  for (auto const& r : reqs) {
    CAPTURE(r.ranges, r.latest_version_params);
    CHECK(r.path == expected_get_path);
    REQUIRE(r.if_match == std::vector<std::string>{tag_v2});
  }
  for (auto const* range : {"bytes=0-1048575", "bytes=1048576-2097151"}) {
    std::vector<std::size_t> flags;
    for (auto const& r : reqs) {
      if (r.ranges == std::vector<std::string>{range}) { flags.push_back(r.latest_version_params); }
    }
    CHECK(flags == std::vector<std::size_t>{0, 1});
  }
}
