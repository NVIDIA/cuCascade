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

// What the tests of the REST drivers share: an object store on the loopback, someone to "sign"
// the requests to it, and driver options that make a test quick.

#include "io/driver/driver_test_utils.hpp"

// The store is written for a test binary that is not built with the library's warnings.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wold-style-cast"
#pragma GCC diagnostic ignored "-Wcast-align"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "io/rest/loopback_range_server.hpp"
#pragma GCC diagnostic pop

#include <cucascade/io/driver/rest_driver.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/rest/authorizer.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace cucascade::test::driver {

using object_store = cucascade::test::loopback_range_server;

/// @p bytes of the pattern the scratch files hold: what the store serves under any key.
[[nodiscard]] inline std::vector<std::uint8_t> patterned(std::size_t bytes)
{
  std::vector<std::uint8_t> content(bytes);
  for (std::size_t i = 0; i < bytes; ++i) {
    content[i] = file_byte(i);
  }
  return content;
}

/// Signs nothing: a request's URL is where the loopback store has the object.
class store_authorizer final : public io::rest::request_authorizer {
 public:
  explicit store_authorizer(std::string endpoint) : _endpoint(std::move(endpoint)) {}

  io::rest::authorized_request authorize(io::rest::object_ref const& object,
                                         io::rest::request_method /*method*/,
                                         std::chrono::seconds /*timeout*/) override
  {
    ++_calls;
    if (_refuses.load()) { throw io::credential_error("store_authorizer: no credentials"); }
    return {_endpoint + "/" + object.bucket + "/" + object.key, {}};
  }

  io::rest::authorized_request authorize_request(io::rest::request_spec const& spec,
                                                 std::chrono::seconds timeout) override
  {
    auto request = authorize(spec.object, spec.method, timeout);
    if (!spec.query.empty()) { request.url.append("?").append(spec.query); }
    return request;
  }

  io::rest::authorized_request authorize_list(std::string_view bucket,
                                              std::string_view canonical_query,
                                              std::chrono::seconds /*timeout*/) override
  {
    ++_calls;
    if (_refuses.load()) { throw io::credential_error("store_authorizer: no credentials"); }
    return {_endpoint + "/" + std::string{bucket} + "?" + std::string{canonical_query}, {}};
  }

  /// Requests signed so far: one for every attempt.
  [[nodiscard]] int calls() const noexcept { return _calls.load(); }
  /// From now on signing fails (or works again).
  void refuse(bool on = true) noexcept { _refuses.store(on); }

 private:
  std::string _endpoint;
  std::atomic<int> _calls{0};
  std::atomic<bool> _refuses{false};
};

/// Options of a driver that talks to @p store over @p connections: retries come at once, and a
/// read of a megabyte is already cut in several GETs.
[[nodiscard]] inline io::driver::rest_options options_for(object_store const& store,
                                                          std::size_t connections = 4)
{
  io::driver::rest_options options;
  options.authorizer                = std::make_shared<store_authorizer>(store.endpoint());
  options.config.max_connections    = connections;
  options.config.retry_backoff_base = std::chrono::milliseconds{1};
  options.config.retry_jitter       = std::chrono::milliseconds{0};
  options.config.min_segment_bytes  = 64UL << 10;
  options.config.max_segment_bytes  = 256UL << 10;
  options.config.request_timeout_s  = 10;
  return options;
}

/// The signer of @p options, to count its calls or make it fail.
[[nodiscard]] inline store_authorizer& signer_of(io::driver::rest_options const& options)
{
  return static_cast<store_authorizer&>(*options.authorizer);
}

/// An object of @p size under @p key, as the caller of a read names it.
[[nodiscard]] inline io::driver::rest_object object_of(std::string key,
                                                       std::uint64_t size,
                                                       std::string etag = {})
{
  io::driver::rest_object object;
  object.bucket = "bucket";
  object.key    = std::move(key);
  object.size   = size;
  object.etag   = std::move(etag);
  return object;
}

}  // namespace cucascade::test::driver
