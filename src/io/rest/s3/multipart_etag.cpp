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

#include "io/rest/write/upload.hpp"

#include <openssl/evp.h>

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>

namespace cucascade::io::rest::detail {

namespace {

int hex_value(char c) noexcept
{
  if (c >= '0' && c <= '9') { return c - '0'; }
  if (c >= 'a' && c <= 'f') { return c - 'a' + 10; }
  if (c >= 'A' && c <= 'F') { return c - 'A' + 10; }
  return -1;
}

}  // namespace

std::string multipart_etag(std::span<std::string const> part_etags)
{
  if (part_etags.empty()) { return {}; }
  std::string digests;
  digests.reserve(part_etags.size() * 16);
  for (auto const& tag : part_etags) {
    std::string_view bare{tag};
    if (bare.size() >= 2 && bare.front() == '"' && bare.back() == '"') {
      bare = bare.substr(1, bare.size() - 2);
    }
    if (bare.size() != 32) { return {}; }
    for (std::size_t i = 0; i < 32; i += 2) {
      int const hi = hex_value(bare[i]);
      int const lo = hex_value(bare[i + 1]);
      if (hi < 0 || lo < 0) { return {}; }
      digests.push_back(static_cast<char>((hi << 4) | lo));
    }
  }
  std::array<unsigned char, EVP_MAX_MD_SIZE> md{};
  unsigned int len = 0;
  if (EVP_Digest(digests.data(), digests.size(), md.data(), &len, EVP_md5(), nullptr) != 1 ||
      len != 16) {
    return {};
  }
  static constexpr char digits[] = "0123456789abcdef";
  std::string out;
  out.reserve(40);
  for (unsigned int i = 0; i < len; ++i) {
    out.push_back(digits[md[i] >> 4]);
    out.push_back(digits[md[i] & 0xF]);
  }
  out += "-" + std::to_string(part_etags.size());
  return out;
}

}  // namespace cucascade::io::rest::detail
