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

#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/execution/managed_ioctx.hpp>
#include <cucascade/io/types.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace cucascade::io {
class ioctx;
}

namespace cucascade::io::detail {

/// Settle every fragment of the scattered slices of @p slices with @p success.
void settle_scattered(std::span<prepared_io_slice const> slices, bool success) noexcept;

/**
 * @brief The managed read calls of one @c ioctx on its RX contexts: a reader, with its floor of
 *        staging, per host RX context.
 *
 * It borrows the contexts: they belong to the reactors of the @c ioctx that owns this object, so
 * a reference from here would keep that @c ioctx alive for ever.  The owner closes it
 * (@ref close) before its reactors go; nothing reaches a context after that.
 */
class managed_execution {
 public:
  /// @throws std::invalid_argument for an incomplete config; an @c io_exec_errc::not_supported
  ///         error when @p owner has no RX context that reads into host memory; whatever taking
  ///         the staging floor throws.
  managed_execution(ioctx& owner, managed_execution_config config);

  /// Whether @p slices is a request this path serves: plain reads into caller memory, host
  /// (one address or scattered fragments) or device, without a cache completion.
  [[nodiscard]] static bool takes(std::span<prepared_io_slice const> slices) noexcept;

  [[nodiscard]] exec::semi_future<std::size_t> readv(
    io_object const& object, std::vector<prepared_io_slice>&& slices) noexcept;

  /// Stop issuing.  Reads in flight drain; waiting ones fail with @c io_exec_errc::shutdown.
  void close() noexcept;

 private:
  struct entry {
    std::shared_ptr<managed_reader> reader;
    std::shared_ptr<leased_route> route;
    int device{-1};
    int numa_node{-1};
  };

  [[nodiscard]] read_route& pick(routed_read const& request, int numa_node) noexcept;

  std::vector<entry> _entries;
  std::function<int(std::uint8_t const*)> _device_of;
  std::atomic<std::size_t> _next{0};
};

}  // namespace cucascade::io::detail
