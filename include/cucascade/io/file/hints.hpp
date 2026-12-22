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

#include <cucascade/io/object_identity.hpp>

#include <cstdint>
#include <string>

/**
 * @file hints.hpp
 * @brief What a job says of the I/O it is about to do, when it asks an @c io_executor for a
 *        ticket.
 */

namespace cucascade::io::file {

/// The memory a job reads into or writes from.
enum class io_capabilities : std::uint8_t { HOST, DEVICE, ALL };

/// The direction of a job's I/O.
enum class io_intent : std::uint8_t { IN, OUT, IN_OUT };

/// What a job is: it decides which drivers serve it and whether its ticket waits for capacity.
enum class io_priority : std::uint8_t { PREFETCHING, METADATA, SPILLING, TASK, SINK };

/// Where files are, as far as the drivers differ.
enum class store_kind : std::uint8_t { local, gds, s3 };

/// Where a job runs and what it reads.  A field left at its default is taken from the calling
/// thread (see @c io_executor::register_thread).
struct placement {
  int gpu{-1};   ///< the GPU of the job's device memory and streams
  int numa{-1};  ///< the NUMA node of a job without a GPU
  store_kind kind{store_kind::local};
  /// Of kind s3: which of the executor's stores (see io_executor::add_store).
  int store{0};
  /// The file system of the job's files (`statfs` `f_type`), 0 when unknown: for the staging
  /// policy.
  std::uint64_t fs_type{0};
};

/// A file and the version of it that was opened: two files of equal identity hold the same
/// bytes.
struct file_identity {
  std::string uri;
  object_identity id;
};

}  // namespace cucascade::io::file
