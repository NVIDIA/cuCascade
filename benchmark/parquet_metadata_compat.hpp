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

#pragma once

#include <cudf/io/parquet_schema.hpp>

#include <memory>

/**
 * @file
 * Access the `FileMetaData` returned by `hybrid_scan_reader::parquet_metadata()`, which cudf
 * 27.02 returns as `std::shared_ptr<FileMetaData const>` and earlier versions return by value.
 * Keep the returned object alive while the reference is in use.
 *
 * TODO: drop this once the minimum supported cudf version is 27.02.
 */
namespace cucascade::bench {

[[nodiscard]] inline cudf::io::parquet::FileMetaData const& file_metadata(
  cudf::io::parquet::FileMetaData const& metadata)
{
  return metadata;
}

[[nodiscard]] inline cudf::io::parquet::FileMetaData const& file_metadata(
  std::shared_ptr<cudf::io::parquet::FileMetaData const> const& metadata)
{
  return *metadata;
}

}  // namespace cucascade::bench
