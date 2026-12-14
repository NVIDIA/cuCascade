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

/**
 * @file io_execution.hpp
 * @brief The I/O execution contract: execution capacity, attachable storage and copy completion
 *        as three separate lifetimes.
 *
 * Design and rationale: docs/io/io-execution-plan.md.  Clarifications of the contract that the
 * plan leaves open are recorded in docs/io/io-execution-contract.md.
 *
 * | Header | What it defines |
 * |---|---|
 * | execution/types.hpp | capabilities, capacity, traffic classes, placement, errors |
 * | execution/owned_span.hpp | a span plus what keeps it alive |
 * | execution/notifier.hpp | execution-return and storage-return notifications |
 * | execution/ledger.hpp | the unit ledger of a driver and @c execution_lease |
 * | execution/operation.hpp | the shared state of a submitted operation, with cancellation |
 * | execution/staged_result.hpp | RX/TX requests, staged results, coverage, copy plans |
 * | execution/range_planner.hpp | physical ranges for a list of extents |
 * | execution/request_state.hpp | how every context validates, plans and settles a request |
 * | execution/context.hpp | @c rx_context and @c tx_context |
 * | execution/copy.hpp | copy completion, independent of the transport |
 * | execution/storage.hpp | backed windows of real allocator blocks |
 * | execution/read_handle.hpp | the public I/O handle: register, attach, start, promote, cover |
 * | execution/managed_reader.hpp | the managed adapter: default staging over RX and copies |
 * | execution/read_route.hpp | the path of a datasource's reads to its assigned context |
 * | execution/arena_slots.hpp | the reservable slots of a shared device arena |
 * | execution/driver_core.hpp | queues, unit accounting and delivery for a backend's driver |
 * | execution/lane_context.hpp | RX/TX contexts whose units are blocking lanes (cuFile) |
 *
 * None of these includes a CUDA, cuDF or RMM header.  Three more are not part of the umbrella:
 * execution/host_block_pool.hpp (a storage pool over the fixed-size HOST resource; it pulls in
 * the memory layer), execution/managed_ioctx.hpp (the managed @c ioctx path and the read calls
 * of a route; it names CUDA stream types) and execution/testing/ (a fake backend, storage pool
 * and copy engine for host-only tests).
 */

#include <cucascade/io/execution/arena_slots.hpp>
#include <cucascade/io/execution/context.hpp>
#include <cucascade/io/execution/copy.hpp>
#include <cucascade/io/execution/driver_core.hpp>
#include <cucascade/io/execution/lane_context.hpp>
#include <cucascade/io/execution/ledger.hpp>
#include <cucascade/io/execution/managed_reader.hpp>
#include <cucascade/io/execution/notifier.hpp>
#include <cucascade/io/execution/operation.hpp>
#include <cucascade/io/execution/owned_span.hpp>
#include <cucascade/io/execution/range_planner.hpp>
#include <cucascade/io/execution/read_handle.hpp>
#include <cucascade/io/execution/read_route.hpp>
#include <cucascade/io/execution/request_state.hpp>
#include <cucascade/io/execution/staged_result.hpp>
#include <cucascade/io/execution/storage.hpp>
#include <cucascade/io/execution/types.hpp>
