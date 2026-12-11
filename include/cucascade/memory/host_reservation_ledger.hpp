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

/**
 * @file host_reservation_ledger.hpp
 * @brief Public header for @c cucascade::memory::host_reservation_ledger together with the complete
 * @c cucascade::memory::reserved_arena, @c cucascade::memory::notification_channel, and
 * @c cucascade::memory::pinned_host_pool_memory_resource definitions needed to construct a ledger
 * and manage the @c std::unique_ptr<reserved_arena> handles returned by @c reserve() and
 * @c reserve_upto().
 */

#include <cucascade/memory/detail/host_reservation_ledger_decl.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/notification_channel.hpp>
#include <cucascade/memory/pinned_host_pool_memory_resource.hpp>
