/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "utils/test_memory_resources.hpp"

#include <cucascade/memory/common.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>

#include <catch2/catch_all.hpp>

#include <cstddef>
#include <memory>
#include <stdexcept>

using namespace cucascade::memory;

namespace {

std::unique_ptr<memory_reservation_manager> make_manager()
{
  reservation_manager_configurator builder;
  builder.set_gpu_usage_limit(256ull << 20);
  builder.set_gpu_memory_resource_factory(cucascade::test::make_shared_current_device_resource);
  builder.set_reservation_fraction_per_gpu(0.75);
  builder.set_per_numa_region_capacity(256ull << 20);
  builder.use_gpu_id_as_host_id();
  builder.set_reservation_fraction_per_numa_region(0.75);
  return std::make_unique<memory_reservation_manager>(builder.build());
}

}  // namespace

// An allocation can outlive the reservation it was made under, and a later reservation can be
// allocated at the released one's address. The resource keeps reservations by uuid, which is never
// reused, so whatever address the new reservation gets, the orphaned allocation must never reach
// its accounting: freeing the allocation gives its blocks back to the resource, and growing it is
// refused.

// Freeing an allocation after its reservation was released, while another reservation is alive,
// returns its bytes to the resource and leaves the other reservation's accounting alone.
TEST_CASE("Freeing an allocation after its reservation was released returns its bytes",
          "[fixed_size_host][reservation]")
{
  auto manager = make_manager();
  auto* space  = manager->get_memory_space(Tier::HOST, 0);
  REQUIRE(space != nullptr);
  auto* mr = space->get_memory_resource_of<Tier::HOST>();
  REQUIRE(mr != nullptr);

  constexpr std::size_t bytes = 4ull << 20;
  auto const available_before = mr->get_available_memory();
  auto const allocated_before = mr->get_total_allocated_bytes();

  // R1, an allocation under it, then R1 released while the allocation lives on
  auto r1         = reservation::create(*space, mr->reserve(bytes));
  auto allocation = mr->allocate_multiple_blocks(bytes, r1.get());
  r1.reset();
  REQUIRE(mr->get_active_reservation_count() == 0);
  REQUIRE(mr->get_total_allocated_bytes() == allocated_before + bytes);  // the allocation's blocks

  // R2, then the allocation freed while R2 is alive: its blocks go back, R2 is not credited
  auto r2 = reservation::create(*space, mr->reserve(bytes));
  allocation.reset();
  REQUIRE(mr->get_active_reservation_count() == 1);
  REQUIRE(mr->get_total_reserved_bytes() == bytes);                      // R2's, untouched
  REQUIRE(mr->get_total_allocated_bytes() == allocated_before + bytes);  // R2's reservation alone

  r2.reset();
  REQUIRE(mr->get_active_reservation_count() == 0);
  REQUIRE(mr->get_total_allocated_bytes() == allocated_before);
  REQUIRE(mr->get_available_memory() == available_before);
}

// Growing an allocation after its reservation was released is refused: it takes no blocks, and
// another reservation's spare capacity is not charged.
TEST_CASE("Growing an allocation after its reservation was released takes nothing",
          "[fixed_size_host][reservation]")
{
  auto manager = make_manager();
  auto* space  = manager->get_memory_space(Tier::HOST, 0);
  REQUIRE(space != nullptr);
  auto* mr = space->get_memory_resource_of<Tier::HOST>();
  REQUIRE(mr != nullptr);
  auto const block = mr->get_block_size();

  // R1 of one block, fully allocated, then released while the allocation lives on
  auto r1         = reservation::create(*space, mr->reserve(block));
  auto allocation = mr->allocate_multiple_blocks(block, r1.get());
  r1.reset();

  // R2 with a block of spare capacity
  auto r2                     = reservation::create(*space, mr->reserve(2 * block));
  auto const blocks_before    = allocation->size();
  auto const free_before      = mr->get_free_blocks();
  auto const allocated_before = mr->get_total_allocated_bytes();

  REQUIRE_FALSE(allocation->grow_by(block));
  REQUIRE(allocation->size() == blocks_before);
  REQUIRE(mr->get_free_blocks() == free_before);
  REQUIRE(mr->get_total_allocated_bytes() == allocated_before);
}

// A reservation can be shrunk to a size of the caller's choosing: above what is allocated under it
// (unused room stays reserved) or below it (the allocations past the new end stay allocated and are
// charged like any others).
TEST_CASE("A reservation shrinks to a chosen size around its allocations",
          "[fixed_size_host][reservation]")
{
  auto manager = make_manager();
  auto* space  = manager->get_memory_space(Tier::HOST, 0);
  REQUIRE(space != nullptr);
  auto* mr = space->get_memory_resource_of<Tier::HOST>();
  REQUIRE(mr != nullptr);

  auto const block = mr->get_block_size();
  auto const base  = mr->get_total_allocated_bytes();
  auto charged     = [&] { return mr->get_total_allocated_bytes() - base; };

  auto r = reservation::create(*space, mr->reserve(8 * block));
  REQUIRE(r);
  REQUIRE(charged() == 8 * block);
  auto allocation = mr->allocate_multiple_blocks(2 * block, r.get());
  REQUIRE(charged() == 8 * block);

  // Above what is allocated: the rest of the room stays reserved.
  CHECK(mr->shrink_reservation_to(*r, 5 * block) == 5 * block);
  CHECK(r->size() == 5 * block);
  CHECK(charged() == 5 * block);
  // Not a shrink: nothing changes.
  CHECK(mr->shrink_reservation_to(*r, 9 * block) == 5 * block);
  CHECK(charged() == 5 * block);

  // Below what is allocated: one block is now past the end and stays charged.
  CHECK(mr->shrink_reservation_to(*r, block) == block);
  CHECK(r->size() == block);
  CHECK(charged() == 2 * block);
  // Its return is credited; the block inside only frees room in the reservation.
  allocation.reset();
  CHECK(charged() == block);

  // The reservation is still a working one: it grows, takes allocations, and rounds up.
  CHECK(r->grow_by(2 * block));
  CHECK(charged() == 3 * block);
  auto again = mr->allocate_multiple_blocks(3 * block, r.get());
  CHECK(charged() == 3 * block);
  CHECK(mr->shrink_reservation_to(*r, 1) == block);
  CHECK(charged() == 3 * block);
  CHECK(mr->shrink_reservation_to(*r, 0) == 0);
  CHECK(charged() == 3 * block);
  again.reset();
  CHECK(charged() == 0);

  r.reset();
  CHECK(mr->get_total_allocated_bytes() == base);

  // A reservation of another resource is refused.
  auto* gpu = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(gpu != nullptr);
  auto gpu_reservation = gpu->make_reservation_or_null(1 << 20);
  REQUIRE(gpu_reservation);
  CHECK_THROWS_AS(mr->shrink_reservation_to(*gpu_reservation, 0), std::invalid_argument);
}
