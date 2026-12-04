/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <catch2/catch_all.hpp>

#include <cstdlib>

namespace cucascade::test {

/// True when the environment demands that hardware-gated tests run instead of skipping.
/// Set CUCASCADE_REQUIRE_HARDWARE=1 on runners that are expected to have the hardware.
inline bool hardware_required()
{
  char const* value = std::getenv("CUCASCADE_REQUIRE_HARDWARE");
  return value != nullptr && value[0] != '\0' && value[0] != '0';
}

}  // namespace cucascade::test

/// Skips the current test because required hardware is missing, or fails it when the
/// environment requires the hardware to be present.
#define CUCASCADE_SKIP_MISSING_HARDWARE(message)                   \
  do {                                                             \
    if (::cucascade::test::hardware_required()) { FAIL(message); } \
    SKIP(message);                                                 \
  } while (false)
