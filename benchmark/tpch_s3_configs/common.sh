#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Shared by the TPC-H S3 experiment scripts.  Override with the environment:
#   BUILD    build directory with the benchmarks (default: <repo>/build/release)
#   DATASET  s3:// prefix of the TPC-H dataset (a profile is built from it on first use)
#   PROFILE  dataset profile JSON (default: ./tpch_tables.json)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"
BUILD="${BUILD:-${REPO}/build/release}"
SCAN="${BUILD}/benchmark/cucascade_tpch_s3_scan_benchmark"
SPILL="${BUILD}/benchmark/cucascade_tpch_s3_spill_benchmark"
PROFILE="${PROFILE:-tpch_tables.json}"
DATASET="${DATASET:-}"
dataset_args=()
if [[ -n "${DATASET}" ]]; then dataset_args=(--dataset "${DATASET}"); fi

# Socket and transport settings every experiment used.
NET_ARGS=(--min_mtu 8000 --receive_buffer 1MiB --so_rcvbuf 256KiB --cuda_sync blocking)
