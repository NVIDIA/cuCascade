#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Scans of warm data (SF3K, GET latency 60-70 ms): 16 drivers (8 per GPU) x 256 connections,
# 4 MiB chunks x 64 slots = 256 MiB of staging per driver, 4 GiB in all.  Measured 30.1-30.9
# GiB/s (--mode io) and 27.7-27.9 GiB/s (--mode decode) over queries 1,5,6,7,18,21 on 2 GPUs.
# NIC: 8 queues, IRQs on CPUs 0-7 (nic_queues.sh 8).  Usage: scan_sf3000.sh [extra args]
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
exec "${SCAN}" "${dataset_args[@]}" --profile "${PROFILE}" \
  --queries "${QUERIES:-1,5,6,7,18,21}" --mode "${MODE:-decode}" \
  --n_gpu "${N_GPU:-2}" --n_threads 8 --readers_per_gpu 8 \
  --connection_per_driver 256 --h2d_chunk 4MiB --staging_slots 64 \
  --min_io 4MiB --max_io 16MiB "${NET_ARGS[@]}" \
  --warmup 1 --iterations 1 "$@"
