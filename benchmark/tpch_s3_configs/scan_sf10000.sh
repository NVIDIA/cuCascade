#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Scans of cold data (SF10K, GET latency ~200 ms), and the setting for warm data too: 3 task
# threads per driver (24 per GPU, 8 drivers per GPU) x 256 connections, 4 MiB chunks x 128 slots
# = 512 MiB of staging per driver, 8 GiB in all.  Measured 30.0 GiB/s (--mode io) and 28.1 GiB/s
# (--mode decode) over queries 1,5,6,7,18,21 of SF10K; 28.8 GiB/s (io) on SF3K.
# NIC: 8 queues, IRQs on CPUs 0-7 (nic_queues.sh 8).  Usage: scan_sf10000.sh [extra args]
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
exec "${SCAN}" "${dataset_args[@]}" --profile "${PROFILE}" \
  --queries "${QUERIES:-1,5,6,7,18,21}" --mode "${MODE:-decode}" \
  --n_gpu "${N_GPU:-2}" --n_threads 24 --readers_per_gpu 8 --thread_pin set \
  --connection_per_driver 256 --h2d_chunk 4MiB --staging_slots 128 \
  --min_io 4MiB --max_io 16MiB "${NET_ARGS[@]}" \
  --warmup 1 --iterations 1 "$@"
