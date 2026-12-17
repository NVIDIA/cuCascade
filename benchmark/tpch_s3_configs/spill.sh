#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Spills of GPU tables to S3 over plain HTTP: fill 75 % of each GPU with q1 tables, convert them
# to host tables, PUT them as 1-16 MiB objects with 1, 4 and 8 writer threads per GPU (64
# connections each).  Measured 44.6-46.1 GiB/s steady (best second 46.3, ~400 Gbps) with 8
# threads per GPU and 16 MiB PUTs, and ~3.5 GiB/s per writer thread.
# NIC: 16 queues, IRQs on 0-7 and 24-31 (nic_queues.sh 16); 8 queues cap writes at 25-28 GiB/s.
# Writes and deletes under SPILL_URI (default s3://<dataset bucket>/spill_bench).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
spill_args=()
if [[ -n "${SPILL_URI:-}" ]]; then spill_args=(--spill_uri "${SPILL_URI}"); fi
exec "${SPILL}" --profile "${PROFILE}" --queries 1 \
  --n_gpu "${N_GPU:-2}" --n_threads 8 --readers_per_gpu 8 --connection_per_driver 128 \
  --h2d_chunk 4MiB --staging_slots 64 "${NET_ARGS[@]}" \
  --fill_fraction 0.75 --put_sizes "${PUT_SIZES:-1,2,4,8,16}" \
  --writer_threads "${WRITER_THREADS:-1,4,8}" --write_connections 64 \
  "${spill_args[@]}" "$@"
