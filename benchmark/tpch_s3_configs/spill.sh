#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Spills of GPU tables to S3 over plain HTTP: fill 75 % of each GPU with q1 tables, convert them
# to host tables, PUT them as 1-16 MiB objects with 1, 4 and 8 writer threads per GPU (64
# connections each).  Measured, 16 MiB PUTs, 2 GPUs:
#   ZEROCOPY=1 (default): 4 threads/GPU 39.1 GiB/s (steady 45.5), 8 threads/GPU 41.0 (steady
#                         44.6); one thread with 256 connections ~21 GiB/s, with 1024 ~30
#   ZEROCOPY=0:           8 threads/GPU 38.6 (steady 46.1); ~3.5 GiB/s per writer thread
# Zero-copy sends pin the PUT bodies against RLIMIT_MEMLOCK: raise it (the script tries
# `ulimit -l unlimited`; else `sudo prlimit --pid $$ --memlock=unlimited:unlimited` first), or
# the sends over the limit are copied.
# NIC: 16 queues, IRQs on 0-7 and 24-31 (nic_queues.sh 16); 8 queues cap writes at 25-28 GiB/s.
# Writes and deletes under SPILL_URI (default s3://<dataset bucket>/spill_bench).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
spill_args=()
if [[ -n "${SPILL_URI:-}" ]]; then spill_args=(--spill_uri "${SPILL_URI}"); fi
if [[ "${ZEROCOPY:-1}" == 1 ]]; then
  ulimit -l unlimited 2> /dev/null || echo "RLIMIT_MEMLOCK is $(ulimit -l) KiB: sends over it are copied" >&2
  spill_args+=(--send_zerocopy --notsent_lowat 4MiB)
fi
exec "${SPILL}" --profile "${PROFILE}" --queries 1 \
  --n_gpu "${N_GPU:-2}" --n_threads 8 --readers_per_gpu 8 --connection_per_driver 128 \
  --h2d_chunk 4MiB --staging_slots 64 "${NET_ARGS[@]}" \
  --fill_fraction 0.75 --put_sizes "${PUT_SIZES:-1,2,4,8,16}" \
  --writer_threads "${WRITER_THREADS:-1,4,8}" --write_connections 64 \
  "${spill_args[@]}" "$@"
