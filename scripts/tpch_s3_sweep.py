#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sweeps of cucascade_tpch_s3_scan_benchmark, and a summary of its JSON lines.

S3's throughput for a dataset depends on how hard it was read in the minutes before, so `run`
interleaves configurations: every round runs each one once, in a rotated order.

  tpch_s3_sweep.py run OUT.jsonl ROUNDS 'common args' 'label=args' ['label=args' ...]
  tpch_s3_sweep.py summary OUT.jsonl [label ...]
"""
import json
import shlex
import subprocess
import sys
from pathlib import Path

BIN = Path(__file__).resolve().parent.parent / (
    "build/release/benchmark/cucascade_tpch_s3_scan_benchmark"
)
GiB = 1 << 30
MiB = 1 << 20


def run(out: str, rounds: int, common: str, specs: list[str]) -> None:
    configs = [spec.partition("=")[::2] for spec in specs]
    for r in range(rounds):
        order = configs[r % len(configs) :] + configs[: r % len(configs)]
        for label, args in order:
            cmd = [str(BIN), *shlex.split(common), *shlex.split(args)]
            cmd += ["--json", out, "--label", label]
            print(f"## round {r} {label}: {' '.join(cmd[1:])}", flush=True)
            p = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            for line in p.stdout.splitlines():
                if line.startswith(("TOTAL", "error")) or "failed" in line:
                    print("   ", line, flush=True)
            if p.returncode not in (0, 2):
                print(p.stdout[-3000:])


def summary(path: str, labels: set[str]) -> None:
    print(
        f"{'label':30} {'q':>3} {'GiB/s':>6} {'nic':>6} {'stdy':>6} {'pk1s':>6} "
        f"{'lease/drv':>9} {'leaseSum':>8} {'GETmean':>7} {'GETms':>5} {'infl':>5} "
        f"{'irqC':>5} {'othC':>5} {'retry':>5} {'err':>3}"
    )
    for line in open(path):
        r = json.loads(line)
        if labels and r["label"] not in labels:
            continue
        total_bytes = total_s = 0
        for q in r["runs"]:
            if q["warmup"]:
                continue
            d = q.get("drivers", {})
            gets = d.get("gets", 0)
            mean_get = d.get("get_bytes", 0) / gets / MiB if gets else 0
            get_ms = 1e3 * d.get("get_s", 0) / gets if gets else 0
            inflight = d.get("get_s", 0) / q["wall_s"] if q["wall_s"] else 0
            total_bytes += q["bytes"]
            total_s += q["wall_s"]
            print(
                f"{r['label'][:30]:30} {q['query']:>3} {q['gib_s']:6.2f} "
                f"{q['nic_gib_s']:6.2f} {q['steady_gib_s']:6.2f} {q['peak_gib_s']:6.2f} "
                f"{q.get('leased_max', 0) / MiB:8.0f}M {q.get('leased_sum', 0) / GiB:7.1f}G "
                f"{mean_get:6.1f}M {get_ms:5.0f} {inflight:5.0f} "
                f"{q['cpu_irq']['busy']:5.1f} {q['cpu_other']['busy']:5.1f} "
                f"{d.get('retries', 0):5d} {q['errors']:3d}"
            )
        if total_s:
            print(f"{r['label'][:30]:30} ALL {total_bytes / GiB / total_s:6.2f}")


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5:])
    elif len(sys.argv) >= 3 and sys.argv[1] == "summary":
        summary(sys.argv[2], set(sys.argv[3:]))
    else:
        print(__doc__)
        sys.exit(1)
