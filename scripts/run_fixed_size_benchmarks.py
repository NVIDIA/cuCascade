#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the fixed_size_host_memory_resource benchmarks and write a markdown report.

Runs ``cucascade_fixed_size_benchmarks`` (throughput/latency through Google
Benchmark, then growth under load and the sparsity traces), stores the raw
output under an output directory and generates ``report.md`` plus CSV extracts.

    python scripts/run_fixed_size_benchmarks.py --exe <build dir>/benchmark/cucascade_fixed_size_benchmarks \
        --label baseline --repeat 3                     # results/fixed_size/<timestamp>-baseline/
    python scripts/run_fixed_size_benchmarks.py --quick                       # smoke run
    python scripts/run_fixed_size_benchmarks.py --baseline results/fixed_size/<dir>   # before/after
    python scripts/run_fixed_size_benchmarks.py --report-only <dir> [--baseline <dir>]

Memory safety is enforced by the executable (budget 2 GiB by default, refused
above 8 GiB or above a quarter of MemAvailable; every upstream byte-capped);
``--budget-gib`` is passed through. The run refuses to start when the 1-minute
load average is above --max-load (default 1.0): it waits up to --wait-idle
seconds for it to drop before each run, then gives up, unless --allow-busy.
Without --exe the newest ``build/*/benchmark/cucascade_fixed_size_benchmarks``
is used. Arguments after ``--`` go to the benchmark executable.

Uses helpers of scripts/run_pinned_allocator_benchmarks.py (same directory).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_pinned_allocator_benchmarks as common  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
EXE_NAME = "cucascade_fixed_size_benchmarks"
MIB = float(1 << 20)
GIB = float(1 << 30)
NAN = math.nan

num = common.num
fmt = common.fmt
fmt_g = common.fmt_g
fmt_ns = common.fmt_ns
fmt_mib = common.fmt_mib
fmt_pct = common.fmt_pct
table = common.table

WORKLOADS = {
    "pair": "1a. pair: allocate n blocks, return them",
    "mix": "1b. random live set: return a random slot's allocation, allocate 1..64 blocks",
    "prodcons": "1c. producer/consumer: thread i allocates and releases the raw blocks, "
    "thread n/2 + i returns them",
    "pair_res": "1e. pair under a long-lived reservation per thread",
    "reserve_cycle": "1e. reserve, allocate under the reservation, return, release the "
    "reservation",
}


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


def run_logged(cmd: list[str], log: Path) -> float:
    """Runs cmd, echoing and logging its output; returns the wall time. The child
    never outlives this call (its pinned memory goes with it)."""
    start = time.monotonic()
    with log.open("w") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                f.write(line)
            rc = proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if rc != 0:
        raise SystemExit(f"{cmd[0]} exited with {rc}; see {log}")
    return time.monotonic() - start


def find_exe(args) -> Path:
    if args.exe:
        return args.exe
    if args.build_dir:
        return args.build_dir / "benchmark" / EXE_NAME
    found = sorted(
        (REPO / "build").glob(f"*/benchmark/{EXE_NAME}"),
        key=lambda p: p.stat().st_mtime,
    )
    if not found:
        raise SystemExit(f"no build/*/benchmark/{EXE_NAME}; build it or pass --exe")
    return found[-1]


def gpu_apps() -> list[dict]:
    """Compute processes on the GPU with their memory and current CPU use."""
    out = common.capture(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader",
        ]
    )
    apps = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        cpu = common.capture(["ps", "-o", "pcpu=", "-p", parts[0]])
        apps.append(
            {
                "pid": int(parts[0]),
                "name": parts[1],
                "gpu_memory": parts[2],
                "cpu_pct": cpu,
            }
        )
    return apps


def meminfo() -> dict:
    out = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable", "MemFree"):
                out[key] = float(rest.split()[0]) * 1024.0
    except OSError:
        pass
    return out


def summary_of(log: Path) -> dict:
    """The FS_SUMMARY line the executable prints at the end."""
    try:
        for line in reversed(log.read_text().splitlines()):
            if line.startswith("FS_SUMMARY:"):
                return json.loads(line[len("FS_SUMMARY:") :])
    except (OSError, json.JSONDecodeError):
        pass
    return {}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def median(values: list[float]) -> float:
    vals = [v for v in values if not math.isnan(v)]
    return statistics.median(vals) if vals else NAN


def parse_throughput(path: Path) -> list[dict]:
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    cells = []
    for b in data.get("benchmarks", []):
        if "aggregate_name" in b:
            continue
        name = (b.get("run_name") or b["name"]).replace("/iterations:1/manual_time", "")
        parts = name.split("/")
        # tp/<workload>/<upstream>/<geometry>/b:<blocks>/t:<threads>
        cell = dict(b)
        cell["key"] = name
        cell["workload"] = parts[1]
        cell["upstream"] = parts[2]
        cell["geometry"] = parts[3]
        cell["blocks_s"] = parts[4][2:]
        cell["threads_n"] = int(parts[5][2:])
        msg = b.get("error_message") if b.get("error_occurred") else None
        cell["skipped"] = msg if msg and msg.startswith("skipped (budget)") else None
        cell["error"] = msg if msg and not cell["skipped"] else None
        cells.append(cell)
    return cells


def combine_cells(runs: list[list[dict]]) -> list[dict]:
    """First run's cells with numeric fields replaced by the median over runs."""
    by_key: dict[str, list[dict]] = {}
    for cells in runs:
        for c in cells:
            by_key.setdefault(c["key"], []).append(c)
    out = []
    for cs in by_key.values():
        base = dict(cs[0])
        ok = [c for c in cs if not c["error"] and not c["skipped"]]
        if ok:
            base["error"] = None
            base["skipped"] = None
            for k, v in ok[0].items():
                if (
                    isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and k != "threads_n"
                ):
                    base[k] = median([num(c.get(k)) for c in ok])
        base["ns_per_op_runs"] = [num(c.get("ns_per_op")) for c in ok]
        base["runs_ok"] = len(ok)
        out.append(base)
    return out


def record_key(r: dict) -> tuple:
    if r.get("family") == "captest":
        return ("captest", r["upstream"], r.get("limit"))
    if r.get("family") == "growth":
        return ("growth", r["upstream"], r["geometry"], r["threads"], r.get("blocks"))
    return (
        "sparsity",
        r["upstream"],
        r["geometry"],
        r["threads"],
        r.get("free_fraction"),
    )


def combine_records(runs: list[list[dict]]) -> list[dict]:
    """Growth records: scalar fields become the median over runs. Sparsity
    records are deterministic at one thread; the first run is shown."""
    by_key: dict[tuple, list[dict]] = {}
    for records in runs:
        for r in records:
            by_key.setdefault(record_key(r), []).append(r)
    out = []
    for rs in by_key.values():
        base = dict(rs[0])
        ok = [r for r in rs if "error" not in r]
        if ok and base.get("family") == "growth":
            base = dict(ok[0])
            for k, v in ok[0].items():
                if (
                    isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and k
                    not in (
                        "threads",
                        "blocks",
                        "seed",
                    )
                ):
                    base[k] = median([num(r.get(k)) for r in ok])
            base["stall_ms_max_runs"] = [num(r.get("stall_ms_max")) for r in ok]
        elif ok:
            base = dict(ok[0])
        out.append(base)
    return out


class Results:
    def __init__(self, out_dir: Path):
        self.dir = out_dir
        self.runs = common.run_dirs(out_dir)
        self.machines = [common.load_json(r / "machine.json") for r in self.runs]
        tp = [parse_throughput(r / "throughput.json") for r in self.runs]
        tp = [t for t in tp if t]
        self.nruns = max(len(tp), 1)
        self.cells = combine_cells(tp) if tp else []
        mem = [common.load_json(r / "memory.json") for r in self.runs]
        self.records = combine_records([m.get("records", []) for m in mem if m])
        self.ctx = {}
        for m in mem:
            if m.get("context"):
                self.ctx = m["context"]
                break
        tp_json = self.runs[0] / "throughput.json"
        self.tp_ctx = dict(self.ctx)
        if tp_json.exists():
            gb = json.loads(tp_json.read_text()).get("context", {})
            if "fs_context" in gb:
                self.tp_ctx = json.loads(gb["fs_context"])
        if not self.ctx:
            self.ctx = self.tp_ctx
        self.cell_by_key = {c["key"]: c for c in self.cells}
        self.record_by_key = {record_key(r): r for r in self.records}

    def machine(self) -> dict:
        return self.machines[0] if self.machines else {}


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------


def ba(cur: float, base: float | None, f=fmt_ns, lower_is_better: bool = True) -> str:
    """'<now>' or '<baseline> -> <now> (x ratio)' when a baseline is given."""
    if base is None:
        return f(cur)
    cur_n, base_n = num(cur), num(base)
    if math.isnan(base_n):
        return f"- -> {f(cur)}"
    if math.isnan(cur_n) or base_n == 0 or cur_n == 0:
        return f"{f(base)} -> {f(cur)}"
    ratio = base_n / cur_n if lower_is_better else cur_n / base_n
    return f"{f(base)} -> {f(cur)} (x{ratio:.2f})"


def base_cell(base: Results | None, key: str) -> dict | None:
    if base is None:
        return None
    c = base.cell_by_key.get(key)
    return c if c and not c["error"] and not c["skipped"] else None


def bval(bc: dict | None, field: str, has_base: bool):
    """Baseline value for ba(): None means 'no baseline at all'."""
    if not has_base:
        return None
    return bc.get(field) if bc else NAN


def combo_order(cells: list[dict]) -> list[tuple]:
    seen = []
    for c in cells:
        k = (c["upstream"], c["geometry"], c["blocks_s"])
        if k not in seen:
            seen.append(k)
    return seen


def throughput_section(res: Results, base: Results | None) -> str:
    ctx = res.tp_ctx
    cells = [c for c in res.cells if c["upstream"] != "floor"]
    floor = [c for c in res.cells if c["upstream"] == "floor"]
    if not cells:
        return "## 1. Throughput and latency\n\nNot run.\n"
    clock_floor = num(ctx.get("clock_overhead_slow_ns")) + num(
        ctx.get("clock_resolution_ns")
    )
    has_base = base is not None
    out = ["## 1. Throughput and latency\n"]
    out.append(
        "A **call** is one `allocate_multiple_blocks(n blocks)`, one return of an allocation "
        "(destroying the RAII `multiple_blocks_allocation`), one `return_blocks`, or one "
        "`reserve` / reservation release. **ns per call**: per repetition the true median over "
        "threads of each thread's own ns per call, then the median of "
        f"{ctx.get('reps')} repetitions of at least {fmt(ctx.get('window_ms'), 0)} ms and "
        f"{ctx.get('min_steps')} steps after a {fmt(ctx.get('warmup_ms'), 0)} ms warm-up; no "
        "call is timed in these windows. **Mops/s** is the sum over threads. **†**: the median "
        "thread ran on a slower core type. The resource is pre-sized (initial slabs) for each "
        "cell's worst-case live blocks, so no timed call grows it (self-check above); growth "
        "is measured in 1d. Cells whose worst-case live blocks do not fit the budget are "
        "marked `skip`. Threads are pinned fastest core first.\n\n"
        "Default matrix: every blocks-per-call value on the first upstream and geometry; 8 "
        "blocks per call on the other combinations (the upstream and the block size are not "
        "on the allocate/return path once the resource is pre-sized; those rows show whether "
        "that holds). **floor** rows are the harness itself (workload loop plus an "
        "out-of-line call that does nothing).\n\n"
        "Latency: separate windows time calls chosen by a per-thread random gap (mean 64 "
        "calls, down to every call once a call takes 1 us), until each kind has "
        f"{ctx.get('min_samples')} samples or {fmt(ctx.get('latency_cap_ms'), 0)} ms; samples "
        "of all threads are pooled. Each includes one clock read; values up to about "
        f"{fmt(clock_floor, 0)} ns are at the clock's floor. In `reserve_cycle` only the "
        "allocate and the return are sampled.\n"
        + (
            "\nBefore/after cells read `baseline -> now (x speed-up)`.\n"
            if has_base
            else ""
        )
    )
    errors = []
    for wl, title in WORKLOADS.items():
        wc = [c for c in cells if c["workload"] == wl]
        if not wc:
            continue
        out.append(f"### {title}\n")
        threads = sorted({c["threads_n"] for c in wc})
        for metric, label in (
            ("ns_per_op", "ns per call (median thread)"),
            (
                "Mops_total",
                "total Mops/s; in brackets the speed-up over the first thread count",
            ),
        ):
            rows = []
            for up, geom, blocks in combo_order(wc) + (
                [
                    ("floor", "none", b)
                    for b in sorted(
                        {c["blocks_s"] for c in floor if c["workload"] == wl}
                    )
                ]
                if metric == "ns_per_op"
                else []
            ):
                src = floor if up == "floor" else wc
                row = [up, geom, blocks]
                first = None
                for t in threads:
                    c = next(
                        (
                            c
                            for c in src
                            if c["workload"] == wl
                            and (c["upstream"], c["geometry"], c["blocks_s"])
                            == (up, geom, blocks)
                            and c["threads_n"] == t
                        ),
                        None,
                    )
                    if c is None:
                        row.append("")
                    elif c["skipped"]:
                        row.append("skip")
                    elif c["error"]:
                        row.append("error")
                        errors.append(f"`{c['key']}`: {c['error']}")
                    else:
                        bc = base_cell(base, c["key"])
                        if metric == "ns_per_op":
                            row.append(
                                ba(c.get(metric), bval(bc, metric, has_base))
                                + common.core_mark(c)
                            )
                        else:
                            v = num(c.get(metric))
                            if first is None:
                                first = v
                            cell = ba(
                                v,
                                bval(bc, metric, has_base),
                                lambda x: fmt(x, 2),
                                lower_is_better=False,
                            )
                            row.append(f"{cell} [{v / first:.2f}x]" if first else cell)
                rows.append(row)
            out.append(f"**{wl}: {label}**\n")
            out.append(
                table(
                    ["upstream", "geometry", "blocks/call"]
                    + [f"t={t}" for t in threads],
                    rows,
                )
            )
        # Latency details for the first combination at the lowest and highest thread count.
        first_combo = combo_order(wc)[0][:2]
        rows = []
        for c in sorted(
            (
                c
                for c in wc
                if (c["upstream"], c["geometry"]) == first_combo
                and c["threads_n"] in (threads[0], threads[-1])
                and not c["error"]
                and not c["skipped"]
            ),
            key=lambda c: (c["threads_n"], int(c["blocks_s"].split("-")[-1])),
        ):
            rows.append(
                [
                    c["blocks_s"],
                    str(c["threads_n"]),
                    f"{fmt_ns(c.get('ns_thread_min'))}-{fmt_ns(c.get('ns_thread_max'))}",
                    f"{fmt_ns(c.get('ns_rep_min'))}-{fmt_ns(c.get('ns_rep_max'))}",
                    common.spread_str(c) if res.nruns > 1 else "-",
                    fmt(c.get("busy_cpus"), 1),
                    common.pct_lat(c, "alloc"),
                    common.pct_lat(c, "free"),
                    f"{common.fmt_n(c.get('samples_alloc'))} / {common.fmt_n(c.get('samples_free'))}",
                ]
            )
        out.append(f"*{wl}, {first_combo[0]} {first_combo[1]}: spread and latency*\n")
        out.append(
            table(
                [
                    "blocks/call",
                    "threads",
                    "ns thread min-max",
                    "ns rep min-max",
                    "ns runs min / med / max",
                    "busy CPUs",
                    "allocate p50 / p99 / p99.9 / max ns",
                    "return p50 / p99 / p99.9 / max ns",
                    "n allocate / return",
                ],
                rows,
            )
        )
    if errors:
        out.append("**Errors**\n\n" + "\n".join(f"- {e}" for e in errors) + "\n")
    return "\n".join(out)


def contiguity_section(res: Results, base: Results | None) -> str:
    cells = [
        c
        for c in res.cells
        if not c["error"]
        and not c["skipped"]
        and not math.isnan(num(c.get("contig_n")))
    ]
    if not cells:
        return ""
    has_base = base is not None
    out = ["### 1f. Contiguity of multi-block allocations (throughput workloads)\n"]
    out.append(
        "After the timed windows each thread runs "
        f"{res.tp_ctx.get('contig_steps')} more steps of the same workload, untimed, and every "
        "allocation of 2 or more blocks is inspected: **contiguous** = its blocks, sorted by "
        "address, are adjacent (stride = block size), which is what Sirius's "
        "`preparation_ledger` requires; **one slab** = all its blocks lie in one upstream "
        "allocation (impossible when the allocation is larger than a slab: 64 blocks in the "
        "small geometry). Share of the inspected allocations; all threads run concurrently.\n"
    )
    for field, label in (
        ("contig_share", "contiguous"),
        ("single_slab_share", "one slab"),
    ):
        rows = []
        threads = sorted({c["threads_n"] for c in cells})
        seen = []
        for c in cells:
            k = (c["workload"], c["upstream"], c["geometry"], c["blocks_s"])
            if k not in seen:
                seen.append(k)
        for k in seen:
            row = list(k)
            for t in threads:
                c = next(
                    (
                        c
                        for c in cells
                        if (c["workload"], c["upstream"], c["geometry"], c["blocks_s"])
                        == k
                        and c["threads_n"] == t
                    ),
                    None,
                )
                if c is None:
                    row.append("")
                    continue
                bc = base_cell(base, c["key"])
                row.append(
                    ba(
                        c.get(field),
                        bval(bc, field, has_base),
                        fmt_pct,
                        lower_is_better=False,
                    )
                )
            rows.append(row)
        out.append(f"**{label}**\n")
        out.append(
            table(
                ["workload", "upstream", "geometry", "blocks/call"]
                + [f"t={t}" for t in threads],
                rows,
            )
        )
    return "\n".join(out)


def lat_cell(h: dict | None) -> str:
    if not h or not h.get("n"):
        return "-"
    n = num(h.get("n"))
    p99 = fmt_ns(h.get("p99")) if n >= 1000 else "n<1k"
    p999 = fmt_ns(h.get("p999")) if n >= 10000 else "n<10k"
    return f"{fmt_ns(h.get('p50'))} / {p99} / {p999} / {fmt_ns(h.get('max'))} (n={common.fmt_n(n)})"


def growth_section(res: Results, base: Results | None) -> str:
    recs = [r for r in res.records if r.get("family") == "growth"]
    if not recs:
        return "### 1d. Growth under load\n\nNot run.\n"
    ctx = res.ctx
    has_base = base is not None
    out = [
        "### 1d. Growth under load (expansion while other threads allocate and return)\n"
    ]
    out.append(
        f"The resource starts with one slab; {ctx.get('growth_ramps')} ramp(s) per cell, each "
        "on a fresh resource and upstream. **Rampers** (half the threads, at least one) grow "
        "a live set to their share of "
        f"{fmt(100 * num(ctx.get('fill_fraction')), 0)} % of the budget: per step two "
        "allocations of 8 blocks and one return of a random earlier allocation, so the "
        "resource must grow again and again. **Bystanders** (the other half) allocate and "
        "return 8 blocks in a loop, which never needs new memory; they start 20 ms before "
        "the rampers (10 ms with --quick) for a rate without growth. **Every call is timed**; "
        f"calls of at least {ctx.get('slow_call_us')} us are kept with start and end and "
        "matched against the upstream allocations recorded by the adaptor (start, end, "
        f"calling thread); upstream allocations of at least {ctx.get('long_event_us')} us "
        "count as growths.\n\n"
        "- **growth**: number and median duration of those upstream allocations, and the "
        "share of the ramp's wall time they cover.\n"
        "- **stall of a thread that is not growing**: a call that contains no upstream "
        "allocation of its own thread but overlaps one of another thread. Median / max "
        "duration, and how many growths one such call spanned (median / max).\n"
        "- **blocked**: of the time of each growth, the share the other running threads "
        "spent inside calls of at least "
        f"{ctx.get('slow_call_us')} us (1.0 = every other thread was stuck for the whole "
        "growth).\n"
        "- **bystander calls/s per thread**: before the rampers start; while an upstream "
        "allocation is in progress (calls that end during one, per second of such time); "
        "and during the ramp otherwise (`-` when less than 1 ms per thread remains).\n"
        "- **grower call**: calls that contain an upstream allocation of their own (median / "
        "max; they may also have waited for other growths first).\n"
        "\nWith one thread there is no other thread to stall. U2's CUDA pool pins in 32 MiB "
        "steps, so with 1 MiB slabs most of its slab allocations take microseconds and only "
        "the pool's own growth counts.\n"
    )
    rows = []
    for r in recs:
        if "error" in r:
            rows.append(
                [r["upstream"], r["geometry"], str(r["threads"]), r["error"][:60]]
                + [""] * 8
            )
            continue
        b = base.record_by_key.get(record_key(r)) if base else None
        if b is not None and "error" in b:
            b = None

        def bv(field):
            if not has_base:
                return None
            return b.get(field) if b else NAN

        f3 = lambda x: fmt_g(x)  # noqa: E731
        ramp_s = num(r.get("ramp_s"))
        rows.append(
            [
                r["upstream"],
                r["geometry"],
                str(r["threads"]),
                f"{int(num(r['rampers']))} / {int(num(r['bystanders']))}",
                f"{fmt(r.get('long_events'), 0)} x {fmt_g(r.get('long_event_ms_p50'))} ms "
                f"({fmt_pct(num(r.get('growth_s')) / ramp_s if ramp_s else NAN)})",
                f"{fmt(r.get('stalls'), 0)}",
                ba(r.get("stall_ms_p50"), bv("stall_ms_p50"), f3)
                + " / "
                + ba(r.get("stall_ms_max"), bv("stall_ms_max"), f3),
                f"{fmt(r.get('stall_events_p50'), 0)} / {fmt(r.get('stall_events_max'), 0)}",
                ba(
                    r.get("blocked_fraction"),
                    bv("blocked_fraction"),
                    lambda x: fmt(x, 3),
                ),
                f"{fmt_g(r.get('bystander_calls_per_s_before'))} / "
                + ba(
                    r.get("bystander_calls_per_s_growing"),
                    bv("bystander_calls_per_s_growing"),
                    f3,
                    lower_is_better=False,
                )
                + f" / {fmt_g(r.get('bystander_calls_per_s_otherwise'))}",
                f"{fmt_g(r.get('grower_call_ms_p50'))} / {fmt_g(r.get('grower_call_ms_max'))}",
                fmt(r.get("slabs_at_peak"), 0),
            ]
        )
    out.append(
        table(
            [
                "upstream",
                "geometry",
                "threads",
                "rampers / bystanders",
                "growths (share of ramp time)",
                "stalls",
                "stall ms median / max",
                "growths spanned median / max",
                "blocked",
                "bystander calls/s: before / growing / otherwise",
                "grower call ms median / max",
                "slabs at end",
            ],
            rows,
        )
    )
    out.append(
        "*Per-call latency in the ramp, ns: p50 / p99 / p99.9 / max (every call timed)*\n"
    )
    rows = []
    for r in recs:
        if "error" in r:
            continue
        rows.append(
            [
                r["upstream"],
                r["geometry"],
                str(r["threads"]),
                lat_cell(r.get("ramper_alloc")),
                lat_cell(r.get("ramper_return")),
                lat_cell(r.get("bystander_alloc")),
                lat_cell(r.get("bystander_return")),
            ]
        )
    out.append(
        table(
            [
                "upstream",
                "geometry",
                "threads",
                "ramper allocate",
                "ramper return",
                "bystander allocate",
                "bystander return",
            ],
            rows,
        )
    )
    return "\n".join(out)


def cp(r: dict, label: str) -> dict | None:
    return next((c for c in r.get("checkpoints", []) if c["label"] == label), None)


def share(a, b) -> float:
    a, b = num(a), num(b)
    return a / b if b else NAN


def sparsity_section(res: Results, base: Results | None) -> str:
    recs = [r for r in res.records if r.get("family") == "sparsity"]
    if not recs:
        return "## 2. Sparsity and releasability\n\nNot run.\n"
    ctx = res.ctx
    has_base = base is not None
    api_release = ctx.get("api_release_free_slabs") == "yes"
    out = ["## 2. Sparsity and releasability\n"]
    out.append(
        "Seeded traces (a function of seed, thread, thread count, geometry and free fraction; "
        "the same for every implementation), on a resource that starts with one slab: each "
        f"thread fills to its share of {fmt(100 * num(ctx.get('fill_fraction')), 0)} % of the "
        "budget with allocations of 1..64 blocks, returns a random 50 / 75 / 90 % of them, "
        "then churns at that level (above the level: return a random allocation; else "
        f"allocate 1..64 blocks) for {ctx.get('churn_factor')} x the number of filled "
        "allocations, and finally returns everything. Threads meet on a barrier at every "
        "checkpoint; one pattern word per block is written at allocation and checked at "
        "return. With 8 threads the interleaving, hence the placement, is not deterministic.\n\n"
        "At each checkpoint, from the recording upstream adaptor (slab ranges) and the "
        "harness's own list of live blocks:\n\n"
        "- **held**: slabs the resource holds from upstream; **releasable**: of those, slabs "
        "with no live block; **minimal**: `ceil(live blocks / blocks per slab)`, the fewest "
        "slabs that could hold the live blocks; **excess** = held - minimal.\n"
        "- **occupancy**: slabs by share of live blocks: `empty | (0-10 %] ... (90-100 %]`.\n"
        "- **returned upstream**: cumulative bytes the resource gave back to its upstream "
        "(any upstream deallocation the adaptor saw) without an explicit call, i.e. by an "
        "automatic policy; **explicit release**: bytes returned by "
        "`release_free_slabs(0)`, called after the churn and after everything was returned"
        + (".\n" if api_release else " (**n/a**: this build has no such call).\n")
        + "- **contiguous / one slab**: of the allocations of 2+ blocks made since the "
        "previous checkpoint, the share whose blocks are address-adjacent / lie in one slab.\n"
    )
    # Summary: after the churn.
    rows = []
    for r in recs:
        if "error" in r:
            rows.append(
                [
                    r["upstream"],
                    r["geometry"],
                    str(r["threads"]),
                    fmt_pct(r["free_fraction"]),
                ]
                + [r["error"][:50]]
                + [""] * 8
            )
            continue
        c = cp(r, "churn 100 %")
        f = cp(r, "freed")
        a = cp(r, "all freed")
        if not c or not f or not a:
            continue
        b = base.record_by_key.get(record_key(r)) if base else None
        bc = cp(b, "churn 100 %") if b and "error" not in b else None

        def bv(field, src=bc):
            if not has_base:
                return None
            return src.get(field) if src else NAN

        f0 = lambda x: fmt(x, 0)  # noqa: E731
        rel = cp(r, "churn 100 % + release")
        rel_all = cp(r, "all freed + release")
        last = rel_all or a
        rows.append(
            [
                r["upstream"],
                r["geometry"],
                str(r["threads"]),
                fmt_pct(r["free_fraction"]),
                fmt(c["live_blocks"], 0),
                ba(c["slabs_held"], bv("slabs_held"), f0),
                f"{fmt(f['releasable_slabs'], 0)} -> "
                + ba(
                    c["releasable_slabs"],
                    bv("releasable_slabs"),
                    f0,
                    lower_is_better=False,
                ),
                fmt(c["minimal_slabs"], 0),
                ba(
                    c["slabs_held"] - c["minimal_slabs"],
                    (
                        (bc["slabs_held"] - bc["minimal_slabs"])
                        if bc
                        else (NAN if has_base else None)
                    ),
                    f0,
                ),
                ba(
                    c["upstream_free_bytes"] / MIB,
                    (
                        (bc["upstream_free_bytes"] / MIB)
                        if bc
                        else (NAN if has_base else None)
                    ),
                    f0,
                    lower_is_better=False,
                ),
                (f"{fmt_mib(rel['explicit_release_bytes'])} MiB" if rel else "n/a"),
                f"{fmt(last['slabs_held'], 0)} ({fmt_mib(last['bytes_held'])} MiB)",
                fmt_mib(r.get("held_at_destruction_bytes")),
            ]
        )
    out.append(
        "**After the churn (checkpoint `churn 100 %`), and at the end**. `releasable` shows "
        "the value right after the frees -> after the churn.\n"
    )
    out.append(
        table(
            [
                "upstream",
                "geometry",
                "threads",
                "freed",
                "live blocks",
                "slabs held",
                "releasable (after frees -> after churn)",
                "minimal",
                "excess (held - minimal)",
                "returned upstream MiB (automatic)",
                "explicit release",
                "held after everything was returned",
                "MiB returned only at destruction",
            ],
            rows,
        )
    )
    # Contiguity over the trace.
    rows = []
    for r in recs:
        if "error" in r:
            continue
        b = base.record_by_key.get(record_key(r)) if base else None
        row = [
            r["upstream"],
            r["geometry"],
            str(r["threads"]),
            fmt_pct(r["free_fraction"]),
        ]
        for label in (
            "filled",
            "churn 25 %",
            "churn 50 %",
            "churn 75 %",
            "churn 100 %",
        ):
            c = cp(r, label)
            bc = cp(b, label) if b and "error" not in b else None
            if not c:
                row.append("")
                continue
            cur = share(c["contiguous_allocs"], c["multi_allocs"])
            one = share(c["single_slab_allocs"], c["multi_allocs"])
            bcur = (
                share(bc["contiguous_allocs"], bc["multi_allocs"])
                if bc
                else (NAN if has_base else None)
            )
            row.append(
                ba(cur, bcur, fmt_pct, lower_is_better=False)
                + f" / {fmt_pct(one)} (n={fmt(c['multi_allocs'], 0)})"
            )
        rows.append(row)
    out.append(
        "**Contiguity along the trace**: contiguous / one slab, of the allocations of 2+ "
        "blocks made up to the checkpoint since the previous one (`filled`: on fresh slabs).\n"
    )
    out.append(
        table(
            ["upstream", "geometry", "threads", "freed", "filled"]
            + [f"churn {q} %" for q in (25, 50, 75, 100)],
            rows,
        )
    )
    # Full checkpoint tables.
    out.append("### 2a. All checkpoints\n")
    for r in recs:
        if "error" in r:
            continue
        rows = []
        for c in r["checkpoints"]:
            rows.append(
                [
                    c["label"],
                    fmt(c["live_blocks"], 0),
                    fmt(c["live_allocations"], 0),
                    fmt(c["slabs_held"], 0),
                    fmt(c["releasable_slabs"], 0),
                    fmt(c["minimal_slabs"], 0),
                    " ".join(str(int(x)) for x in c["occupancy"][:1])
                    + " | "
                    + " ".join(str(int(x)) for x in c["occupancy"][1:]),
                    fmt_mib(c["bytes_held"]),
                    fmt_mib(c["upstream_free_bytes"]),
                    (
                        "n/a"
                        if not api_release
                        else (
                            fmt_mib(c["explicit_release_bytes"])
                            if c.get("explicit_release_bytes") is not None
                            else "-"
                        )
                    ),
                    f"{fmt(c['free_blocks'], 0)} / {fmt(c['total_blocks'], 0)}",
                    (
                        fmt_pct(share(c["contiguous_allocs"], c["multi_allocs"]))
                        if c["label"] not in ("freed", "all freed")
                        and "release" not in c["label"]
                        else "-"
                    ),
                    (
                        fmt_pct(share(c["single_slab_allocs"], c["multi_allocs"]))
                        if c["label"] not in ("freed", "all freed")
                        and "release" not in c["label"]
                        else "-"
                    ),
                ]
            )
        out.append(
            f"**{r['upstream']}, {r['geometry']} ({r['blocks_per_slab']} blocks per slab), "
            f"{r['threads']} thread(s), {fmt_pct(r['free_fraction'])} freed, "
            f"{r['churn_ops']} churn operations**\n"
        )
        out.append(
            table(
                [
                    "checkpoint",
                    "live blocks",
                    "live allocations",
                    "slabs held",
                    "releasable",
                    "minimal",
                    "occupancy: empty | deciles",
                    "held MiB",
                    "returned upstream MiB",
                    "explicit release MiB",
                    "get_free_blocks / get_total_blocks",
                    "contiguous",
                    "one slab",
                ],
                rows,
            )
        )
    return "\n".join(out)


def captest_section(res: Results) -> str:
    recs = [r for r in res.records if r.get("family") == "captest"]
    if not recs:
        return ""
    out = ["## 3. Which exception surfaces when a limit binds\n"]
    out.append(
        "On the small geometry the test allocates through the resource until a deliberately "
        "low limit binds (16 MiB adaptor cap; 64 MiB `max_pool_size` on U2's CUDA pool) and "
        "records the dynamic type of the exception that reaches the caller of "
        "`allocate_multiple_blocks`. The adaptor's own cap throws its own type and passes the "
        "upstream's exceptions through unchanged. `usable afterwards`: after returning "
        "everything, an allocation succeeds again.\n"
    )
    rows = []
    for r in recs:
        if "error" in r:
            rows.append([r["upstream"], r.get("limit", ""), r["error"], "", "", ""])
            continue
        rows.append(
            [
                r["upstream"],
                r["limit"],
                f"`{r['exception_type']}`",
                r["what"],
                fmt_mib(r["upstream_bytes_held_at_failure"]),
                r["resource_usable_afterwards"],
            ]
        )
    out.append(
        table(
            [
                "upstream",
                "limit that binds",
                "exception type at the caller",
                "what()",
                "upstream MiB held at failure",
                "usable afterwards",
            ],
            rows,
        )
    )
    return "\n".join(out)


def checks_section(res: Results) -> str:
    ctx = res.tp_ctx
    floor = num(ctx.get("clock_overhead_slow_ns")) + num(ctx.get("clock_resolution_ns"))
    out = ["## Self-checks\n"]
    cells = [c for c in res.cells if not c["error"] and not c["skipped"]]
    flagged = []
    for c in cells:
        ns = num(c.get("ns_per_op"))
        for kind in ("alloc", "free"):
            p50 = num(c.get(f"{kind}_p50"))
            if not math.isnan(p50) and p50 > 4 * ns + floor:
                flagged.append(
                    f"`{c['key']}` {kind} p50 {fmt_ns(p50)} > 4 x {fmt_ns(ns)} + floor"
                )
    out.append(
        "- **Sampling** (sampled p50 above 4 x ns per call + clock floor "
        f"({fmt(floor, 0)} ns)): "
        + ("no cell flagged." if not flagged else "; ".join(flagged[:20]))
    )
    busy = [
        f"`{c['key']}` ({num(c.get('busy_cpus')):.1f} busy CPUs)"
        for c in cells
        if num(c.get("busy_cpus")) > c["threads_n"] + 1.0
    ]
    out.append(
        "- **Machine load** (busy CPUs above the cell's threads + 1): "
        + ("no cell flagged." if not busy else "; ".join(busy[:20]))
    )
    grew = [
        f"`{c['key']}` ({num(c.get('upstream_growths')):.0f})"
        for c in cells
        if num(c.get("upstream_growths")) > 0
    ]
    out.append(
        "- **No growth inside timed windows** (upstream allocations between the first "
        "repetition and the end of the latency windows): "
        + ("none in any cell." if not grew else "; ".join(grew[:20]))
    )
    leaked = [f"`{c['key']}`" for c in cells if num(c.get("leaked_bytes")) > 0]
    leaked += [
        f"{r['family']} {r['upstream']} {r.get('geometry', '')} t{r.get('threads', '')}"
        for r in res.records
        if num(r.get("leaked_bytes")) > 0
    ]
    out.append(
        "- **Everything returned upstream at destruction** (bytes still held by the adaptor "
        "after the resource was destroyed): "
        + ("0 in every cell." if not leaked else "; ".join(leaked[:20]))
    )
    errors = [f"`{c['key']}`: {c['error']}" for c in res.cells if c["error"]]
    errors += [
        f"{r['family']} {r['upstream']} {r.get('geometry', '')} t{r.get('threads', '')}: {r['error']}"
        for r in res.records
        if "error" in r and "skipped (budget)" not in r["error"]
    ]
    out.append(
        "- **Errors** (the dynamic exception type is shown): "
        + ("none." if not errors else "\n  - " + "\n  - ".join(errors))
    )
    skipped = sorted({c["key"] for c in res.cells if c["skipped"]})
    skipped += [
        f"{r['family']} {r['upstream']} {r.get('geometry', '')} t{r.get('threads', '')}"
        for r in res.records
        if "error" in r and "skipped (budget)" in r["error"]
    ]
    out.append(
        f"- **Skipped for the budget**: {len(skipped)} cell(s)"
        + (": " + ", ".join(f"`{s}`" for s in skipped[:40]) if skipped else ".")
    )
    return "\n".join(out) + "\n"


def write_csv(res: Results) -> None:
    if res.cells:
        keys = [
            "workload",
            "upstream",
            "geometry",
            "blocks_s",
            "threads_n",
            "runs_ok",
            "ns_per_op",
            "ns_per_op_runs",
            "ns_fast_median",
            "median_on_fast",
            "ns_thread_min",
            "ns_thread_max",
            "ns_rep_min",
            "ns_rep_max",
            "Mops_total",
            "steps_per_rep",
            "sample_mean_gap",
            "samples_alloc",
            "samples_free",
            "alloc_p50",
            "alloc_p99",
            "alloc_p999",
            "alloc_max",
            "free_p50",
            "free_p99",
            "free_p999",
            "free_max",
            "busy_cpus",
            "steal_pct",
            "upstream_growths",
            "initial_slabs",
            "planned_blocks",
            "pinned_peak_MiB",
            "leaked_bytes",
            "contig_n",
            "contig_share",
            "single_slab_share",
            "slots",
            "ring_blocks",
            "skipped",
            "error",
        ]
        with (res.dir / "throughput.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(keys)
            for c in res.cells:
                w.writerow([c.get(k, "") for k in keys])
    rows = []
    for r in res.records:
        if r.get("family") != "sparsity":
            continue
        for c in r.get("checkpoints", []):
            row = {
                k: r.get(k)
                for k in ("upstream", "geometry", "threads", "free_fraction")
            }
            row.update(c)
            row["occupancy"] = " ".join(str(int(x)) for x in c["occupancy"])
            rows.append(row)
    if rows:
        with (res.dir / "sparsity_checkpoints.csv").open("w", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=list(rows[0].keys()), extrasaction="ignore"
            )
            w.writeheader()
            w.writerows(rows)


def peak_pinned(res: Results) -> tuple[float, float]:
    held, pool = 0.0, 0.0
    for m in res.machines:
        for s in m.get("summaries", {}).values():
            held = max(held, num(s.get("peak_held_bytes")))
            pool = max(pool, num(s.get("peak_pool_reserved_bytes")))
    return held, pool


def apps_str(apps) -> str:
    if apps is None:
        return "?"
    if not apps:
        return "none"
    return "; ".join(
        f"{a['name']} (pid {a['pid']}, {a['gpu_memory']}, {a['cpu_pct'] or '?'} % CPU)"
        for a in apps
    )


def write_report(out_dir: Path, baseline: Path | None) -> Path:
    res = Results(out_dir)
    base = Results(baseline) if baseline else None
    machine = res.machine()
    ctx = res.ctx or res.tp_ctx
    write_csv(res)
    held, pool = peak_pinned(res)
    lines = ["# fixed_size_host_memory_resource benchmarks\n"]
    mode = "quick" if ctx.get("quick") == "yes" else "full"
    lines.append(
        f"Run {machine.get('date', '?')} ({mode} mode, {res.nruns} run(s)), `git describe`: "
        f"`{machine.get('git_describe', '?')}`. Raw data: `run<i>/throughput.json` (Google "
        "Benchmark), `run<i>/memory.json` (growth and sparsity records), logs, CSV extracts."
        + (
            f" **Before/after** against `{baseline}` "
            f"(`{base.machine().get('git_describe', '?')}`, source tree "
            f"{base.machine().get('src_include_tree_sha', '?')})."
            if base
            else ""
        )
        + "\n"
    )
    warnings = []
    if any(m.get("busy_start") for m in res.machines):
        warnings.append(
            "**The machine was busy when a run started** (--allow-busy): treat the numbers with care."
        )
    if any(m.get("sources_newer_than_binary") for m in res.machines):
        warnings.append("**A library source file is newer than the benchmark binary.**")
    expected_hits = sum(
        1
        for r in res.records
        if r.get("family") == "captest" and "adaptor" in str(r.get("limit"))
    )
    if any(
        num(s.get("cap_hits")) > (expected_hits if name == "memory" else 0)
        for m in res.machines
        for name, s in m.get("summaries", {}).items()
    ):
        warnings.append(
            "**An upstream byte cap was hit outside the cap test** (see Errors under Self-checks)."
        )
    if held > num(ctx.get("budget_bytes")) + 128 * MIB:
        warnings.append(
            "**More pinned bytes were held than the budget plus one slab.**"
        )
    if warnings:
        lines.append("\n".join(f"> {w}" for w in warnings) + "\n")
    geoms = ctx.get("geometries") or []
    lines.append("## Machine, build and memory safety\n")
    lines.append(
        table(
            ["item", "value"],
            [
                ["CPU", ", ".join(machine.get("cpu_models", [])) or "?"],
                [
                    "CPUs (fastest first; threads pinned in this order)",
                    ctx.get("cpu_map", "?"),
                ],
                ["GPU (nvidia-smi)", machine.get("nvidia_smi", "?")],
                [
                    "GPU compute processes before / after (per run)",
                    "; ".join(
                        f"before: {apps_str(m.get('gpu_apps_before'))}, after: "
                        f"{apps_str(m.get('gpu_apps_after'))}"
                        for m in res.machines
                    ),
                ],
                [
                    "CUDA runtime / driver",
                    f"{ctx.get('cuda_runtime', '?')} / {ctx.get('cuda_driver', '?')}",
                ],
                ["kernel", machine.get("uname", "?")],
                [
                    "memory at start (per run)",
                    "; ".join(
                        f"MemAvailable {num(m.get('meminfo_before', {}).get('MemAvailable')) / GIB:.1f}"
                        f" GiB of {num(m.get('meminfo_before', {}).get('MemTotal')) / GIB:.1f} GiB"
                        for m in res.machines
                    ),
                ],
                [
                    "budget (live + reserved pinned bytes)",
                    f"{fmt(ctx.get('budget_gib'), 2)} GiB (refused above "
                    f"{fmt(ctx.get('hard_max_budget_gib'), 0)} GiB or above a quarter of "
                    "MemAvailable); every upstream capped at budget + one slab",
                ],
                [
                    "peak pinned bytes actually held",
                    f"{held / MIB:.0f} MiB held from upstreams at once (max over all cells and "
                    f"runs); a CUDA pool upstream reserved at most {pool / MIB:.0f} MiB",
                ],
                [
                    "geometries",
                    "; ".join(
                        f"{g['name']}: {g['block_bytes'] // 1024} KiB x {g['blocks_per_slab']} "
                        f"per slab = {g['slab_bytes'] // (1 << 20)} MiB slabs, budget "
                        f"{g['budget_slabs']} slabs = {g['budget_blocks']} blocks"
                        for g in geoms
                    ),
                ],
                [
                    "upstreams",
                    f"U1 = {ctx.get('u1', '?')} on NUMA node {ctx.get('numa_node', '?')} (what "
                    "`memory_space` builds per HOST space); U2 = "
                    f"{ctx.get('u2', '?')}. Both behind the byte-capped recording adaptor; the "
                    "resource is constructed by `memory_space(host_memory_space_config)` with "
                    "the adaptor as `mr_factory_fn`.",
                ],
                [
                    "production defaults (for reference)",
                    f"block {ctx.get('default_block_size')} B x {ctx.get('default_pool_size')} "
                    f"per pool, {ctx.get('default_initial_number_pools')} initial pools",
                ],
                [
                    "additive API in this build",
                    f"release_free_slabs: {'yes' if ctx.get('api_release_free_slabs') == 'yes' else 'n/a'}; "
                    f"stats struct: {'yes' if ctx.get('api_stats') == 'yes' else 'n/a'}",
                ],
                [
                    "clock",
                    f"{ctx.get('clock', '?')}: read cost {fmt(ctx.get('clock_overhead_ns'), 0)} ns "
                    f"fastest / {fmt(ctx.get('clock_overhead_slow_ns'), 0)} ns slowest core, "
                    f"resolution {fmt(ctx.get('clock_resolution_ns'), 0)} ns",
                ],
                [
                    "load average before / after (per run)",
                    "; ".join(
                        f"{m.get('loadavg_before', '?')} / {m.get('loadavg_after', '?')}"
                        for m in res.machines
                    ),
                ],
                [
                    "source tree",
                    f"src+include sha {machine.get('src_include_tree_sha', '?')}, "
                    f"`git status --porcelain` sha {machine.get('git_status_porcelain_sha', '?')} "
                    f"({machine.get('git_status_lines', '?')} lines), HEAD "
                    f"`{str(machine.get('git_head', '?'))[:12]}`; libcucascade.so "
                    f"{machine.get('libcucascade_mtime', '?')}, executable "
                    f"{machine.get('exe_mtime', '?')}",
                ],
                ["seed", f"{ctx.get('seed', '?')}"],
                [
                    "durations (per run)",
                    "; ".join(
                        ", ".join(
                            f"{k} {v:.0f} s"
                            for k, v in m.get("durations_s", {}).items()
                        )
                        or "?"
                        for m in res.machines
                    ),
                ],
            ],
        )
    )
    lines.append(checks_section(res))
    lines.append(throughput_section(res, base))
    lines.append(growth_section(res, base))
    lines.append(contiguity_section(res, base))
    lines.append(sparsity_section(res, base))
    lines.append(captest_section(res))
    path = out_dir / "report.md"
    path.write_text("\n".join(lines))
    return path


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--exe", type=Path, help="benchmark executable")
    parser.add_argument(
        "--build-dir", type=Path, help="build directory containing benchmark/"
    )
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument(
        "--label", default="", help="suffix of the default output directory"
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--budget-gib", type=float, default=2.0)
    parser.add_argument("--max-load", type=float, default=1.0)
    parser.add_argument("--allow-busy", action="store_true")
    parser.add_argument(
        "--wait-idle",
        type=float,
        default=900.0,
        help="seconds to wait for the load average to drop before each run",
    )
    parser.add_argument("--baseline", type=Path, help="results dir to compare against")
    parser.add_argument("--sections", default="throughput,growth,sparsity,captest")
    parser.add_argument("--report-only", type=Path, metavar="DIR")
    parser.add_argument("extra", nargs="*", help="after --: passed to the executable")
    args = parser.parse_args()

    if args.report_only:
        print(write_report(args.report_only, args.baseline))
        return 0
    exe = find_exe(args)
    if not exe.exists():
        raise SystemExit(f"{exe} not found; build target {EXE_NAME} first")
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = stamp + (f"-{args.label}" if args.label else "")
    out_dir = args.out_dir or REPO / "results" / "fixed_size" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    quick = ["--quick"] if args.quick else []
    budget = [f"--budget-gib={args.budget_gib}"]
    sections = [s.strip() for s in args.sections.split(",") if s.strip()]
    memory_sections = [s for s in sections if s in ("growth", "sparsity", "captest")]

    for i in range(1, max(args.repeat, 1) + 1):
        run_dir = out_dir / f"run{i}"
        run_dir.mkdir(exist_ok=True)
        # Wait for an idle machine (the previous run's own load decays in a few minutes).
        deadline = time.monotonic() + args.wait_idle
        while (
            not args.allow_busy
            and common.load1() > args.max_load
            and time.monotonic() < deadline
        ):
            print(
                f"run {i}: 1-minute load average {common.load1():.2f} > {args.max_load}, waiting",
                flush=True,
            )
            time.sleep(15)
        busy = common.load1() > args.max_load
        if busy and not args.allow_busy:
            raise SystemExit(
                f"1-minute load average {common.load1():.2f} > {args.max_load} after waiting "
                f"{args.wait_idle:.0f} s: refusing to measure (pass --allow-busy to run anyway)"
            )
        machine = common.machine_info(exe)
        machine["busy_start"] = busy
        machine["durations_s"] = {}
        machine["summaries"] = {}
        machine["meminfo_before"] = meminfo()
        machine["gpu_apps_before"] = gpu_apps()
        if machine.get("sources_newer_than_binary"):
            print(
                "WARNING: a library source is newer than the benchmark binary "
                f"({machine['newest_source']}); rebuild before taking final numbers",
                file=sys.stderr,
            )
        (run_dir / "machine.json").write_text(json.dumps(machine, indent=2) + "\n")
        if "throughput" in sections:
            log = run_dir / "throughput.log"
            machine["durations_s"]["throughput"] = run_logged(
                [
                    str(exe),
                    "--section=throughput",
                    *quick,
                    *budget,
                    f"--benchmark_out={run_dir / 'throughput.json'}",
                    "--benchmark_out_format=json",
                    *args.extra,
                ],
                log,
            )
            machine["summaries"]["throughput"] = summary_of(log)
        if memory_sections:
            log = run_dir / "memory.log"
            machine["durations_s"]["growth+sparsity"] = run_logged(
                [
                    str(exe),
                    "--section=" + ",".join(memory_sections),
                    *quick,
                    *budget,
                    f"--json-out={run_dir / 'memory.json'}",
                    *[a for a in args.extra if not a.startswith("--benchmark")],
                ],
                log,
            )
            machine["summaries"]["memory"] = summary_of(log)
        machine["loadavg_after"] = common.loadavg()
        machine["meminfo_after"] = meminfo()
        machine["gpu_apps_after"] = gpu_apps()
        (run_dir / "machine.json").write_text(json.dumps(machine, indent=2) + "\n")
    report = write_report(out_dir, args.baseline)
    print(f"\nreport: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
