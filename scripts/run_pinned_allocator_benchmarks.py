#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the pinned host allocator benchmarks and write a markdown report.

Runs ``cucascade_pinned_allocator_benchmarks`` (throughput/latency through
Google Benchmark, then the peak-memory and fragmentation traces), stores the
raw output under an output directory and generates ``report.md`` plus CSV
files from it.

    pixi run cmake --preset release -B build/bench
    pixi run cmake --build build/bench --target cucascade_pinned_allocator_benchmarks
    python scripts/run_pinned_allocator_benchmarks.py --repeat 3   # final numbers
    python scripts/run_pinned_allocator_benchmarks.py --quick      # smoke run, ~2 min
    python scripts/run_pinned_allocator_benchmarks.py --report-only results/pinned_allocator/<dir>

The run refuses to start when the 1-minute load average is above --max-load
(default 1.0) unless --allow-busy is given (the report then says so). With
--repeat N every run goes to its own run<i>/ directory and the report shows the
median across runs plus a run-to-run spread. Arguments after ``--`` go to the
benchmark executable (e.g. ``-- --threads=1,8 --benchmark_filter=tp/pair``).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXE_NAME = "cucascade_pinned_allocator_benchmarks"

ALLOCATORS = {
    "A": "pinned_host_tcache_resource, stream policy same_stream_reuse",
    "A2": "pinned_host_tcache_resource, stream policy event_per_free",
    "B": "numa_pinned_host_tcache_resource, pinned_threads",
    "B2": "numa_pinned_host_tcache_resource, migrating_threads",
    "C": "small_pinned_host_memory_resource over fixed_size_host_memory_resource (1 MiB blocks)",
    "D": "pinned_host_mempool_resource (cudaMemPool)",
    "E": "malloc/free (glibc; NOT pinned)",
    "N": "harness floor: one out-of-line call returning a fixed per-thread buffer, no allocator",
}
TP_VARIANTS = [
    "A-sync",
    "A-stream",
    "A2-stream",
    "B-sync",
    "B-stream",
    "B2-sync",
    "B2-stream",
    "C-sync",
    "C-stream",
    "D-sync",
    "D-stream",
    "E",
    "N",
]
MEM_VARIANTS = [
    "A-sync",
    "A-stream",
    "A2-stream",
    "B-sync",
    "B2-sync",
    "C-stream",
    "D-stream",
    "E",
]
MIB = float(1 << 20)
NAN = math.nan


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


def run_logged(cmd: list[str], log: Path) -> float:
    """Runs cmd, echoing and logging its output; returns the wall time."""
    start = time.monotonic()
    with log.open("w") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            f.write(line)
        rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"{cmd[0]} exited with {rc}; see {log}")
    return time.monotonic() - start


def capture(cmd: list[str]) -> str:
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, check=False, cwd=REPO
        ).stdout.strip()
    except OSError:
        return ""


def loadavg() -> str:
    try:
        return Path("/proc/loadavg").read_text().strip()
    except OSError:
        return ""


def load1() -> float:
    try:
        return float(loadavg().split()[0])
    except (IndexError, ValueError):
        return NAN


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def provenance(exe: Path) -> dict:
    """What was built: tree hashes, and whether any library source is newer than the binaries."""
    porcelain = capture(["git", "status", "--porcelain"])
    diff = capture(["git", "diff", "HEAD", "--", "src", "include"])
    untracked = capture(
        ["git", "ls-files", "--others", "--exclude-standard", "src", "include"]
    ).splitlines()
    h = hashlib.sha256(diff.encode())
    for f in sorted(untracked):
        p = REPO / f
        if p.is_file():
            h.update(f.encode())
            h.update(p.read_bytes())
    lib = exe.parent.parent / "libcucascade.so"
    newest_src, newest_path = 0.0, ""
    for root in ("src", "include"):
        for p in (REPO / root).rglob("*"):
            if p.is_file() and p.suffix in (".cpp", ".hpp", ".cu", ".cuh", ".h"):
                m = p.stat().st_mtime
                if m > newest_src:
                    newest_src, newest_path = m, str(p.relative_to(REPO))
    lib_m = lib.stat().st_mtime if lib.exists() else NAN
    exe_m = exe.stat().st_mtime
    stale = newest_src > min(exe_m, lib_m if not math.isnan(lib_m) else exe_m)

    def iso(t: float) -> str:
        if math.isnan(t):
            return "?"
        return datetime.datetime.fromtimestamp(t).isoformat(timespec="seconds")

    return {
        "git_status_porcelain_sha": sha256(porcelain.encode()),
        "git_status_lines": len(porcelain.splitlines()),
        "src_include_tree_sha": h.hexdigest()[:16],
        "untracked_src_include_files": len(untracked),
        "libcucascade_mtime": iso(lib_m),
        "exe_mtime": iso(exe_m),
        "newest_source": f"{newest_path} {iso(newest_src)}",
        "sources_newer_than_binary": stale,
    }


def machine_info(exe: Path) -> dict:
    ctx = json.loads(capture([str(exe), "--section=context"]) or "{}")
    lscpu = capture(["lscpu"])
    model = sorted(
        {
            line.split(":", 1)[1].strip()
            for line in lscpu.splitlines()
            if line.startswith("Model name")
        }
    )
    try:
        nodes = Path("/sys/devices/system/node/online").read_text().strip()
    except OSError:
        nodes = "?"
    info = {
        "context": ctx,
        "git_describe": capture(["git", "describe", "--always", "--dirty", "--tags"]),
        "git_head": capture(["git", "rev-parse", "HEAD"]),
        "uname": capture(["uname", "-a"]),
        "cpu_models": model,
        "numa_nodes_online": nodes,
        "nvidia_smi": capture(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ]
        ),
        "loadavg_before": loadavg(),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    info.update(provenance(exe))
    return info


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def num(v) -> float:
    if v is None:
        return NAN
    try:
        return float(v)
    except (TypeError, ValueError):
        return NAN


def fmt_ns(v) -> str:
    v = num(v)
    if math.isnan(v):
        return "-"
    if v >= 100000:
        return f"{v / 1000:.0f}k"
    if v >= 1000:
        return f"{v / 1000:.1f}k"
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def fmt(v, digits: int = 2) -> str:
    v = num(v)
    return "-" if math.isnan(v) else f"{v:.{digits}f}"


def fmt_g(v) -> str:
    v = num(v)
    return "-" if math.isnan(v) else f"{v:.3g}"


def fmt_mib(v) -> str:
    v = num(v)
    return "-" if math.isnan(v) else f"{v / MIB:.1f}"


def fmt_pct(v) -> str:
    v = num(v)
    return "-" if math.isnan(v) else f"{100 * v:.1f} %"


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |"]
    out.append("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out) + "\n"


def median(values: list[float]) -> float:
    vals = [v for v in values if not math.isnan(v)]
    return statistics.median(vals) if vals else NAN


# ---------------------------------------------------------------------------
# Loading runs
# ---------------------------------------------------------------------------


def run_dirs(out_dir: Path) -> list[Path]:
    runs = sorted(
        (p for p in out_dir.glob("run*") if p.is_dir()),
        key=lambda p: int(p.name[3:]) if p.name[3:].isdigit() else 0,
    )
    return runs or [out_dir]


def parse_throughput(path: Path) -> list[dict]:
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    cells = []
    for b in data.get("benchmarks", []):
        if "aggregate_name" in b:
            continue
        name = b.get("run_name") or b["name"]
        parts = name.split("/")
        cell = dict(b)
        cell["key"] = name
        cell["kind"] = parts[0]
        cell["workload"] = parts[1]
        cell["variant"] = parts[2]
        cell["size"] = parts[3]
        cell["span_cache_n"] = None
        for p in parts[4:]:
            if p.startswith("t:"):
                cell["threads_n"] = int(p[2:])
            if p.startswith("span_cache:"):
                cell["span_cache_n"] = int(p[11:])
        cell["error"] = b.get("error_message") if b.get("error_occurred") else None
        cells.append(cell)
    return cells


SPREAD_KEYS = ["ns_per_op", "ns_fast_median", "Mops_total"]


def combine_runs(runs: list[list[dict]]) -> list[dict]:
    """Cells of the first run with every numeric field replaced by the median over
    the runs; *_runs lists keep the per-run values of SPREAD_KEYS."""
    by_key: dict[str, list[dict]] = {}
    for cells in runs:
        for c in cells:
            by_key.setdefault(c["key"], []).append(c)
    out = []
    for key, cs in by_key.items():
        base = dict(cs[0])
        ok = [c for c in cs if not c["error"]]
        if ok:
            base["error"] = None
            for k, v in ok[0].items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    base[k] = median([num(c.get(k)) for c in ok])
            base["threads_n"] = ok[0]["threads_n"]
            base["span_cache_n"] = ok[0]["span_cache_n"]
        for k in SPREAD_KEYS:
            base[k + "_runs"] = [num(c.get(k)) for c in ok]
        base["runs_ok"] = len(ok)
        base["runs_total"] = len(cs)
        out.append(base)
    return out


# ---------------------------------------------------------------------------
# Throughput
# ---------------------------------------------------------------------------

CSV_KEYS = [
    "kind",
    "workload",
    "variant",
    "size",
    "threads_n",
    "span_cache_n",
    "runs_ok",
    "ns_per_op",
    "ns_per_op_runs",
    "ns_fast_median",
    "fast_threads",
    "median_on_fast",
    "ns_thread_min",
    "ns_thread_max",
    "ns_rep_min",
    "ns_rep_max",
    "ns_per_op_sampled",
    "Mops_total",
    "steps_per_rep",
    "dc_per_op",
    "remote_frees_pc",
    "direct_remote_frees_pc",
    "flushes_pc",
    "refills_pc",
    "seals_pc",
    "slow_allocs_pc",
    "rebinds_pc",
    "routing_slow_pc",
    "sample_mean_gap",
    "latency_ms_run",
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
    "idle_reserved_MiB",
    "idle_heap_cached_MiB",
    "idle_inst_cached_MiB",
    "idle_bins_MiB",
    "error",
]


def throughput_csv(cells: list[dict], path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_KEYS)
        for c in cells:
            w.writerow([c.get(k, "") for k in CSV_KEYS])


TITLES = {
    "pair": "1a. allocate + free pair, fixed size",
    "mix": "1b. random mix with a per-thread live set (rpmalloc-benchmark style)",
    "cross": "1c. cross-thread frees: n/2 producers only allocate, n/2 consumers only free",
    "handoff": "1d. balanced handoff ring: every thread allocates into a ring and frees what the previous thread handed over",
    "burst": "1e. burst: 256 allocations, then 256 frees",
    "cycle": "1f. stream cycling: 16 streams per thread, 32 pairs per stream visit",
}


def pct_lat(c: dict, kind: str) -> str:
    """p50 / p99 / p99.9 / max with the sample-count rules: p99 needs n >= 1000,
    p99.9 needs n >= 10 000."""
    n = num(c.get(f"samples_{kind}"))
    p50 = fmt_ns(c.get(f"{kind}_p50"))
    p99 = fmt_ns(c.get(f"{kind}_p99")) if n >= 1000 else "n<1k"
    p999 = fmt_ns(c.get(f"{kind}_p999")) if n >= 10000 else "n<10k"
    return f"{p50} / {p99} / {p999} / {fmt_ns(c.get(f'{kind}_max'))}"


def fmt_n(v) -> str:
    v = num(v)
    if math.isnan(v):
        return "-"
    return f"{v / 1000:.0f}k" if v >= 10000 else f"{v:.0f}"


def core_mark(c: dict) -> str:
    """† when the median thread(s) did not all run on the fastest CPUs."""
    m = num(c.get("median_on_fast"))
    return "" if math.isnan(m) or m >= 1.0 else "†"


def spread_str(c: dict, key: str = "ns_per_op") -> str:
    vals = [v for v in c.get(key + "_runs", []) if not math.isnan(v)]
    if len(vals) < 2:
        return "-"
    return (
        f"{fmt_ns(min(vals))} / {fmt_ns(statistics.median(vals))} / {fmt_ns(max(vals))}"
    )


def throughput_section(cells: list[dict], ctx: dict, nruns: int) -> str:
    tp = [c for c in cells if c["kind"] == "tp"]
    if not tp:
        return "## 1. Throughput and latency\n\nNot run.\n"
    floor = num(ctx.get("clock_overhead_slow_ns")) + num(ctx.get("clock_resolution_ns"))
    out = ["## 1. Throughput and latency\n"]
    out.append(
        "ns per call = one `allocate` or one `deallocate` (a pair is 2 calls). Per repetition "
        "the **true median over threads** (mean of the two middle threads for an even count) of "
        "each thread's own ns per call, then the median of "
        f"{ctx.get('reps', '?')} repetitions of at least {fmt(ctx.get('window_ms'), 0)} ms and "
        f"{ctx.get('min_steps', '?')} steps, after a {fmt(ctx.get('warmup_ms'), 0)} ms warm-up; "
        "no call is timed in these windows (each thread reads the clock about every 10 us for "
        "its own deadline). "
        + (
            f"With {nruns} runs, every number is the median across runs. "
            if nruns > 1
            else ""
        )
        + "**†**: the median thread(s) ran on a slower core type (see the CPU map); the "
        "`t=N fast` columns give the median over the threads on the fastest cores only.\n\n"
        "Latency: a separate window (repeated until each kind has "
        f"{ctx.get('min_samples', '?')} samples or {fmt(ctx.get('latency_cap_ms'), 0)} ms) times "
        "calls chosen by a per-thread random gap (uniform, mean 64 calls for fast allocators, "
        "down to every call when a call takes >= 1 us), independent of any workload period. "
        "Samples of all threads are pooled, so threads that made more calls weigh more. Each "
        f"sample includes one clock read ({fmt(ctx.get('clock_overhead_ns'), 0)} ns on the "
        f"fastest, {fmt(ctx.get('clock_overhead_slow_ns'), 0)} ns on the slowest core, in steps "
        f"of {fmt(ctx.get('clock_resolution_ns'), 0)} ns): values up to about "
        f"{fmt(floor, 0)} ns are at the clock's floor. p99 is shown only with >= 1000 samples, "
        "p99.9 only with >= 10 000. dc = allocator driver calls per call (tcache: "
        "`stats().driver_calls` delta; D: by construction, marked *; C: not exposed; E, N: 0). "
        "**N** is the harness floor (workload loop plus an out-of-line call); the other rows "
        "include it.\n"
    )
    errors = []
    for wl in ["pair", "mix", "cross", "handoff", "burst", "cycle"]:
        wc = [c for c in tp if c["workload"] == wl]
        if not wc:
            continue
        out.append(f"### {TITLES[wl]}\n")
        if wl == "cross":
            out.append(
                "Thread i < n/2 allocates and hands each block to thread n/2 + i through a "
                f"bounded ring ({ctx.get('ring_capacity')} slots, batches of "
                f"{ctx.get('cross_batch')}); the producer waits while the ring is full. ns per "
                "call: each thread's own calls (producers: allocations, consumers: frees). The "
                "tcache counters below show which path ran.\n"
            )
        if wl == "handoff":
            out.append(
                "Every thread allocates and frees at the same rate. For the tcache the blocks "
                "circulate through the threads' own bins (no bin overflow, so almost no remote "
                "free: see the counters below); glibc frees most of them into another thread's "
                "arena. It is therefore not a like-for-like remote-free comparison; see 1c.\n"
            )
        sizes = []
        for c in wc:
            if c["size"] not in sizes:
                sizes.append(c["size"])
        for size in sizes:
            sc = [c for c in wc if c["size"] == size]
            threads = sorted({c["threads_n"] for c in sc})
            fast_cols = [
                t
                for t in threads
                if any(
                    c["threads_n"] == t
                    and not c["error"]
                    and num(c.get("fast_threads")) < t
                    for c in sc
                )
            ]
            label = f"sizes log-uniform {size} B" if wl == "mix" else f"{size} B"
            out.append(f"**{wl}, {label}: ns per call (median thread)**\n")
            rows = []
            for v in TP_VARIANTS:
                vc = {c["threads_n"]: c for c in sc if c["variant"] == v}
                if not vc:
                    continue
                row = [v]
                for t in threads:
                    c = vc.get(t)
                    if c is None:
                        row.append("")
                    elif c["error"]:
                        row.append("error")
                        errors.append(f"`{c['key']}`: {c['error']}")
                    else:
                        row.append(fmt_ns(c.get("ns_per_op")) + core_mark(c))
                for t in fast_cols:
                    c = vc.get(t)
                    row.append(
                        fmt_ns(c.get("ns_fast_median")) if c and not c["error"] else ""
                    )
                rows.append(row)
            out.append(
                table(
                    ["variant"]
                    + [f"t={t}" for t in threads]
                    + [f"t={t} fast" for t in fast_cols],
                    rows,
                )
            )
            for t in sorted({threads[0], threads[-1]}):
                rows = []
                for v in TP_VARIANTS:
                    c = next(
                        (
                            c
                            for c in sc
                            if c["variant"] == v
                            and c["threads_n"] == t
                            and not c["error"]
                        ),
                        None,
                    )
                    if c is None:
                        continue
                    dc = num(c.get("dc_per_op"))
                    dcs = fmt_g(dc)
                    if v.startswith("D") and not math.isnan(dc):
                        dcs += "*"
                    row = [
                        v,
                        fmt(c.get("Mops_total"), 1),
                        f"{fmt_ns(c.get('ns_thread_min'))}-{fmt_ns(c.get('ns_thread_max'))}",
                        f"{fmt_ns(c.get('ns_rep_min'))}-{fmt_ns(c.get('ns_rep_max'))}",
                    ]
                    if nruns > 1:
                        row.append(spread_str(c))
                    row += [
                        fmt_g(c.get("steps_per_rep")),
                        fmt(c.get("busy_cpus"), 1),
                        dcs,
                        pct_lat(c, "alloc"),
                        pct_lat(c, "free"),
                        f"{fmt_n(c.get('samples_alloc'))} / {fmt_n(c.get('samples_free'))}",
                    ]
                    rows.append(row)
                hdr = [
                    "variant",
                    "Mops/s total",
                    "ns thread min-max",
                    "ns rep min-max",
                ]
                if nruns > 1:
                    hdr.append("ns runs min / med / max")
                hdr += [
                    "steps/rep",
                    "busy CPUs",
                    "dc/call",
                    "alloc p50 / p99 / p99.9 / max ns",
                    "free p50 / p99 / p99.9 / max ns",
                    "n alloc / free",
                ]
                out.append(f"*{wl}, {label}, {t} thread(s): details*\n")
                out.append(table(hdr, rows))
        if wl in ("cross", "handoff"):
            out.append(f"*{wl}: tcache slow-path counters per call*\n")
            rows = []
            for c in sorted(
                (c for c in wc if c["variant"][0] in "AB" and not c["error"]),
                key=lambda c: (TP_VARIANTS.index(c["variant"]), c["threads_n"]),
            ):
                rows.append(
                    [
                        c["variant"],
                        str(c["threads_n"]),
                        fmt_ns(c.get("ns_per_op")),
                        fmt_g(c.get("remote_frees_pc")),
                        fmt_g(c.get("direct_remote_frees_pc")),
                        fmt_g(c.get("flushes_pc")),
                        fmt_g(c.get("refills_pc")),
                        fmt_g(c.get("seals_pc")),
                        fmt_g(c.get("slow_allocs_pc")),
                        fmt_g(c.get("dc_per_op")),
                    ]
                )
            out.append(
                table(
                    [
                        "variant",
                        "threads",
                        "ns/call",
                        "remote frees",
                        "direct remote frees",
                        "flushes",
                        "refills",
                        "seals",
                        "slow allocations",
                        "driver calls",
                    ],
                    rows,
                )
            )
    if errors:
        out.append("**Errors**\n\n" + "\n".join(f"- {e}" for e in errors) + "\n")
    return "\n".join(out)


def checks_section(cells: list[dict], ctx: dict) -> str:
    """Self-checks: sampled p50 vs the throughput, machine load per cell."""
    floor = num(ctx.get("clock_overhead_slow_ns")) + num(ctx.get("clock_resolution_ns"))
    out = ["## Self-checks\n"]
    flagged = []
    for c in cells:
        if c["error"]:
            continue
        ns = num(c.get("ns_per_op"))
        limit = 4 * ns + floor
        for kind in ("alloc", "free"):
            p50 = num(c.get(f"{kind}_p50"))
            if not math.isnan(p50) and p50 > limit:
                flagged.append(
                    f"`{c['key']}` {kind} p50 {fmt_ns(p50)} ns > 4 x {fmt_ns(ns)} + {fmt(floor, 0)}"
                )
    out.append(
        "**Sampling** (a sampled p50 above 4 x the throughput's ns per call plus the clock "
        f"floor ({fmt(floor, 0)} ns) would mean the samples are not representative): "
        + (
            "no cell flagged.\n"
            if not flagged
            else f"{len(flagged)} cell(s) flagged:\n\n"
            + "\n".join(f"- {f}" for f in flagged)
            + "\n"
        )
    )
    busy = []
    for c in cells:
        if c["error"]:
            continue
        b = num(c.get("busy_cpus"))
        t = c.get("threads_n", 0)
        if not math.isnan(b) and b > t + 1.0:
            busy.append(f"`{c['key']}`: {b:.1f} busy CPUs for {t} threads")
    out.append(
        "**Machine load** (busy CPUs from `/proc/stat` during the repetitions above the "
        "cell's thread count + 1 means other work ran): "
        + (
            "no cell flagged.\n"
            if not busy
            else f"{len(busy)} cell(s):\n\n"
            + "\n".join(f"- {b}" for b in busy[:40])
            + ("\n- ..." if len(busy) > 40 else "")
            + "\n"
        )
    )
    return "\n".join(out)


def spread_section(cells: list[dict], nruns: int) -> str:
    if nruns < 2:
        return ""
    out = ["## Run-to-run spread\n"]
    rows = []
    rel = []
    for c in cells:
        vals = [v for v in c.get("ns_per_op_runs", []) if not math.isnan(v)]
        if len(vals) < 2:
            continue
        m = statistics.median(vals)
        r = (max(vals) - min(vals)) / m if m > 0 else NAN
        rel.append((r, c, vals))
    rel.sort(key=lambda x: -x[0] if not math.isnan(x[0]) else 0)
    if rel:
        allr = [r for r, _, _ in rel if not math.isnan(r)]
        out.append(
            f"(max - min) / median of ns per call over {nruns} runs, {len(rel)} cells: median "
            f"{fmt_pct(statistics.median(allr))}, 90th percentile "
            f"{fmt_pct(sorted(allr)[int(0.9 * (len(allr) - 1))])}, max {fmt_pct(max(allr))}. "
            "The 30 widest cells (all cells in `throughput.csv`, column `ns_per_op_runs`):\n"
        )
        for r, c, vals in rel[:30]:
            rows.append(
                [
                    f"`{c['key']}`",
                    f"{fmt_ns(min(vals))} / {fmt_ns(statistics.median(vals))} / {fmt_ns(max(vals))}",
                    fmt_pct(r),
                ]
            )
        out.append(table(["cell", "ns min / median / max", "spread"], rows))
    return "\n".join(out)


def sweep_section(cells: list[dict]) -> str:
    out = []
    sweep = [c for c in cells if c["kind"] == "sweep" and not c["error"]]
    if sweep:
        out.append(
            "### 3f. Retention knob sweep: `thread_span_cache_spans`, 32 KiB burst\n"
        )
        out.append(
            "ns per call (median thread) and, after the run with every block freed and the "
            "threads still alive, the tcache's reserved bytes and the part of it in thread "
            "span caches / the instance span cache / bins (MiB).\n"
        )
        rows = []
        for c in sorted(
            sweep, key=lambda c: (c["variant"], c["threads_n"], c["span_cache_n"])
        ):
            rows.append(
                [
                    c["variant"],
                    str(c["threads_n"]),
                    str(c["span_cache_n"]),
                    fmt_ns(c.get("ns_per_op")) + core_mark(c),
                    fmt(c.get("idle_reserved_MiB"), 1),
                    fmt(c.get("idle_heap_cached_MiB"), 1),
                    fmt(c.get("idle_inst_cached_MiB"), 1),
                    fmt(c.get("idle_bins_MiB"), 2),
                ]
            )
        out.append(
            table(
                [
                    "variant",
                    "threads",
                    "span cache",
                    "ns/call",
                    "reserved",
                    "thread span caches",
                    "instance cache",
                    "bins",
                ],
                rows,
            )
        )
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Memory and fragmentation
# ---------------------------------------------------------------------------


def alloc_of(variant: str) -> str:
    return variant.split("-")[0]


def e_peak(r: dict) -> float:
    """malloc (child process): peak RSS growth from VmHWM (reset at the start checkpoint);
    every page of every block is touched, so it covers the blocks."""
    cps = r.get("checkpoints", [])
    if not cps:
        return NAN
    hwm = max(num(c.get("vm_hwm")) for c in cps)
    base = num(cps[0].get("vm_hwm"))
    if math.isnan(base):
        base = num(cps[0].get("rss"))
    return hwm - base


def peak_numbers(r: dict) -> dict:
    """'own' = what the allocator itself holds; 'pinned' = pinned bytes taken from
    the driver (E: peak RSS growth, not pinned)."""
    cps = r.get("checkpoints", [])
    a = alloc_of(r["variant"])
    res = {"own": NAN, "pinned": NAN}
    if not cps:
        return res
    last = cps[-1]
    if a in ("A", "A2", "B", "B2"):
        res["own"] = max(num(c["reserved"]) for c in cps)
        res["pinned"] = num(last["pool_reserved_high"])
    elif a == "C":
        res["own"] = num(last["c_peak_held"])
        res["pinned"] = num(last["c_upstream_pinned"])
    elif a == "D":
        res["own"] = num(last["pool_reserved_high"])
        res["pinned"] = num(last["pool_reserved_high"])
    elif a == "E":
        res["own"] = res["pinned"] = e_peak(r)
    return res


def memory_csv(records: list[dict], path: Path) -> None:
    keys = None
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        for r in records:
            for c in r.get("checkpoints", []):
                row = {
                    "family": r["family"],
                    "name": r["name"],
                    "variant": r["variant"],
                    "threads": r["threads"],
                    "ideal_peak": r.get("ideal_peak"),
                }
                row.update(c)
                if keys is None:
                    keys = list(row.keys())
                    w.writerow(keys)
                w.writerow([row.get(k) for k in keys])


def mem_header(variants: list[str]) -> list[str]:
    return [("E (heap, not pinned)" if v == "E" else v) for v in variants]


def peak_section(records: list[dict]) -> str:
    out = ["## 2. Peak memory\n"]
    out.append(
        "Identical seeded traces for every allocator; each measurement uses fresh allocator "
        "instances and a fresh upstream (pools created with `initial_pool_size = 0`; C a fresh "
        "fixed-size pool; E a fresh process). **ideal** = sum over threads of each thread's "
        "peak live requested bytes. Threads meet on a barrier after each phase. In the ramp "
        "(and the fragmentation trace) every thread's peak is at the end of a grow phase, so "
        "all threads are at their peak together and the ideal is the true concurrent peak. In "
        "the random mix the threads replace blocks after the fill barrier, so their peaks "
        "need not coincide: the ideal is an upper bound, and the table also shows the live "
        "bytes at the checkpoints (a lower bound).\n\n"
        "**Headline: pinned from the driver** at the peak. A/B: the dedicated upstream pool's "
        "`reserved_bytes_high`; D: its pool's `reserved_bytes_high`; C: pinned bytes of its "
        "`fixed_size_host_memory_resource` pools (8 MiB per expansion); E (not pinned): peak "
        "RSS growth (`VmHWM`, reset at the start; every page of every block is touched). The "
        "cudaMemPool reserves in 32 MiB steps (observed), so below about 100 MiB the A/B/D "
        "numbers mostly show that step.\n"
    )
    mix = [r for r in records if r.get("family") == "peak_mix" and "checkpoints" in r]
    keys = sorted(
        {(r["d1"], r["slots"], r["threads"]) for r in mix},
        key=lambda k: (int(k[0].split("-")[1]), k[1], k[2]),
    )
    for kind in ("pinned", "own"):
        rows = []
        for d1, slots, threads in keys:
            rs = {
                r["variant"]: r
                for r in mix
                if (r["d1"], r["slots"], r["threads"]) == (d1, slots, threads)
            }
            any_r = next(iter(rs.values()))
            ideal = num(any_r["ideal_peak"])
            lower = max(num(c["live"]) for c in any_r["checkpoints"])
            row = [d1, str(slots), str(threads), fmt_mib(ideal), fmt_mib(lower)]
            for v in MEM_VARIANTS:
                r = rs.get(v)
                if r is None:
                    row.append("")
                    continue
                p = peak_numbers(r)
                if kind == "pinned":
                    row.append(
                        f"{fmt_mib(p['pinned'])} ({fmt(p['pinned'] / ideal, 2)}x)"
                    )
                elif alloc_of(v) in ("A", "A2", "B", "B2", "C"):
                    row.append(
                        f"{fmt_mib(p['own'])} ({fmt(p['own'] / ideal, 2)}x) [{fmt_mib(p['pinned'])}]"
                    )
                else:
                    row.append(f"{fmt_mib(p['own'])} ({fmt(p['own'] / ideal, 2)}x)")
            rows.append(row)
        if kind == "pinned":
            out.append(
                "**Random mix, peak pinned from the driver: MiB (ratio to ideal)**\n"
            )
        else:
            out.append(
                "**Random mix, peak held by the allocator itself: MiB (ratio to ideal) "
                "[pinned from the driver]**. A/B: tcache superblocks; C: 1 MiB upstream "
                "blocks carved into slabs. Their upstream's driver granularity is excluded "
                "here and shown in brackets; D and E have no separate layer (same as above).\n"
            )
        out.append(
            table(
                [
                    "sizes",
                    "slots/thread",
                    "threads",
                    "ideal MiB",
                    "live at checkpoints MiB",
                ]
                + mem_header(MEM_VARIANTS),
                rows,
            )
        )
    ramp = [r for r in records if r.get("family") == "ramp" and "checkpoints" in r]
    if ramp:
        out.append(
            "**Ramp: grow to the target with sizes d1, shrink to 10 %, grow again with d2. "
            "Peak pinned MiB (ratio to ideal); in brackets the allocator's own peak.**\n"
        )
        rows = []
        for name, threads in sorted({(r["name"], r["threads"]) for r in ramp}):
            rs = {
                r["variant"]: r
                for r in ramp
                if (r["name"], r["threads"]) == (name, threads)
            }
            ideal = num(next(iter(rs.values()))["ideal_peak"])
            row = [name.replace("ramp ", ""), str(threads), fmt_mib(ideal)]
            for v in MEM_VARIANTS:
                r = rs.get(v)
                if r is None:
                    row.append("")
                    continue
                p = peak_numbers(r)
                row.append(
                    f"{fmt_mib(p['pinned'])} ({fmt(p['pinned'] / ideal, 2)}x) [{fmt_mib(p['own'])}]"
                )
            rows.append(row)
        out.append(
            table(["d1 -> d2", "threads", "ideal MiB"] + mem_header(MEM_VARIANTS), rows)
        )
    pending = [
        r for r in records if r.get("family") == "pending" and "checkpoints" in r
    ]
    if pending:
        out.append("### 2a. With GPU work pending at free time\n")
        out.append(
            "The random mix (64-32768 B, 1024 slots per thread) on the stream API, where each "
            "thread's stream gets a 4 KiB host-to-device copy from every 8th block right before "
            "its free and a 1 ms host function every 64 frees, so frees happen with work on "
            "the block still queued. `pending` = threads whose stream still had work at the "
            "checkpoint. Limits: the work is short and synthetic (copies and host sleeps, no "
            "kernels), only one size range is run, and a slow allocator (D at 8 threads) may "
            "finish the stream's work before a checkpoint. MiB: reserved = tcache superblocks "
            "/ D pool; pool = upstream pool reserved; then the tcache's stream-ordered "
            "caches.\n"
        )
        rows = []
        for r in sorted(
            pending, key=lambda r: (r["threads"], MEM_VARIANTS.index(r["variant"]))
        ):
            for c in r["checkpoints"]:
                if c["label"] == "start":
                    continue
                rows.append(
                    [
                        str(r["threads"]),
                        r["variant"],
                        c["label"],
                        fmt(c.get("pending_streams"), 0),
                        fmt_mib(c.get("live")),
                        fmt_mib(c.get("reserved")),
                        fmt_mib(c.get("pool_reserved")),
                        fmt_mib(c.get("tc_stream")),
                        fmt_mib(c.get("tc_parked")),
                        fmt_mib(c.get("tc_limbo")),
                        fmt_mib(c.get("tc_orphaned")),
                        fmt_mib(c.get("tc_orphan_heap_spans")),
                    ]
                )
        out.append(
            table(
                [
                    "threads",
                    "variant",
                    "stage",
                    "pending",
                    "live",
                    "reserved",
                    "pool",
                    "stream bins",
                    "parked",
                    "limbo",
                    "orphaned sets",
                    "orphaned heaps",
                ],
                rows,
            )
        )
        peak_rows = []
        for r in sorted(
            pending, key=lambda r: (r["threads"], MEM_VARIANTS.index(r["variant"]))
        ):
            same = next(
                (
                    m
                    for m in mix
                    if m["variant"] == r["variant"]
                    and m["threads"] == r["threads"]
                    and m["slots"] == r["slots"]
                    and m["d1"] == r["d1"]
                ),
                None,
            )
            p = peak_numbers(r)
            q = peak_numbers(same) if same else {"own": NAN, "pinned": NAN}
            peak_rows.append(
                [
                    str(r["threads"]),
                    r["variant"],
                    f"{fmt_mib(p['own'])} [{fmt_mib(p['pinned'])}]",
                    f"{fmt_mib(q['own'])} [{fmt_mib(q['pinned'])}]",
                ]
            )
        out.append(
            "*Peak own [pinned] MiB with pending work vs the same trace without*\n"
        )
        out.append(
            table(["threads", "variant", "pending work", "no pending work"], peak_rows)
        )
    errors = [
        f"{r.get('name')} {r.get('variant')} t{r.get('threads')}: {r['error']}"
        for r in records
        if "error" in r
    ]
    if errors:
        out.append("**Errors**\n\n" + "\n".join(f"- {e}" for e in errors) + "\n")
    return "\n".join(out)


def checkpoint_reserved(r: dict, c: dict) -> float:
    a = alloc_of(r["variant"])
    if a == "E":
        base = num(r["checkpoints"][0]["reserved"])
        return max(num(c["reserved"]) - base, 0.0)
    return num(c["reserved"])


def frag_section(records: list[dict], ctx: dict) -> str:
    out = ["## 3. Fragmentation\n"]
    internal = [r for r in records if r.get("family") == "internal"]
    if internal:
        out.append("### 3a. Internal fragmentation\n")
        out.append(
            "(bytes handed out - bytes requested) / bytes requested, for log-uniform request "
            "sizes. A/B: size-class rounding (computed from the class table), and separately "
            "the span tail (bytes of a 64 KiB span after its last whole block, charged per "
            "block). C: slab rounding (512 B minimum slab). D: cudaMemPool `used_bytes` counts "
            "requested bytes (0 below), so its rounding is measured from the address gaps of "
            "neighbouring live blocks, and as reserved / requested - 1 with about "
            f"{'32' if ctx.get('quick') == 'yes' else '128'} MiB live (includes chunk "
            "granularity). E: `malloc_usable_size` (and + 8 B chunk header).\n"
        )
        rows = []
        for r in internal:
            rows.append(
                [
                    r["dist"],
                    fmt_pct(r.get("tcache_internal")),
                    fmt_pct(r.get("tcache_span_tail")),
                    fmt_pct(r.get("small_slab_internal")),
                    fmt_pct(r.get("mempool_used_minus_requested")),
                    fmt_pct(r.get("mempool_gap_internal")),
                    fmt_pct(r.get("mempool_reserved_over_requested")),
                    fmt_pct(r.get("malloc_usable_internal")),
                    fmt_pct(r.get("malloc_chunk_internal")),
                ]
            )
        out.append(
            table(
                [
                    "sizes",
                    "A/B classes",
                    "A/B span tail",
                    "C slabs (<= 8 KiB)",
                    "D used-req",
                    "D address gaps",
                    "D reserved/req",
                    "E usable",
                    "E chunk",
                ],
                rows,
            )
        )
    frag = [r for r in records if r.get("family") == "frag" and "checkpoints" in r]
    if frag:
        out.append("### 3b. External fragmentation over a checkpointed trace\n")
        out.append(
            "Fill to L live bytes with d1; then 3 cycles of: free a random 50 % of the "
            "blocks, free down to 10 % of L, allocate back up to L with the other distribution "
            "(cycles 1 and 3: d2, cycle 2: d1). Cell: reserved MiB (1 - live / reserved); for "
            "A/B `tcache / pool` MiB, the second number being what their upstream pool took "
            "from the driver (D's number is its pool). C: held upstream blocks; E: heap "
            "(`mallinfo2` arena + mmap) growth, clamped at 0. D (used): `1 - used / reserved` "
            "of D's pool.\n"
        )
        for name, threads in sorted({(r["name"], r["threads"]) for r in frag}):
            rs = {
                r["variant"]: r
                for r in frag
                if (r["name"], r["threads"]) == (name, threads)
            }
            variants = [v for v in MEM_VARIANTS if v in rs]
            any_r = next(iter(rs.values()))
            labels = [c["label"] for c in any_r["checkpoints"]]
            rows = []
            for i, label in enumerate(labels):
                live = num(any_r["checkpoints"][i]["live"])
                row = [label, fmt_mib(live)]
                for v in variants:
                    c = rs[v]["checkpoints"][i]
                    res = checkpoint_reserved(rs[v], c)
                    f = 1 - live / res if res and res > 0 else NAN
                    if alloc_of(v) in ("A", "A2", "B", "B2"):
                        row.append(
                            f"{fmt_mib(res)} / {fmt_mib(c.get('pool_reserved'))} ({fmt_pct(f)})"
                        )
                    else:
                        row.append(f"{fmt_mib(res)} ({fmt_pct(f)})")
                if "D-stream" in rs:
                    c = rs["D-stream"]["checkpoints"][i]
                    used, res = num(c["used"]), num(c["reserved"])
                    row.append(fmt_pct(1 - used / res) if res > 0 else "-")
                rows.append(row)
            hdr = ["checkpoint", "live MiB"] + mem_header(variants)
            if "D-stream" in rs:
                hdr.append("D (used)")
            out.append(f"**{name}, {threads} thread(s)**\n")
            out.append(table(hdr, rows))
    reuse = [r for r in records if r.get("family") == "reuse" and "reuse" in r]
    if reuse:
        out.append(
            "### 3c. Reuse of freed memory by the same size and by a larger size\n"
        )
        out.append(
            "One thread fills L with small blocks, frees a random 50 % or 90 % of them, then "
            "allocates blocks of the same size, or of a larger size, one at a time until the "
            "reserved bytes grow (or freed + 64 MiB). Size-class allocators (A/B, C) can give "
            "a larger class only whole free spans or slabs, so after random frees the larger "
            "size gets ~0 by construction; the same size is the meaningful reuse check. The "
            "growth step differs per allocator: A/B a 4 MiB superblock, C a 1 MiB block, D a "
            "32 MiB pool chunk, E the heap top. 'free in reserve' = reserved - live before the "
            "second phase (D and E may have headroom beyond the freed bytes).\n"
        )
        rows = []
        for r in reuse:
            u = r["reuse"]
            freed = num(u["freed_bytes"])
            free_res = num(u["reserved_before"]) - num(u["live_small_bytes"])
            if alloc_of(r["variant"]) == "E":
                free_res -= num(u["baseline_reserved"])
            reused = num(u["reused_bytes"])
            rows.append(
                [
                    r["name"].replace("reuse ", ""),
                    r["variant"],
                    fmt_mib(freed),
                    fmt_mib(free_res),
                    fmt_mib(reused),
                    fmt(reused / freed, 2),
                ]
            )
        out.append(
            table(
                [
                    "small, freed -> target (B)",
                    "variant",
                    "freed MiB",
                    "free in reserve MiB",
                    "allocated before growth MiB",
                    "/ freed",
                ],
                rows,
            )
        )
    mix = [r for r in records if r.get("family") == "peak_mix" and "checkpoints" in r]
    if mix:
        out.append("### 3d. Thread-cache retention after everything was freed\n")
        out.append(
            "Random mix, then every block freed: with the threads alive (`freed`), after they "
            "exited (`exited`) and after `trim()` (E: `malloc_trim(0)`; C and D have no trim). "
            "MiB. A/B, all from `stats()`: blocks in clean bins, stream bins, parked stream "
            "caches, limbo, orphaned sets; fully free spans in thread span caches and in the "
            "instance cache; free blocks inside partly used spans (`span_free_bytes`), span "
            "tails, uncarved superblock bytes; `residual` = reserved minus all of those (0 when "
            "the accounting is complete). 'in orphaned heaps' = spans held by heaps of exited "
            "threads (a subset of the columns before it).\n"
        )
        hi = max(int(r["d1"].split("-")[1]) for r in mix)
        slots_avail = {r["slots"] for r in mix}
        slots = 1024 if 1024 in slots_avail else max(slots_avail)
        rows = []
        cols = [
            "tc_clean",
            "tc_stream",
            "tc_parked",
            "tc_limbo",
            "tc_orphaned",
            "tc_heap_cached",
            "tc_inst_cached",
            "tc_span_free",
            "tc_span_tail",
            "tc_uncarved",
        ]
        for threads in sorted({r["threads"] for r in mix}):
            for v in MEM_VARIANTS:
                r = next(
                    (
                        r
                        for r in mix
                        if r["variant"] == v
                        and r["threads"] == threads
                        and r["slots"] == slots
                        and r["d1"].endswith(f"-{hi}")
                    ),
                    None,
                )
                if r is None:
                    continue
                for c in r["checkpoints"]:
                    if c["label"] not in ("freed", "exited", "trimmed"):
                        continue
                    res = checkpoint_reserved(r, c)
                    parts = [num(c.get(k)) for k in cols]
                    if any(math.isnan(p) for p in parts):
                        residual = NAN
                    else:
                        residual = res - sum(parts) - num(c.get("tc_live"))
                    rows.append(
                        [str(threads), v, c["label"], fmt_mib(res)]
                        + [fmt_mib(p) for p in parts]
                        + [fmt_mib(residual), fmt_mib(c.get("tc_orphan_heap_spans"))]
                    )
        out.append(f"sizes 64-{hi} B, {slots} slots per thread\n")
        out.append(
            table(
                [
                    "threads",
                    "variant",
                    "stage",
                    "reserved",
                    "clean bins",
                    "stream bins",
                    "parked",
                    "limbo",
                    "orphaned sets",
                    "thread span caches",
                    "instance cache",
                    "span free blocks",
                    "span tails",
                    "uncarved",
                    "residual",
                    "in orphaned heaps",
                ],
                rows,
            )
        )
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def load_json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def write_report(out_dir: Path) -> Path:
    runs = run_dirs(out_dir)
    machines = [load_json(r / "machine.json") for r in runs]
    machine = machines[0] if machines else {}
    tp_runs = [parse_throughput(r / "throughput.json") for r in runs]
    tp_runs = [t for t in tp_runs if t]
    cells = combine_runs(tp_runs) if tp_runs else []
    nruns = len(tp_runs)
    mem = load_json(runs[0] / "memory.json")
    records = mem.get("records", [])
    ctx = machine.get("context", {}) or mem.get("context", {})
    tp_ctx = dict(ctx)
    tp_json = runs[0] / "throughput.json"
    if tp_json.exists():
        gb_ctx = json.loads(tp_json.read_text()).get("context", {})
        if "pab_context" in gb_ctx:
            tp_ctx = json.loads(gb_ctx["pab_context"])
    if cells:
        throughput_csv(cells, out_dir / "throughput.csv")
    if records:
        memory_csv(records, out_dir / "memory_checkpoints.csv")

    lines = ["# Pinned host allocator benchmarks\n"]
    mode = "quick" if tp_ctx.get("quick") == "yes" else "full"
    lines.append(
        f"Run {machine.get('date', '?')} ({mode} mode, {max(nruns, 1)} run(s)), `git describe`: "
        f"`{machine.get('git_describe', '?')}`. Raw data next to this file "
        f"({'run<i>/' if len(runs) > 1 or runs[0] != out_dir else ''}`throughput.json` "
        "(Google Benchmark), `memory.json`, logs) and the CSV extracts.\n"
    )
    warnings = []
    if any(m.get("busy_start") for m in machines):
        warnings.append(
            "**The machine was busy when a run started** (1-minute load average above the limit, "
            "run with --allow-busy): treat t >= 16 cells and every latency maximum with care."
        )
    if any(m.get("sources_newer_than_binary") for m in machines):
        warnings.append(
            "**A library source file is newer than the benchmark binary**: the numbers may not "
            "belong to the current sources."
        )
    if len({m.get("src_include_tree_sha") for m in machines}) > 1:
        warnings.append("**The runs were taken on different source trees.**")
    if warnings:
        lines.append("\n".join(f"> {w}" for w in warnings) + "\n")
    lines.append("## Machine and build\n")
    durations = [m.get("durations_s", {}) for m in machines]
    lines.append(
        table(
            ["item", "value"],
            [
                ["CPU", ", ".join(machine.get("cpu_models", [])) or "?"],
                [
                    "CPUs (fastest first; threads pinned in this order)",
                    ctx.get("cpu_map", "?"),
                ],
                ["NUMA nodes online", machine.get("numa_nodes_online", "?")],
                ["GPU (nvidia-smi)", machine.get("nvidia_smi", "?")],
                [
                    "CUDA runtime / driver",
                    f"{ctx.get('cuda_runtime', '?')} / {ctx.get('cuda_driver', '?')}",
                ],
                ["kernel", machine.get("uname", "?")],
                ["RLIMIT_MEMLOCK", str(ctx.get("rlimit_memlock", "?"))],
                [
                    "clock",
                    f"{ctx.get('clock', '?')}: {fmt(num(ctx.get('clock_hz')) / 1e6, 0)} MHz, "
                    f"read cost {fmt(ctx.get('clock_overhead_ns'), 1)} ns on the fastest / "
                    f"{fmt(ctx.get('clock_overhead_slow_ns'), 1)} ns on the slowest CPU (median "
                    "back-to-back); resolution (smallest step observed) "
                    f"{fmt(ctx.get('clock_resolution_ns'), 1)} ns",
                ],
                [
                    "load average before / after (per run)",
                    "; ".join(
                        f"{m.get('loadavg_before', '?')} / {m.get('loadavg_after', '?')}"
                        for m in machines
                    ),
                ],
                [
                    "source tree",
                    f"src+include sha {machine.get('src_include_tree_sha', '?')} "
                    f"({machine.get('untracked_src_include_files', '?')} untracked files hashed), "
                    f"`git status --porcelain` sha {machine.get('git_status_porcelain_sha', '?')} "
                    f"({machine.get('git_status_lines', '?')} lines), HEAD "
                    f"`{machine.get('git_head', '?')[:12]}`",
                ],
                [
                    "binaries",
                    f"libcucascade.so {machine.get('libcucascade_mtime', '?')}, executable "
                    f"{machine.get('exe_mtime', '?')}; newest source "
                    f"{machine.get('newest_source', '?')}",
                ],
                [
                    "compiled-in tcache defaults",
                    ", ".join(
                        f"{k}={v}"
                        for k, v in (ctx.get("tcache_defaults") or {}).items()
                    ),
                ],
                [
                    "seed",
                    f"{ctx.get('seed', '?')} (traces are a function of seed, thread and sizes)",
                ],
                [
                    "settings",
                    f"reps {tp_ctx.get('reps')}, window {tp_ctx.get('window_ms')} ms, min steps "
                    f"{tp_ctx.get('min_steps')}, warm-up {tp_ctx.get('warmup_ms')} ms, latency "
                    f"window {tp_ctx.get('latency_ms')} ms (repeated up to "
                    f"{tp_ctx.get('latency_cap_ms')} ms for {tp_ctx.get('min_samples')} samples), "
                    f"mix slots {tp_ctx.get('mix_slots')}, cross batch "
                    f"{tp_ctx.get('cross_batch')} / ring {tp_ctx.get('ring_capacity')}, pinned "
                    f"cap {fmt_mib(tp_ctx.get('max_pinned_bytes'))} MiB",
                ],
                [
                    "durations (per run)",
                    "; ".join(
                        ", ".join(f"{k} {v:.0f} s" for k, v in d.items()) or "?"
                        for d in durations
                    ),
                ],
            ],
        )
    )
    lines.append("## Allocators and what is not comparable\n")
    lines.append(
        table(["id", "allocator"], [[k, v] for k, v in ALLOCATORS.items()])
        + "\n`-sync` = `allocate_sync`/`deallocate_sync`, `-stream` = `allocate(stream)`/"
        "`deallocate(stream)` with one non-blocking stream per thread.\n\n"
        "- **E is not pinned** memory; it is a CPU-allocator reference only.\n"
        "- **C pools only requests <= 8 KiB** (larger ones are a `cudaHostAlloc` each); it "
        "runs only workloads whose sizes are all <= 8 KiB, and its slabs are at least 512 B.\n"
        "- **N is not an allocator**; it is the cost of the benchmark loop itself.\n"
        "- C-sync synchronizes the legacy default stream on every call; D-sync synchronizes "
        "the per-thread default stream on every allocation.\n"
        "- B / B2 on a single NUMA node measure only the dispatch cost of the wrapper over A.\n"
        "- Threads beyond the number of fast cores run on slower cores (CPU map; † marks).\n"
    )
    if mode == "quick":
        lines.append(
            "- **Quick mode**: fewer thread counts, shorter windows, fewer repetitions and "
            "fewer latency samples than the methodology asks for; smaller memory traces. For "
            "smoke testing only.\n"
        )
    lines.append(checks_section(cells, tp_ctx))
    lines.append(throughput_section(cells, tp_ctx, nruns))
    lines.append(spread_section(cells, nruns))
    lines.append(peak_section(records))
    lines.append(frag_section(records, ctx))
    lines.append(sweep_section(cells))
    if len(runs) > 1:
        lines.append(
            "\nMemory tables come from run1 (the traces are deterministic); the other runs' "
            "`memory.json` are kept next to it.\n"
        )
    path = out_dir / "report.md"
    path.write_text("\n".join(lines))
    return path


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--build-dir", type=Path, default=REPO / "build" / "bench")
    parser.add_argument(
        "--exe", type=Path, help="benchmark executable (overrides --build-dir)"
    )
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--repeat", type=int, default=1, help="full runs to take (spread)"
    )
    parser.add_argument(
        "--max-load",
        type=float,
        default=1.0,
        help="refuse above this 1-minute load average",
    )
    parser.add_argument(
        "--allow-busy", action="store_true", help="run anyway (flagged in the report)"
    )
    parser.add_argument(
        "--sections",
        default="throughput,memory",
        help="comma list of throughput, memory",
    )
    parser.add_argument("--report-only", type=Path, metavar="DIR")
    parser.add_argument("extra", nargs="*", help="after --: passed to the executable")
    args = parser.parse_args()

    if args.report_only:
        print(write_report(args.report_only))
        return 0
    exe = args.exe or args.build_dir / "benchmark" / EXE_NAME
    if not exe.exists():
        raise SystemExit(f"{exe} not found; build target {EXE_NAME} first")
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = args.out_dir or REPO / "results" / "pinned_allocator" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    quick = ["--quick"] if args.quick else []
    sections = {s.strip() for s in args.sections.split(",") if s.strip()}

    for i in range(1, max(args.repeat, 1) + 1):
        run_dir = out_dir / f"run{i}"
        run_dir.mkdir(exist_ok=True)
        busy = load1() > args.max_load
        if busy and not args.allow_busy:
            raise SystemExit(
                f"1-minute load average {load1():.2f} > {args.max_load}: refusing to measure "
                "(wait for an idle machine, or pass --allow-busy to run anyway and flag it)"
            )
        machine = machine_info(exe)
        machine["busy_start"] = busy
        machine["durations_s"] = {}
        if machine.get("sources_newer_than_binary"):
            print(
                "WARNING: a library source is newer than the benchmark binary "
                f"({machine['newest_source']}); rebuild before taking final numbers",
                file=sys.stderr,
            )
        (run_dir / "machine.json").write_text(json.dumps(machine, indent=2) + "\n")
        if "throughput" in sections:
            machine["durations_s"]["throughput"] = run_logged(
                [
                    str(exe),
                    "--section=throughput",
                    *quick,
                    f"--benchmark_out={run_dir / 'throughput.json'}",
                    "--benchmark_out_format=json",
                    *args.extra,
                ],
                run_dir / "throughput.log",
            )
        if "memory" in sections:
            machine["durations_s"]["memory"] = run_logged(
                [
                    str(exe),
                    "--section=memory",
                    *quick,
                    f"--json-out={run_dir / 'memory.json'}",
                    *[a for a in args.extra if not a.startswith("--benchmark")],
                ],
                run_dir / "memory.log",
            )
        machine["loadavg_after"] = loadavg()
        (run_dir / "machine.json").write_text(json.dumps(machine, indent=2) + "\n")
    report = write_report(out_dir)
    print(f"\nreport: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
