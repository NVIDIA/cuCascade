# cuCascade Benchmarks

This directory contains performance benchmarks for the cuCascade library using Google Benchmark.

## Building the Benchmarks

The benchmarks are built by default when you configure the project. They exercise the cudf-backed
converters, so they are skipped when `CUCASCADE_BUILD_CUDF=OFF`. To disable them:

```bash
cmake -DCUCASCADE_BUILD_BENCHMARKS=OFF ..
```

To build the project with benchmarks enabled:

```bash
# From the project root
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build . --target cucascade_benchmarks
```

With pixi, `pixi run build` builds the release preset (including the benchmarks) into
`build/release`, and `pixi run benchmarks` runs `cucascade_benchmarks` from there.

## Running the Benchmarks

After building, you can run all benchmarks:

```bash
# From the build directory
./benchmark/cucascade_benchmarks
```

### Running Specific Benchmarks

To run only specific benchmarks, use filters:

```bash
# Run only conversion benchmarks
./benchmark/cucascade_benchmarks --benchmark_filter=Convert

# Run only throughput benchmarks
./benchmark/cucascade_benchmarks --benchmark_filter=Throughput
```

## Available Benchmarks

### Representation Converter Benchmarks

Located in `benchmark_representation_converter.cpp`:

1. **BM_ConvertGpuToHost**: Benchmarks GPU to HOST memory conversion with varying data sizes
   - Tests with different data sizes
   - Tests with different column counts
   - Reports throughput in bytes/second

2. **BM_ConvertHostToGpu**: Benchmarks HOST to GPU memory conversion
   - Similar parameterization as GPU to HOST
   - Measures upload performance

3. **BM_ConvertGpuToHostFast**: Benchmarks GPU to `host_data_representation` conversion (fast path,
   no `cudf::pack`)
   - Similar parameterization as GPU to HOST

4. **BM_ConvertHostFastToGpu**: Benchmarks `host_data_representation` to GPU conversion
   - Similar parameterization as GPU to HOST

5. **BM_GpuToHostThroughput**: Focuses on memory bandwidth for GPU→HOST transfers
   - Tests with data sizes
   - Reports throughput in GiB/s

6. **BM_HostToGpuThroughput**: Focuses on memory bandwidth for HOST→GPU transfers
   - Similar parameterization as GPU to HOST throughput
   - Reports throughput in GiB/s

All benchmarks in this file measure different thread counts.
The multi-threading is explicitly implemented instead of relying on googlebenchmark's built-in threading functionality,
because that resulted in improper results.

### Disk Converter Benchmarks

Located in `benchmark_disk_converter.cpp`. These convert through DISK memory spaces mounted at
`$CUCASCADE_BENCH_DISK_DIR` (default `/tmp`). Each benchmark runs once per DISK space, chosen by its
`disk` argument: `disk:0` has no io context of its own and adopts the process-shared default
(cuFile on a GPUDirect Storage mount, else uring); `disk:1` forces the cuFile io context (GDS when
available, cuFile compatibility mode otherwise), and its runs are skipped where no cuFile context
can start. Write benchmarks fdatasync the file and drop its page cache inside the timed loop, so
the flush is included in the timing; read benchmarks drop the cache before each read.

- **BM_ConvertGpuToDisk**, **BM_ConvertDiskToGpu**, **BM_ConvertHostToDisk**,
  **BM_ConvertDiskToHost**: numeric-column size sweeps between GPU/HOST and DISK
- **BM_ConvertGpuToDiskStringColumns**, **BM_ConvertGpuToDiskListColumns**,
  **BM_ConvertGpuToDiskStructColumns**: GPU to DISK with nested and variable-width columns
- **BM_{Write,Read}{Numeric,String,List,Struct}**: write and read per column type

Sizes larger than 75% of free GPU memory are skipped. The `ref_gdsio_compat_write_GiBs` and
`ref_gdsio_compat_read_GiBs` counters are fixed baselines measured with gdsio (cuFile in
compatibility mode) on another machine and recorded in the source file, not measurements of the
current machine.

### GPU to GPU Converter Benchmarks

Located in `benchmark_gpu_to_gpu_converter.cpp`. These require two GPUs with peer access and
otherwise report an error (`SkipWithError`) without running:

- **BM_ConvertGpuToGpu**: converts a fixed number of partitions from device 1 to device 0 on one
  thread, for varying row counts
- **BM_RawPeerCopy**: peer-copies the same number of bytes on one stream, as a lower bound for the
  converter

### Pinned Host Pool Benchmarks

Located in `benchmark_pinned_host_pool.cpp` and measuring `pinned_host_pool_memory_resource`; cases report an error (`SkipWithError`) without aborting the suite if device 0 or a HostNuma pool is unavailable. Its cases and the baselines to compare them with are described in the "Benchmark" part of the "Pinned Host Pool" section of `docs/memory-management.md`.

## Standalone Parquet Benchmarks

These are command-line programs, not Google Benchmark executables. Each prints its usage when run
without arguments.

Built when `CUCASCADE_BUILD_IO=ON` (the default) together with `CUCASCADE_BUILD_BENCHMARKS` and
`CUCASCADE_BUILD_CUDF`:

- `cucascade_parquet_benchmark`: full `cudf::io::read_parquet` using cudf's default datasource or
  the cucascade-io io_uring datasource
- `cucascade_parquet_io_benchmark`: raw column-chunk range reads into host or device memory,
  without parquet decode

Built only with `CUCASCADE_BUILD_S3_BENCHMARK=ON`, which needs aws-sdk-cpp. aws-sdk-cpp is not a
cuCascade dependency; use the `s3-bench` pixi environment and the `s3-bench` CMake preset, which
builds into `build/s3-bench`:

- `cucascade_s3_parquet_benchmark`: S3 parquet read using the cucascade-io REST datasource
- `cucascade_s3_parquet_io_benchmark`: the S3 analogue of `cucascade_parquet_io_benchmark`

```bash
# Builds cucascade_s3_parquet_benchmark
pixi run -e s3-bench build-s3-bench

# Builds the range-read variant
pixi run -e s3-bench cmake --build build/s3-bench --target cucascade_s3_parquet_io_benchmark
```

## Pinned Host Allocator Benchmarks

`cucascade_pinned_allocator_benchmarks` (`benchmark_pinned_host_allocators.cpp`) compares the
pinned host allocators: `pinned_host_tcache_resource` (A: `same_stream_reuse`, A2:
`event_per_free`), `numa_pinned_host_tcache_resource` (B: `pinned_threads`, B2:
`migrating_threads`), `small_pinned_host_memory_resource` (C, pools only requests <= 8 KiB, so
it runs only workloads within that range), `pinned_host_mempool_resource` (D, cudaMemPool),
`malloc`/`free` (E, not pinned; reference only) and a harness floor (N: an out-of-line call that
returns a fixed buffer; the cost of the benchmark loop itself). It needs only the core library
(no cudf), so it is built whenever the benchmarks are.

Use the runner, which writes the raw output and a `report.md` under
`results/pinned_allocator/<timestamp>/` (git-ignored):

```bash
pixi run cmake --preset release -B build/bench
pixi run cmake --build build/bench --target cucascade_pinned_allocator_benchmarks
python scripts/run_pinned_allocator_benchmarks.py --repeat 3   # final numbers, ~20 min per run
python scripts/run_pinned_allocator_benchmarks.py --quick      # smoke run, about 2 minutes
python scripts/run_pinned_allocator_benchmarks.py --report-only results/pinned_allocator/<dir>
# Arguments after -- go to the executable:
python scripts/run_pinned_allocator_benchmarks.py -- --threads=1,8 --benchmark_filter=tp/pair
```

The runner refuses to start a run when the 1-minute load average is above `--max-load` (1.0)
unless `--allow-busy` is given (the report then says so). It records the source tree (a hash of
`git diff HEAD -- src include` plus untracked sources, the `git status --porcelain` hash), the
binaries' timestamps (warning when a source is newer) and the allocator defaults compiled in.
With `--repeat N` each run gets its own `run<i>/` directory and the report shows medians across
runs and a run-to-run spread.

The executable has three sections (`--section=throughput|memory|all`, plus `context` for the
machine description):

- **Throughput and latency** (Google Benchmark, one benchmark per cell, `--benchmark_out` for
  JSON). Workloads: allocate+free pairs of a fixed size; a random mix over a live set per thread
  (rpmalloc-benchmark style, a seeded per-thread trace replayed identically for every allocator);
  cross-thread frees (n/2 producers only allocate, n/2 consumers only free, through a bounded
  SPSC ring per pair, so frees go back to the producer's memory); a balanced handoff ring (every
  thread allocates and frees at the same rate); bursts of 256 allocations then 256 frees; and
  rotation over 16 streams per thread (stream API only). Threads are pinned fastest core first
  and start together on a barrier. Each cell is validated once outside the timed region (a
  pattern written over every held block and checked after all threads wrote it), then: a
  warm-up, `--reps` windows of at least `--window-ms` and `--min-steps` steps with no per-call
  timing (each thread reads the clock about every 10 us for its deadline), and latency windows
  in which calls chosen by a per-thread random gap (mean 64 calls, down to every call for calls
  of 1 us or more) are timed into a log-linear histogram, repeated until each kind has
  `--min-samples` samples or `--latency-cap-ms`. The reported time is ns per call (one allocate
  or one deallocate) of the median thread (true median) in the median repetition; counters hold
  the median over the fastest cores only, the thread and repetition spread, total Mops/s, steps,
  machine-wide busy CPUs, driver calls and (tcache) slow-path counters per call, latency
  percentiles with their sample counts, and the bytes the tcache retains after the run.
- **Memory** (deterministic traces, `--json-out`): peak memory for the random mix, the same mix
  with GPU work pending on the blocks at free time (A, A2, D), and a grow / shrink / regrow ramp;
  external fragmentation at checkpoints of a fill / free 50 % / free to 10 % /
  refill-with-other-sizes trace; internal fragmentation of each allocator's rounding; reuse of
  freed blocks by the same and by a larger size; and thread-cache retention (with the threads
  alive, after they exit, after `trim()`). Every measurement creates fresh allocators and a fresh
  upstream pool (`initial_pool_size = 0`), so high-water marks are its own. The `malloc`
  measurements run in a child process each and use its peak RSS (`VmHWM`).

All pinned allocations are capped by `--max-pinned-bytes` (default 2 GiB: the pools'
`max_pool_size`); cells whose planned live bytes exceed 3/4 of it are skipped with an error. The
report starts with self-checks (sampled latency consistent with the throughput, machine load per
cell) and states which numbers are not comparable.

## Fixed-Size Host Memory Resource Benchmarks

`cucascade_fixed_size_benchmarks` (`benchmark_fixed_size_host_memory_resource.cpp`) measures
`fixed_size_host_memory_resource` through its public API only (`allocate_multiple_blocks`, the
RAII allocation, `release_blocks` / `return_blocks`, `reserve`, the getters), so the same source
measures the class before and after a change of its internals. API that may be added later
(`release_free_slabs`, a stats struct) is feature-detected at compile time and reported as "n/a"
where it does not exist. It needs only the core library. The resource is built the way
production builds it (`memory_space(host_memory_space_config)`), over two upstreams: U1 =
`make_default_host_memory_resource` (`numa_region_pinned_host_memory_resource`), U2 =
`pinned_host_mempool_resource`; and in two geometries: "small" (64 KiB blocks x 16 per slab) and
"prod" (1 MiB x 128).

```bash
python scripts/run_fixed_size_benchmarks.py --quick              # smoke run, under a minute
python scripts/run_fixed_size_benchmarks.py --label baseline --repeat 3
python scripts/run_fixed_size_benchmarks.py --baseline results/fixed_size/<baseline dir>
python scripts/run_fixed_size_benchmarks.py --report-only <dir> [--baseline <dir>]
```

The runner uses the newest `build/*/benchmark/cucascade_fixed_size_benchmarks` unless `--exe` or
`--build-dir` is given, writes `results/fixed_size/<timestamp>[-label]/` (raw JSON, logs, CSV,
`report.md`), refuses to start on a busy machine (`--max-load`, `--allow-busy`), and with
`--baseline` prints before/after columns.

**Memory safety.** The budget for live plus reserved pinned bytes is `--budget-gib` (default
2). The executable reads `MemAvailable` first and refuses a budget above 8 GiB or above a
quarter of `MemAvailable`. Every upstream sits behind a recording adaptor that throws once it
would hold more than the budget plus one slab (a CUDA pool upstream also gets `max_pool_size`);
only one resource exists at a time; cells whose worst-case live blocks do not fit are skipped;
never more threads than CPUs. Validation writes one pattern word per block.

Sections (`--section=` comma list, or `all`):

- `throughput` (Google Benchmark, one benchmark per cell): allocate/return pairs, a random live
  set (1..64 blocks per allocation, seeded trace), producer/consumer (raw blocks released by one
  thread and returned by another), and pairs under a reservation / a full reserve-allocate-
  return-release cycle; threads {1, 2, 4, 8, 16, 20}, blocks per call {1, 8, 64}. Same harness
  as the pinned allocator benchmarks (pinned threads, barrier start, untimed throughput windows,
  random-gap latency sampling, harness floor, machine load per cell). After the timed windows a
  contiguity pass reports the share of multi-block allocations whose blocks are address-adjacent
  and the share that lie in one slab.
- `growth`: the resource starts with one slab; half the threads grow live sets so that it must
  grow repeatedly while the other half allocate and return in a loop. Every call is timed and
  matched against the upstream allocations the adaptor recorded (with the thread that made
  them): stalls of threads that were not growing, the share of each growth the other threads
  spent blocked, and the bystanders' call rate while a growth is in progress.
- `sparsity`: seeded fill / free 50, 75, 90 % / churn traces (1 and 8 threads); at checkpoints
  the slabs held, slabs with no live block, the minimal number of slabs for the live blocks, an
  occupancy histogram, bytes returned upstream automatically and by an explicit release call,
  and contiguity of the allocations made.
- `captest`: which exception type reaches the caller when the adaptor's cap or the upstream
  pool's own limit binds.

## REST Staging Arena Benchmark

`cucascade_staging_arena_benchmarks` (`benchmark_rest_staging_arena.cpp`, built with
`CUCASCADE_BUILD_IO`; no GPU, no cudf) compares the two ways a REST reactor can stage a device
read: the per-worker `staging_arena` (`src/io/rest/staging_arena.hpp`) and one
`fixed_size_host_memory_resource::allocate_multiple_blocks` call per GET. Each benchmark thread
stands for one worker with 64 connections; per iteration it frees the staging of its oldest GET
and takes staging for a new one. `blocks` is the GET size in blocks (4 and 16), `memory` the
regime: 0 = capacity twice the demand, 1 = half the demand, 2 = another consumer holds
everything. `failed` (direct) is the share of calls that got no staging; `short` and `granted`
(arena) are the share of leases smaller than asked and the mean blocks per lease. The blocks
are untouched malloc memory, so only the allocators' own work is measured. With several
threads, read the CPU column: it is the cost of one call on its thread.

```bash
./build/release/benchmark/cucascade_staging_arena_benchmarks
./build/release/benchmark/cucascade_staging_arena_benchmarks --benchmark_filter='memory:2'
```

### TPC-H scans from S3 into GPU memory

`cucascade_tpch_s3_scan_benchmark` (built with `CUCASCADE_BUILD_IO`; source
`tpch_s3_scan_benchmark.cpp`) reads the columns TPC-H queries need from parquet files in S3
into GPU memory through the REST drivers and their device planners (io_uring, kTLS, pinned
staging, batched host-to-device copies), and decodes them with cuDF's hybrid scan reader.
The columns of each query are hardcoded (the union over its scans, per table). A query's
tables are cut into tasks of about `--batch_size` decoded bytes (whole row groups, estimated
from the footers, across files when needed); all tasks go to one queue. Per GPU, `--n_threads`
task threads (CUDA stream each, pinned to CPUs that do not serve the NIC's queue IRQs) share
`--readers_per_gpu` drivers. Each task allocates one device buffer for its column chunks,
calls `device_readv_async` per file, waits, runs `materialize_all_columns` and syncs; the read
and decode times are taken around that.

The dataset profile (`--profile`, JSON plus a `.footers` sidecar) caches the file list and
the footers; it is built from the bucket on first use. Credentials come from `AWS_*` or
`aws configure export-credentials` (the instance role). `--mode io` skips the decode, `--mode
host` reads into host memory through the drivers alone. Every run prints, and with `--json`
appends, throughput (whole run, steady 10-90 %, best second, NIC), GET counts, sizes, latency
and concurrency, staging leased per driver, CPU use on the IRQ and other CPUs, and ENA
allowance counters. `--help` lists the knobs.

```bash
./build/release/benchmark/cucascade_tpch_s3_scan_benchmark \
  --dataset s3://<bucket>/datasets/tpch_sf3000_regenerated --profile sf3000.json \
  --queries 1,5,6,7,18,21 --n_gpu 2 --n_threads 24 --readers_per_gpu 8 \
  --connection_per_driver 256 --h2d_chunk 4MiB --staging_slots 128 --thread_pin set \
  --min_mtu 8000 --receive_buffer 1MiB --so_rcvbuf 256KiB
```

`tpch_s3_configs/` holds the configurations and host settings of the recorded experiments
(scripts per experiment, the NIC queue layouts, a settings check).

`scripts/tpch_s3_sweep.py run` interleaves configurations (S3 is faster on data it served
recently, so configurations are compared round-robin) and `summary` tabulates the JSON lines.

### Spilling GPU tables to S3

`cucascade_tpch_s3_spill_benchmark` (source `tpch_s3_spill_benchmark.cpp`, sharing
`tpch_s3_common.hpp` with the scan) fills each GPU with decoded TPC-H tables (the scan's tasks,
until `--fill_fraction` of the GPU space), converts them with cuCascade's GPU -> HOST converter
(uncompressed column buffers in pinned 1 MiB blocks) and writes them to S3: for each
`--writer_threads` x `--put_sizes` pair, per GPU that many threads, each with a `rest_writer` of
`--write_connections` connections, put the host tables as objects of the PUT size, the body
pointing at the host blocks. Writes go over plain HTTP by default (`--write_endpoint`) under
`s3://<dataset bucket>/spill_bench/` (`--spill_uri`), with a hashed key prefix; everything written
is deleted at the end (`--cleanup 0` keeps it). Each run reports the PUT throughput, the NIC's
transmit rate (whole run, steady, best second), every thread's rate, PUT latency, retries and
503s, CPU use and TCP retransmissions.

```bash
./build/release/benchmark/cucascade_tpch_s3_spill_benchmark --profile sf3000.json --queries 1 \
  --n_gpu 2 --n_threads 8 --fill_fraction 0.6 --put_sizes 1,2,4,8,16 --writer_threads 4,8 \
  --write_connections 64 --json spill.jsonl
```

## Adding New Benchmarks

To add new benchmarks:

1. Create a new benchmark function following the Google Benchmark API:
   ```cpp
   static void BM_YourBenchmark(benchmark::State& state) {
     // Setup code
     for (auto _ : state) {
       // Code to benchmark
     }
     // Optional: Report custom metrics
     state.SetBytesProcessed(...);
   }
   ```

2. Register the benchmark:
   ```cpp
   BENCHMARK(BM_YourBenchmark)->Args({param1, param2})->Unit(benchmark::kMillisecond);
   ```

3. Add the source file to `BENCHMARK_SOURCES` in `CMakeLists.txt` if creating a new file

## Considerations
The HOST memory space configuration (`host_memory_space_config` in `include/cucascade/memory/config.hpp`) influences the results.
Its `block_size` determines the size of the individual transfers performed.
Its `pool_size` and `initial_number_pools` result in a certain amount of pinned host memory being available without needing to perform additional allocations.
If a benchmark transfers more data than that, performance will drop sharply.
The defaults are defined in `config.hpp`; the representation and disk converter benchmarks raise `initial_number_pools` to pre-allocate more pinned memory, but the largest disk converter cases still exceed it.
