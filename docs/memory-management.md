# Memory Management

A deep dive into cuCascade's three-tier memory system, reservation model, and tier-specific allocators.

## Table of Contents

- [Overview](#overview)
- [Memory Tiers](#memory-tiers)
- [Memory Spaces](#memory-spaces)
- [Reservation System](#reservation-system)
  - [Requesting Reservations](#requesting-reservations)
  - [Reserved Arenas](#reserved-arenas)
  - [Reservation Limit Policies](#reservation-limit-policies)
  - [Reservation Lifecycle](#reservation-lifecycle)
- [GPU Memory Management](#gpu-memory-management)
  - [Per-Stream vs Per-Thread Tracking](#per-stream-vs-per-thread-tracking)
  - [Allocation Flow](#allocation-flow)
  - [OOM Handling](#oom-handling)
- [Host Memory Management](#host-memory-management)
  - [Block-Based Allocation](#block-based-allocation)
  - [Pool Expansion](#pool-expansion)
  - [Multi-Block Allocations](#multi-block-allocations)
- [Pinned Host Pool](#pinned-host-pool)
  - [Backing and Configuration](#backing-and-configuration)
  - [Device Access](#device-access)
  - [Byte Limit](#byte-limit)
  - [Retention](#retention)
  - [Allocation Rules](#allocation-rules)
  - [Stream-Ordering and Host-Access Contract](#stream-ordering-and-host-access-contract)
  - [Errors](#errors)
  - [Lifetime](#lifetime)
  - [Concurrency and Placement Checks](#concurrency-and-placement-checks)
  - [Guarantees](#guarantees)
  - [Use as cudf's Pinned Provider](#use-as-cudfs-pinned-provider)
  - [Benchmark](#benchmark)
- [Host Reservation Ledger](#host-reservation-ledger)
  - [What a Reservation Promises](#what-a-reservation-promises)
  - [The Counter](#the-counter)
  - [Reserving](#reserving)
  - [Charging and Crediting](#charging-and-crediting)
  - [Notification](#notification)
- [Pinned Host Slab](#pinned-host-slab)
  - [Slab Configuration and Handle Semantics](#slab-configuration-and-handle-semantics)
  - [Blocks, Owners, and Placement](#blocks-owners-and-placement)
  - [Pool Budget and Private Stream](#pool-budget-and-private-stream)
  - [Slab Errors and Exception Guarantees](#slab-errors-and-exception-guarantees)
- [Disk Memory Management](#disk-memory-management)
- [Downgrade and Upgrade Triggers](#downgrade-and-upgrade-triggers)
- [Notification System](#notification-system)
- [Stream Pool](#stream-pool)
- [Key Source Files](#key-source-files)

---

## Overview

The memory module is the foundation of cuCascade. It manages a three-tier memory hierarchy (GPU, HOST, DISK) using **reservation-based allocation** -- callers must reserve memory before allocating, preventing oversubscription and enabling predictable memory management under pressure.

The key abstraction is the `memory_space`, which represents a single memory location (one GPU device, one NUMA host node, or one disk mount). Each memory space has its own allocator, reservation tracking, and downgrade thresholds.

## Memory Tiers

```
┌─────────────────┐
│   GPU (Tier 0)  │  Fastest, smallest capacity
│   Device VRAM   │  reservation_aware_resource_adaptor
├─────────────────┤
│  HOST (Tier 1)  │  Medium speed, medium capacity
│  Pinned CPU RAM │  fixed_size_host_memory_resource
├─────────────────┤
│  DISK (Tier 2)  │  Slowest, largest capacity
│   NVMe / SSD    │  disk_access_limiter
└─────────────────┘
```

| Property | GPU | HOST | DISK |
|----------|-----|------|------|
| `Tier` enum value | `GPU` (0) | `HOST` (1) | `DISK` (2) |
| Backing store | Device VRAM | NUMA-pinned CPU RAM | Filesystem |
| Typical capacity | 8-80 GB | 64-512 GB | 1+ TB |
| Allocator type | `reservation_aware_resource_adaptor` | `fixed_size_host_memory_resource` | `disk_access_limiter` |
| Default allocation | RMM `cuda_async_memory_resource` | NUMA-pinned blocks (1 MB each) | Reservation tracking only |
| Per-stream tracking | Yes | No | No |
| Growable reservations | Yes | Yes | No |
| Upstream resource | RMM async pool | `numa_region_pinned_host_memory_resource` | `null_device_memory_resource` |

Each tier is identified by a `memory_space_id` combining `(Tier, device_id)`. For example:
- `(GPU, 0)` -- first GPU
- `(HOST, 1)` -- host memory on NUMA node 1
- `(DISK, 0)` -- first disk mount

## Memory Spaces

A `memory_space` (defined in `include/cucascade/memory/memory_space.hpp`) is a non-copyable, non-movable container for a single memory location. It is constructed from a tier-specific config struct:

```cpp
// Created internally by memory_reservation_manager
memory_space gpu_space(gpu_memory_space_config{
    .device_id = 0,
    .reservation_limit_fraction = 0.85,
    .downgrade_trigger_fraction = 0.85,
    .downgrade_stop_fraction = 0.65,
    .memory_capacity = 8ULL << 30,  // 8 GB
    .per_stream_reservation = true
});
```

Each memory space holds:

- **Default allocator** (`cuda::mr::any_resource<cuda::mr::device_accessible>`) -- the underlying memory resource
- **Reservation allocator** (variant of GPU/HOST/DISK types) -- wraps the default allocator with reservation tracking
- **Stream pool** (`rmm::cuda_stream_pool`, GPU spaces only) -- pre-allocated CUDA streams for async operations
- **io context** (`shared_ptr<io::ioctx>`, DISK spaces only) -- reads and writes the tier's files
- **Notification channel** (`shared_ptr<notification_channel>`) -- signals when reservations are freed
- **Thresholds** -- capacity, reservation limit, downgrade trigger, downgrade stop

Key methods:

| Method | Description |
|--------|-------------|
| `make_reservation(size)` | Reserve `size` bytes, blocking until a reservation in this space is released; returns `nullptr` on shutdown, or a possibly smaller `make_reservation_upto(size)` result when no reservations remain to wait for |
| `make_reservation_or_null(size)` | Create reservation or return null if unavailable |
| `make_reservation_upto(size)` | Create reservation for as much as available (up to `size`) |
| `acquire_stream()` | Get a CUDA stream from the pool (GPU only; throws otherwise) |
| `get_io_context()` / `set_io_context(ctx)` | The DISK space's io context (null until set or adopted) / replace it (DISK only; throws otherwise) |
| `should_downgrade_memory()` | True if the bytes in use (`capacity - get_available_memory()`) are at least the downgrade trigger threshold |
| `should_stop_downgrading_memory()` | True if the bytes in use are at most the downgrade stop threshold |
| `get_available_memory()` | Remaining allocatable memory |

---

## Reservation System

### Requesting Reservations

`memory_reservation_manager::request_reservation()` selects a target memory space using the **Strategy pattern** (reservations can also be made directly on a `memory_space`):

```cpp
auto manager = memory_reservation_manager(configs);

// Strategy 1: Any GPU
auto res = manager.request_reservation(any_memory_space_in_tier(Tier::GPU), 1ULL << 30);

// Strategy 2: Specific NUMA node
auto res = manager.request_reservation(specific_memory_space(Tier::HOST, 0), 2ULL << 30);

// Strategy 3: Try GPU first, fall back to HOST
auto res = manager.request_reservation(
    any_memory_space_in_tiers({Tier::GPU, Tier::HOST}), 512ULL << 20);
```

Most strategies probe every candidate with the non-blocking `make_reservation_or_null()` first. If none can reserve right away, or if the strategy is strongly ordered (`specific_memory_space`, `any_memory_space_in_tier_with_preference`), the manager calls the blocking `memory_space::make_reservation()` on the first candidate (later candidates are reached only if an earlier one is shut down). It waits on that space's `notification_channel` until a reservation in the same space is released; a reservation released in a different memory space does not wake it.

`request_reservation()` returns `nullptr` when the strategy yields no candidate (an unknown `specific_memory_space` id, a tier without memory spaces, or the `any_memory_space_to_downgrade` and `any_memory_space_to_upgrade` stubs, which return no candidates) or when every candidate shuts down before it can satisfy the request.

### Reserved Arenas

Each tier has its own `reserved_arena` subclass:

| Arena Type | Tier | Key Feature |
|-----------|------|-------------|
| `device_reserved_arena` | GPU | `atomic_bounded_counter` for per-stream allocation tracking |
| `chunked_reserved_area` | HOST | UUID-based identity, maps to block allocations |
| `disk_reserved_arena` | DISK | Mount path for file-based storage, no grow/shrink |

### Reservation Limit Policies

When an allocation within a stream exceeds its reservation, a `reservation_limit_policy` decides what happens:

```cpp
// Default (make_default_reservation_limit_policy()): allow over-reservation silently
auto policy = std::make_unique<ignore_reservation_limit_policy>();

// Strict limits: throw on over-reservation
auto policy = std::make_unique<fail_reservation_limit_policy>();

// Auto-grow: grow the reservation by the shortfall times padding_factor
auto policy = std::make_unique<increase_reservation_limit_policy>(
    1.25,   // padding_factor
    false   // allow_beyond_limit (currently ignored: growth is always bounded by the reservation limit)
);
```

### Reservation Lifecycle

```
1. REQUEST    manager.request_reservation(strategy, size)
                 └─> strategy selects memory_space
                 └─> memory_space creates reserved_arena
                 └─> returns unique_ptr<reservation>

2. USE        Allocate memory within the reservation's memory space
                 └─> allocator checks reservation limits
                 └─> policy handles over-reservation

3. RELEASE    reservation goes out of scope (RAII)
                 └─> arena destructor frees reserved bytes
                 └─> notification_channel signals waiters
                 └─> blocked memory_space::make_reservation() calls retry
```

---

## GPU Memory Management

**File**: `include/cucascade/memory/reservation_aware_resource_adaptor.hpp`

The `reservation_aware_resource_adaptor` wraps an upstream `rmm::device_async_resource_ref` (by default an `rmm::mr::cuda_async_memory_resource`) and adds:

1. **Global allocation tracking** -- total allocated bytes across all streams
2. **Per-stream reservation enforcement** -- each stream has its own reservation and policy
3. **Memory limit enforcement** -- hard cap on total allocations
4. **OOM handling** -- pluggable retry policies
5. **Pool identity** -- nullable borrowed access to the CUDA pool known to back the upstream resource

### CUDA Pool Peer Access

`reservation_aware_resource_adaptor::pool_handle()` returns the adaptor's borrowed pool handle, or
`nullptr` when the upstream pool cannot be discovered. The adaptor does not own or reconfigure
that pool. An explicitly supplied constructor handle must identify the pool that actually backs
upstream allocations before callers use it as access evidence.

`grant_pool_peer_access(pool, owner_device, accessing_device)` configures one pool for one
accessing GPU and reports whether access was granted, unsupported, rejected by bidirectional byte
verification, or failed in the CUDA runtime. The pool must be live, the device IDs must be valid and
visible, and `owner_device` must identify the pool's allocation device. For distinct devices this
is not checked, because CUDA exposes no query for a pool's owning device: a wrong `owner_device`
verifies one device pair and grants access for another. A successful permission
persists until changed through CUDA or the pool is destroyed. It does not promise bandwidth or
prove the route of a later copy. A failed grant leaves existing pool permissions unchanged; any
revocation must be coordinated by the application with other users of that pool. CUDA errors take
precedence over non-error rejections when the two directional probes disagree. Verified peer
results are cached process-wide. `grant_pool_peer_access()` and
the deprecated `disable_peer_access_where_broken()` retry cached CUDA errors;
`probe_peer_dma_works()` and `peer_access_verified()` report false without retrying. The GPU-to-GPU
converter uses the directional probe and host-stages while an error is cached.

`peer_access_verified(owner_device, accessing_device)` exposes the same bidirectional verification
rule without granting access. It returns true for a same-device request or when both directional
probes pass. Applications can use it to gate their own ordinary peer-access setup. A single
`probe_peer_dma_works(src_device, dst_device)` result is directional: the copy is issued on
`dst_device`, verifying that it can pull bytes from `src_device`, not the reverse direction.

Verification copies 64 bytes in each direction between two private memory pools that are granted
to each other and compares the bytes. Pool grants, not ordinary peer access
(`cudaDeviceEnablePeerAccess`), select the copy route for pool allocations, so the result applies to
pools created with the allocation properties of the pool owned by
`rmm::mr::cuda_async_memory_resource` (pinned device memory, no export handle). Pools with other
properties, including managed-memory pools such as the one owned by
`rmm::mr::cuda_async_managed_memory_resource`, are not verified separately. The probe owns every pool, stream, and allocation it uses:
it leaves ordinary peer access and all caller-visible pool permissions unchanged and waits only for
its own stream. The first request that needs verification checks every ordered pair of visible
devices, a few milliseconds per pair, under a process-wide lock. When verification fails,
GPU-to-GPU conversions stage through pinned host memory instead of copying directly.

cuCascade never enables or disables ordinary peer access. Copies of memory that does not come from a
pool, such as `cudaMalloc` allocations, follow the application's own `cudaDeviceEnablePeerAccess`
setting; while it is disabled the CUDA driver uses an indirect route that is correct but may be
slower. An application may enable ordinary peer access itself, but neither the directional probe
nor `peer_access_verified()` separately verifies that non-pool route.

`enable_pool_peer_access_for_all_visible_devices()` is deprecated. It visits every visible peer for
both the supplied pool and the owner's currently selected pool, writes one stderr line per grant
that fails with a CUDA error, and discards other outcomes. Replace it with explicit
`grant_pool_peer_access()` calls for each required pool and accessing device, and check each
returned `pool_peer_access_result`. Only the pools explicitly passed to `grant_pool_peer_access()`
are configured.

`disable_peer_access_where_broken()` is deprecated. Despite its name, it changes neither ordinary
peer access nor caller pool permissions; it reports how many directions failed byte verification, or
-1 when verification could not run, and retries cached CUDA errors. Use `peer_access_verified()` for
a boolean verification check; that query does not count failed directions or retry cached CUDA
errors. Applications must coordinate any access revocation with other users and perform it through
CUDA.

### Per-Stream vs Per-Thread Tracking

The adaptor supports two tracking modes via `AllocationTrackingScope`:

| Mode | Class | Use Case |
|------|-------|----------|
| `PER_STREAM` | `stream_ordered_allocation_tracker` | Default. Tracks via `unordered_map<cudaStream_t, state>`. Thread-safe with mutex. |
| `PER_THREAD` | `ptds_allocation_tracker` | Uses `thread_local` storage. No lock needed. For per-thread-default-stream (PTDS) workflows. |

Each tracked stream has a `stream_ordered_tracker_state` containing:
- A `device_reserved_arena` for the stream's reservation
- A `reservation_limit_policy` for handling over-reservation
- An `oom_handling_policy` for handling allocation failures

### Memory That Outlives Its Work

A key (a stream, or a thread) holds one reservation, and `attach_reservation_to_tracker` refuses a
key that already has one. Memory allocated by a piece of work is therefore charged to that work's
reservation, and memory freed there is credited to it, whoever allocated it. For memory that
outlives the work that allocates it, such as a hash table kept for later work, that gives the wrong
answers: the work's peak includes the kept memory, and a later free inside other work is credited
to a reservation that never held the bytes, so the total stays too high until that work ends.

`override_reservation` charges a key to another reservation, or to none, for the life of the
object it returns. The reservation the key had is set aside untouched and put back afterwards.

```cpp
// Allocate under a reservation of its own; the surrounding reservation does not see it.
{
  auto charged = adaptor->override_reservation(stream, std::move(reservation));
  kept = build_kept_state(stream);
}
// Free with no reservation: the bytes leave the total at once and are credited to nobody.
{
  auto uncharged = adaptor->override_reservation(stream, nullptr);
  kept.reset();
}
```

When the first override ends, the unused part of its reservation is released; the memory still
allocated stays counted in the total and is held by no reservation. Overrides of one key nest and
must be destroyed in reverse order, on the thread that created them.

An override may name its own limit and OOM policies. One left out falls back to the resource's
default (`set_default_policy` for the limit policy), and an OOM policy also applies to an override
with no reservation. Resetting the key while it is overridden drops the overriding reservation
only, and the one set aside is still put back; ending an override does not allocate host memory.
A reservation can be attached under an override that has none; it is released when that override
ends.
Under per-stream tracking, an allocation another thread has in flight on the stream when the
override ends finishes against the overriding reservation, which lives until it returns.

### Allocation Flow

```mermaid
flowchart TD
    A[do_allocate called] --> B{Stream tracked?}
    B -->|No| K
    B -->|Yes| D[Get tracker_state for stream]
    D --> E{Allocation within reservation?}
    E -->|Yes| F[Track bytes in arena counter]
    E -->|No| G[Call reservation_limit_policy]
    G --> H{Policy action}
    H -->|Fail| I[Throw out_of_memory]
    H -->|Ignore| F
    H -->|Increase| J[Grow by shortfall x padding_factor, else by shortfall]
    J -->|Grown| F
    J -->|Cannot grow| I
    F --> K[Allocate from upstream RMM resource]
    K --> L{Success?}
    L -->|Yes| M[Update global counters, return ptr]
    L -->|No| N[Call oom_handling_policy]
    N --> O{Retry?}
    O -->|Yes| K
    O -->|No| I
```

### OOM Handling

The `oom_handling_policy` interface provides a hook for custom recovery:

```cpp
class oom_handling_policy {
 public:
    using RetryFunc = std::function<void*(std::size_t, ::cuda::stream_ref)>;

    // Non-virtual; forwards to do_handle_oom()
    void* handle_oom(std::size_t bytes, ::cuda::stream_ref stream,
                     std::exception_ptr eptr, RetryFunc retry_function);

    virtual std::string get_policy_name() const noexcept = 0;

 protected:
    virtual void* do_handle_oom(std::size_t bytes, ::cuda::stream_ref stream,
                                std::exception_ptr eptr, RetryFunc retry_function) = 0;
};
```

Custom policies override `do_handle_oom()` and `get_policy_name()`. The default `throw_on_oom_policy` simply rethrows the exception. Custom policies could spill data to a lower tier and retry.

cuCascade also provides a custom exception `cucascade_out_of_memory` (extending `rmm::out_of_memory`) that includes `requested_bytes` and `global_usage` for diagnostics.

---

## Host Memory Management

**File**: `include/cucascade/memory/fixed_size_host_memory_resource.hpp`

The `fixed_size_host_memory_resource` manages pinned host memory using fixed-size blocks. This design avoids fragmentation and enables predictable allocation patterns.

### Block-Based Allocation

- All allocations are in fixed-size blocks (default: **1 MB**)
- Blocks are pre-allocated in pools from a NUMA-pinned upstream allocator
- A free list tracks available blocks
- All allocations go through `allocate_multiple_blocks()`, which returns a RAII `multiple_blocks_allocation`; the plain `allocate()` throws `rmm::logic_error`

```
Pool 0: [block][block][block]...[block]  (128 blocks = 128 MB)
Pool 1: [block][block][block]...[block]  (128 blocks = 128 MB)
Pool 2: [block][block][block]...[block]  (128 blocks = 128 MB)
Pool 3: [block][block][block]...[block]  (128 blocks = 128 MB)
         └── Free list ──────────────────────────────────────┘
```

Default configuration:
- `block_size`: 1 MB (`1 << 20`)
- `pool_size`: 128 blocks per pool
- `initial_number_pools`: 4 (512 MB initial)

### Pool Expansion

When the free list is empty:
1. A new pool of `pool_size` blocks is allocated from the upstream NUMA-pinned resource
2. Blocks are added to the free list
3. The pool pointer is tracked for cleanup

### Multi-Block Allocations

For data larger than one block, `allocate_multiple_blocks()` returns a RAII `multiple_blocks_allocation`:

```cpp
// Allocate 10 MB (10 blocks of 1 MB each)
auto alloc = host_mr.allocate_multiple_blocks(10ULL << 20, reservation_ptr);

// Access blocks
for (size_t i = 0; i < alloc->size(); i++) {
    std::span<std::byte> block = alloc->at(i);
    // block.size() == 1 MB
}
// Blocks auto-returned to free list on destruction
```

---

## Pinned Host Pool

**File**: `include/cucascade/memory/pinned_host_pool_memory_resource.hpp`

`pinned_host_pool_memory_resource` is a pinned, stream-ordered host memory resource that serves contiguous allocations up to a configured byte limit. It is built to be installed as cudf's pinned host memory provider. It is part of the cudf-free core and is not yet used by `memory_space`.

### Backing and Configuration

The memory comes from one CUDA HostNuma memory pool (`cudaMemPool_t`) that the resource creates and owns directly through the CUDA runtime. The CUDA driver manages page placement and reuse. The host may access the pool directly, and GPU access is configured by `accessing_devices`. The options in [Retention](#retention) control how much freed memory the pool keeps.

| Constructor parameter | Type | Rule |
|---|---|---|
| `numa_node` | `int` | 0 or more. Machines without NUMA use node 0. Unlike `numa_region_pinned_host_memory_resource` and `host_memory_space_config::numa_id`, -1 ("any node") is rejected. |
| `max_pool_bytes` | `std::size_t` | Not 0. Limits the bytes allocated at once and sets the CUDA pool size (see [Byte Limit](#byte-limit)). |
| `options` | `pinned_host_pool_options` | Optional; defaults to `{}`. See [Device Access](#device-access) and [Retention](#retention). |

`numa_node` and `max_pool_bytes` are required, so a pool cannot be created with a node or limit chosen by default. `pinned_host_pool_memory_resource::pool_alignment` (256) is the alignment of every returned pointer and the largest alignment a caller may request.

`pinned_host_pool_memory_resource` is a copyable handle that inherits `cuda::mr::shared_resource` over `detail::pinned_host_pool_memory_resource_impl`. Copies share one pool and compare equal; handles over different pools compare unequal; the pool is destroyed with the last handle. It declares the `cuda::mr::device_accessible` and `cuda::mr::host_accessible` properties, so it converts to `cuda::mr::any_resource` and `rmm::host_device_async_resource_ref`. Allocation, deallocation, `trim_to` and the counters are safe to call from many threads at once, on one handle or across copies. As with `std::shared_ptr`, one handle object must not be assigned to while another thread uses it.

```cpp
using namespace cucascade::memory;

pinned_host_pool_memory_resource pool{/*numa_node=*/0, /*max_pool_bytes=*/4ull << 30};
void* p = pool.allocate(stream, 1 << 20, 256);  // stream-ordered on `stream`
pool.deallocate(stream, p, 1 << 20, 256);

// Only GPUs 2 and 3 may access this pool's memory.
pinned_host_pool_memory_resource narrow{0, 1ull << 30, {.accessing_devices = {2, 3}}};
```

### Device Access

- `pinned_host_pool_options::accessing_devices` is a `std::vector<int>`. Each id must be in `[0, cudaGetDeviceCount())`. An empty list (the default) means every visible GPU.
- Construction gives each device in `accessing_devices` read-write access to the pool and revokes access from every other visible GPU that has it.
- `accessing_devices()` returns the resolved list: sorted, without duplicates, and every visible device when the option was empty.
- `is_accessible_from(device)` reads the access flag CUDA reports for `device`. An id outside `[0, cudaGetDeviceCount())` throws `cucascade::logic_error`.
- The private stream used for pre-growth, `allocate_sync` and `deallocate_sync` is created on the lowest id in `accessing_devices()`. Pre-growth and the synchronous calls use that stream's context temporarily, so they do not require a context on device 0 when it is not in `accessing_devices()` (see [Allocation Rules](#allocation-rules)).
- Streams on unlisted devices are not checked per call. A kernel touching the memory from an unlisted GPU is a caller bug; expect a CUDA error that ends CUDA for the whole process (typically `cudaErrorIllegalAddress` at the next synchronization). Copies with `cudaMemcpyAsync` are unaffected by the list. This describes observed behavior and is not promised.

### Byte Limit

`allocated_bytes()` is the sum of the sizes of the live allocations: it rises when `allocate` or `allocate_sync` succeeds and falls when `deallocate` enqueues the free or `deallocate_sync` finishes waiting for the private stream, using the `bytes` the caller passes. If a free fails in CUDA, the allocation stays live in the pool and `allocated_bytes()` keeps counting it. After validating alignment, `allocate` and `allocate_sync` throw `rmm::out_of_memory` before calling CUDA if the request would raise `allocated_bytes()` above `max_pool_bytes`, so `allocated_bytes()` never exceeds it and `max_pool_bytes() - allocated_bytes()` cannot wrap.

The resource also passes `max_pool_bytes` to CUDA as the pool's maximum size. The driver has been observed to round the size up when growing the pool (32 MiB steps), so `reserved_bytes()` may exceed the configured value; the counter is what enforces the exact limit. With CUDA's default reuse policies enabled, the driver reuses queued frees across streams by inserting stream dependencies, though a request within the limit can still throw `rmm::out_of_memory` from CUDA (for example under fragmentation or host memory exhaustion).

### Retention

Two options and one method decide how much memory the pool holds from the operating system while it is idle:

| Control | Default | Rule |
|---|---|---|
| `pinned_host_pool_options::release_threshold` | `SIZE_MAX` | The reserved bytes (in use plus idle) the pool holds onto before trying to release memory. When total reserved memory exceeds this threshold and a stream, event or device is synchronized, the driver tries to return idle backing memory to the operating system. 0 is legal: each synchronization then tries to release all idle memory. |
| `pinned_host_pool_options::initial_pool_bytes` | 0 | Bytes reserved at construction, so the first allocations do not pay the driver's page-faulting cost. Must be at most `max_pool_bytes` and at most `release_threshold`; because the driver rounds backing reservations up to whole growth steps, keeping the pre-grown memory across later synchronizations requires leaving `release_threshold` at `SIZE_MAX` or choosing a threshold that covers the driver's growth step. |

`trim_to(bytes)` returns idle memory to the operating system while keeping at least `bytes` reserved, and does nothing when the pool reserves no more than `bytes`.

- With the defaults, freed memory stays reserved for reuse until `trim_to` is called or the pool is destroyed with no allocations outstanding.
- Construction validates both options before any CUDA call. The CUDA pool starts empty; when `initial_pool_bytes` is set, the constructor allocates that many bytes on the private stream, frees them and synchronizes the stream. The pre-grow does not count toward `allocated_bytes()`. The driver rounds backing reservations up to whole growth steps (a 16 MiB request has been observed to reserve 32 MiB), so `reserved_bytes()` is at least `initial_pool_bytes` afterwards and `used_bytes()` is 0. The configured `release_threshold` takes effect only after the pre-grow, so the pre-grow's own synchronization never releases it. Because `initial_pool_bytes <= release_threshold` checks the unrounded request, it alone is not enough when rounding pushes `reserved_bytes()` above `release_threshold` (observed: with both options at 1 MiB, the driver reserves 32 MiB and a later synchronization drops `reserved_bytes()` to 0); keeping the pre-grown memory across later synchronizations requires leaving `release_threshold` at `SIZE_MAX` or choosing a threshold that covers the driver's growth step.
- Releasing is best effort: CUDA guarantees only that `trim_to(bytes)` keeps at least `bytes`, not that it reaches `bytes` or that a synchronization reaches `release_threshold`. The driver releases memory only in whole growth steps that hold no live allocation, so the pool may still hold more, even with nothing allocated. Memory freed on a stream counts as idle only once the freeing stream has been synchronized.

```cpp
pinned_host_pool_memory_resource pool{
  /*numa_node=*/0, /*max_pool_bytes=*/4ull << 30, {.initial_pool_bytes = 1ull << 30}};
// ... later, once the freeing stream has been synchronized:
pool.trim_to(0);  // return the idle memory the driver can release
```

### Allocation Rules

- `allocate(stream, bytes, alignment)` and `deallocate(stream, ptr, bytes, alignment)` run on the caller's stream.
- `allocate_sync(bytes, alignment)` and `deallocate_sync(ptr, bytes, alignment)` run on a private non-blocking stream and synchronize it before returning. They push the private stream's context for the call and pop it afterwards, so the calling thread's current device and context, or its lack of one, are left as they were.
- `alignment` must be a power of two from 1 to `pool_alignment` (256). Allocation throws `cucascade::logic_error` for invalid alignment. Returned pointers are at least 256-byte aligned.
- With valid alignment, allocating 0 bytes returns `nullptr` and deallocating `nullptr` or 0 bytes is a no-op. Both shortcuts skip the pool operation.
- `deallocate` and `deallocate_sync` are `noexcept`. An invalid alignment there is a debug assertion and is otherwise ignored.
- `allocate` and `deallocate` use the CUDA runtime on the calling thread. On a thread with no current CUDA context, such a call that reaches CUDA makes the primary context of the thread's current device current (device 0 unless the thread called `cudaSetDevice`), as `cudaHostAlloc` does. This includes calls on the legacy default stream (`cudaStream_t{}`) and `cudaStreamPerThread`.
- `reserved_bytes()` (memory held from the operating system, in use or idle) and `used_bytes()` (memory handed to callers) read the pool's attributes. Synchronize the relevant streams before reading them to measure the pool after queued work completes. The driver may reserve more than an allocation asks for. `allocated_bytes()` (see [Byte Limit](#byte-limit)) needs no synchronization. `max_pool_bytes()` returns the configured limit.

### Stream-Ordering and Host-Access Contract

`allocate` and `deallocate` follow CUDA stream ordering without adding synchronization. CUDA may insert stream dependencies when reusing memory.

- After `allocate(stream, ...)`, GPU work on `stream` may use the memory at once. Before the host touches the memory, synchronize `stream` or wait for an event recorded on `stream` after enqueuing the allocation.
- `allocate_sync` returns memory the host can use immediately.
- Before calling `deallocate_sync`, wait for the allocation and all GPU and host uses of the pointer to complete.
- A stream-ordered call may be paired with a synchronous call, in either order, when the rules above hold.
- Memory may be allocated on stream S, used on stream T and freed on stream U. The caller orders T's use after the allocation on S and the free on U after the allocation and every use, for example with events.

### Errors

| Where | Condition | Throws |
|---|---|---|
| Construction | Negative `numa_node`, zero `max_pool_bytes`, `initial_pool_bytes` above `max_pool_bytes` or `release_threshold`, or a negative device id in `accessing_devices` (checked before any CUDA call) | `cucascade::logic_error` |
| Construction | A device id in `accessing_devices` at least `cudaGetDeviceCount()` (checked before the pool is created) | `cucascade::logic_error` |
| Construction | CUDA initialization failure (for example no visible GPU), no HostNuma pool support, nonexistent NUMA node, or failure configuring retention or device access, looking up driver functions, retaining the primary context, creating the private stream, pre-growing the pool, or restoring the thread's previous context | `cucascade::cuda_error` identifying the failed step |
| `allocate`, `allocate_sync` | Invalid alignment | `cucascade::logic_error` |
| `allocate`, `allocate_sync` | Request that would raise `allocated_bytes()` above `max_pool_bytes` (checked before the driver call) | `rmm::out_of_memory` |
| `allocate`, `allocate_sync` | CUDA status `cudaErrorMemoryAllocation` (the byte limit or host memory is exhausted) | `rmm::out_of_memory` |
| `allocate`, `allocate_sync` | Any other CUDA failure, including a failure to switch to or restore from the private stream's context in `allocate_sync` | `rmm::bad_alloc` |
| `is_accessible_from` | Device id outside `[0, cudaGetDeviceCount())` | `cucascade::logic_error` |
| `reserved_bytes`, `used_bytes`, `is_accessible_from` | CUDA query failure | `cucascade::cuda_error` |
| `trim_to` | CUDA failure | `cucascade::cuda_error` |
| `deallocate`, `deallocate_sync` | CUDA fails to enqueue the free, to switch to or restore from the private stream's context, or to synchronize the private stream | No exception. cuCascade logs an error through the log sink and asserts in debug builds. When the free itself does not complete, `allocated_bytes()` is unchanged so the still-live allocation stays counted; if restoring the context fails after the free completes, `allocated_bytes()` has already dropped and the calling thread's context is not restored. |

The exception type is chosen from the CUDA status code, never from the message. No CCCL or RMM-internal exception type such as `rmm::cuda_error` reaches callers. An out-of-memory error leaves the pool usable for later requests. Missing HostNuma support and a nonexistent node are not told apart by type, and there is no fallback to another allocator.

### Lifetime

- Submit a free for every allocation before destroying the last handle. Frees may still be queued on a stream. CUDA defers reclaiming the pool until all outstanding allocations have been freed.
- An allocation still outstanding when the last handle is destroyed can no longer be freed through the resource, so the pool's memory stays held by the process until it exits.
- Creating the private stream initializes the primary context of its device (the lowest id in `accessing_devices()`). Each pool retains that context until the last handle is destroyed. The context stays alive afterwards only if something else, such as the CUDA runtime, still retains it.
- Before calling `cudaDeviceReset` on the private stream's device, free every pool allocation, wait for all queued frees to complete, and destroy all handles to the pool. Even an unused pool destroys its private stream when the last handle goes away. Passing a stream invalidated by reset to `cuStreamDestroy` is undefined behavior. A pool built after reset retains a fresh context.
- Do not keep handles in static storage, and do not destroy a handle after the CUDA runtime has shut down.

### Concurrency and Placement Checks

The `[pinned_host_pool]` tests in `test/memory/test_pinned_host_pool_memory_resource.cpp` check thread safety and NUMA placement through the public API only:

- **Concurrency:** several threads, each with its own copy of the handle, run a fixed number of mixed-size allocations on their own stream, on one stream shared by all threads, and through `allocate_sync`. Allocations stay live across iterations. The test checks for overlapping address ranges before accessing each allocation, checks data integrity with a host -> device -> host trip, and verifies that caller-accounted `allocated_bytes()` stays between each worker's own live bytes and `max_pool_bytes()` while reading the driver's stream-ordered `used_bytes()` and OS-retained `reserved_bytes()`. Once every stream is drained, `allocated_bytes()` and `used_bytes()` are 0. A companion `[stress]` test contends directly at `max_pool_bytes()` with mixed sync and stream-ordered allocations.
- **Cold growth:** workers rendezvous after setting up their streams and scratch buffers before making their first allocation on the empty pool, and a second rendezvous keeps those allocations live together.
- **NUMA placement** (`[.numa-placement]`, hidden and run by hand): on a machine with two or more process-usable host NUMA nodes — hardware host-backing NUMA nodes (`has_memory` intersected with `has_cpu`, excluding CPU-less GPU HBM and CXL device-memory nodes) intersected with `Mems_allowed_list` — a pool is created on each node, every page of an allocation is written, and the kernel is asked through `move_pages` which node holds each spanned page; all must be on the configured node. Because placement on `numa_node` is requested rather than guaranteed by CUDA, a failure on a multi-socket host may surface a driver finding. It skips when fewer than two such nodes exist, or when the kernel refuses `move_pages` (`EPERM` under a seccomp profile, `ENOSYS` without NUMA support). The helper in `test/utils/numa_test_utils.hpp` makes the raw system call, so the tests need no libnuma.

The test helpers bound their own waits, including the start gate and cold-growth rendezvous. Run the concurrency cases through `cucascade_pinned_host_pool_concurrency`. Its 120-second CTest timeout is the backstop for stalls in CUDA calls, worker joins, or the Catch2 listener's device synchronization after a test case.

### Guarantees

- **Promised:** page-locked; host-accessible; accessible from each configured device at the same address; allocated by CUDA from a stream-ordered pool.
- **Requested, not guaranteed:** placement on `numa_node`.
- **Never promised:** registered with `cudaHostRegister`; managed; access from unconfigured devices; any particular `cudaPointerGetAttributes` type; zero-filled memory; IPC export.

The configured devices are those in `accessing_devices()`.

### Use as cudf's Pinned Provider

The embedder installs the pool by passing it, as `rmm::host_device_async_resource_ref`, to `cudf::set_pinned_memory_resource`, and chooses cudf's pinned threshold with `cudf::set_allocate_host_as_pinned_threshold`. cuCascade never changes these cudf settings outside tests. The pool must outlive the installation, because cudf keeps only a reference to it. Because `cudf::set_pinned_memory_resource` is process-wide and `rmm::host_device_async_resource_ref` carries no device list, a pool installed there must list every GPU cuDF runs on in `accessing_devices`, or leave `accessing_devices` empty; otherwise cuDF faults when reading its buffers from a kernel on an unlisted GPU (see [Device Access](#device-access)).

```cpp
struct scoped_cudf_pinned_provider {
  rmm::host_device_async_resource_ref previous;
  explicit scoped_cudf_pinned_provider(rmm::host_device_async_resource_ref mr)
    : previous(cudf::set_pinned_memory_resource(mr)) {}
  ~scoped_cudf_pinned_provider() { cudf::set_pinned_memory_resource(previous); }
  scoped_cudf_pinned_provider(scoped_cudf_pinned_provider const&)            = delete;
  scoped_cudf_pinned_provider& operator=(scoped_cudf_pinned_provider const&) = delete;
};

pinned_host_pool_memory_resource pool{/*numa_node=*/0, /*max_pool_bytes=*/4ull << 30};
{
  scoped_cudf_pinned_provider const installed{pool};  // restored before `pool` is destroyed, even on throw
  // ... cudf work ...
}
```

Unlike `small_pinned_host_memory_resource`, which sends requests above 8 KiB to `cudaHostAlloc`, the pool serves cudf's pinned requests up to `max_pool_bytes`; every live allocation counts against that limit and exceeding it throws `rmm::out_of_memory`. Because raising `cudf::set_allocate_host_as_pinned_threshold` routes larger cudf host vectors into the same pool, the threshold and `max_pool_bytes` must be sized together.

### Design Notes

- The resource uses the CUDA runtime rather than CCCL's driver-API pool. A thread without a current context gets one lazily, so cudf's calls on the default streams behave as they do with `cudaHostAlloc`-based providers.
- The pool is owned from the moment it is created, so a later construction failure (release threshold, access grant, private stream, pre-grow) frees it. CCCL's pool constructor leaks the pool when its access grant throws.
- The pool has one owner. `cuda::mr::shared_resource` already shares the implementation object between handles, so a second reference count on the pool would add nothing.
- Statuses are runtime `cudaError_t` values, so the error names in messages are correct. The exception is the private stream and switching to and from its primary context, which have no runtime equivalents that leave a thread without a context unchanged; those driver calls are reached through `cudaGetDriverEntryPointByVersion`, so the library needs no link to `libcuda`, and report driver status names. CCCL reports driver codes, some of which name a different runtime error.
- Kept from CCCL and RMM: an unlimited default release threshold and, when `accessing_devices` is empty, access for every visible device.
- Unlisted devices are never granted access: each one's access flag is read and revoked only if set, so a GPU that is not listed is not otherwise touched.
- The pre-grow runs on the private stream rather than through `allocate_sync`, so it never touches `allocated_bytes()` and a failure is a construction error (`cucascade::cuda_error`), not an allocation error.
- Destruction does not synchronize the device. CUDA defers reclaiming a pool that still has outstanding allocations or queued frees.

### Benchmark

`benchmark/benchmark_pinned_host_pool.cpp` in `cucascade_benchmarks` measures the resource on NUMA node 0 and device 0. A cycle is cudf's pattern for a pinned buffer: `allocate(stream)`, synchronize the stream, write one byte from the host, `deallocate(stream)`.

| Benchmark | Measures |
|---|---|
| `BM_PoolWarmCycle` | One cycle on one thread, 64 B to 256 MiB, on a pool that already holds the size. |
| `BM_PoolWarmCycleThreads` | 4 KiB cycles at 1, 2, 8 and 32 threads, one stream per thread, in batches of at least 256 cycles per thread. 4 KiB is the size the baseline was taken at; a warm cycle's time does not depend on its size (see `BM_PoolWarmCycle`), so one size shows how the threads contend. The `Time` column is the wall time of one batch, `us_per_cycle` is the mean wall time one thread spends per cycle, and `cycles_per_s` is the aggregate throughput across all threads (both counters come from the same total time and cycle count). |
| `BM_PoolFirstAllocation` | One allocation from a new, empty pool, 16 MiB and 256 MiB. As in the baseline, the time covers `allocate(stream)` (where the driver grows, faults and zeroes the backing pages), the synchronize and the one-byte host write; creating the pool and the free are not timed. |
| `BM_PoolColdGrowth` | Eight ready threads at once each make one allocation from a new, empty pool; the argument is the total over all threads (16 MiB and 256 MiB). The time runs until every thread has synchronized and written its allocation; pool creation and frees are not timed. No baseline exists for this case. |
| `BM_PoolCopy/h2d`, `BM_PoolCopy/d2h` | `cudaMemcpyAsync` plus stream synchronize for 256 MiB between already-allocated pool memory and device memory after an untimed warm-up copy, reported in the `GB_per_s` counter (10^9 bytes per second). Allocation and free are outside the timed loop, so this reports platform transfer bandwidth over pool memory rather than pool work. |

```bash
./build/release/benchmark/cucascade_benchmarks --benchmark_filter=BM_Pool
```

Performance is reported, not enforced. The baselines below were taken from a raw HostNuma `cudaMemPool_t` on two sm_120 GPUs:

| Case | Baseline |
|---|---|
| Warm cycle, any size, 1 thread | ~0.9 us |
| Warm cycle, 8 threads / 32 threads | ~20 us / ~140 us per thread |
| First allocation, 16 MiB / 256 MiB | ~3 ms / ~23 ms |
| H2D and D2H copy, 256 MiB | ~57 GB/s |

---

## Host Reservation Ledger

**File**: `include/cucascade/memory/host_reservation_ledger.hpp`

`host_reservation_ledger` is per-pool admission-control accounting for block bytes taken from a `pinned_host_pool_memory_resource`. It does not allocate blocks, own block allocations, or set physical memory aside; it retains a handle to the backing pool for authoritative capacity, resource identity, lifetime, and `allocated_bytes()` observation. It is part of the cudf-free core and is not yet used by `memory_space`.

| Constructor parameter | Type | Rule |
|---|---|---|
| `pool` | `pinned_host_pool_memory_resource` | The pool whose block bytes are accounted for. Its `max_pool_bytes()` is the ledger's capacity, and `ledger.pool()` returns a `const&` to this handle. |
| `mem_limit` | `std::size_t` | From 1 to the capacity; otherwise `cucascade::logic_error`. Bounds reservations. |
| `channel` | `std::shared_ptr<notification_channel>` | Optional. Posted to whenever counted bytes decrease (see [Notification](#notification)). |

The ledger is a copyable handle: copies share one counter. Every arena and non-empty `charge_token` retains the shared ledger state, so the ledger outlives its arenas and tokens, and the ledger holds a copy of the pool handle. Reserving, charging, crediting and reading the counters are thread-safe across copies or on a single handle that is not concurrently moved from, assigned to or destroyed.

### What a Reservation Promises

A reservation is admission control only. It bounds how much block memory callers may claim; it sets no memory aside. A block allocation made under a reservation can still throw `rmm::out_of_memory` when the pool is physically full. Contiguous pool allocations (for example cudf's pinned requests) are outside the accounting; only the pool's own limit bounds them.

### The Counter

The ledger keeps one byte counter: the sizes of the live reservations plus the block bytes charged outside them. It does not count free blocks cached by a slab, chunk slack or contiguous pool allocations. It counts exact bytes and never rounds; callers that hand out whole blocks round before they charge (so multiple slabs with different block sizes may share one per-pool ledger).

| Getter | Returns |
|---|---|
| `pool()` | `pinned_host_pool_memory_resource const&` (`noexcept`) |
| `get_total_reserved_bytes()` | The sum of the sizes of the live reservations (`noexcept`) |
| `get_active_reservation_count()` | The number of live arenas, size-0 arenas included (`noexcept`) |
| `get_total_allocated_bytes()` | The counter (`noexcept`) |
| `get_available_memory()` | `capacity - max(counter, pool().allocated_bytes())` (`noexcept`, clamped at 0) |

There are no peak getters. Contiguous allocations update `pool().allocated_bytes()` immediately (without querying CUDA or lagging behind stream execution). They reduce reported availability when `pool().allocated_bytes()` exceeds the ledger's counted bytes. Because outstanding reservations and pool allocations can overlap (combined via `max` rather than summed), reported availability is an **optimistic estimate of headroom** (for example, a 30 MiB reservation with nothing drawn yet plus a 30 MiB contiguous allocation in a 64 MiB pool reports 34 MiB available). `reserve` and `reserve_upto` check only the counter.

### Reserving

- `reserve(bytes, on_release = nullptr)` returns a `reserved_arena` of `bytes` if they fit under `mem_limit` now (`reserved_arena::size()` saturates at `INT64_MAX` if `bytes` exceeds it), null if they do not, and throws `cucascade::logic_error` if `bytes` alone is above `mem_limit`. Zero bytes gives a size-0 arena.
- `reserve_upto(bytes, on_release = nullptr)` reserves the smaller of `bytes` and `max(mem_limit - counter, 0)` (0 when charges have raised the counter to or above `mem_limit`, with `reserved_arena::size()` saturating at `INT64_MAX` if the granted size exceeds it). It never returns null and never throws for size; the arena may have size 0.
- Size-0 arenas count as active reservations. `on_release` is an `event_notifier` posted once when the arena is destroyed, after the ledger has released the reservation. A refused reservation does not post it.
- Arenas implement `reserved_arena`. `grow_by(0)` is a no-op returning `true`; a non-zero `grow_by` is admitted against `mem_limit`: both the grown reservation and the resulting counter must stay within `mem_limit` (so non-zero `grow_by` is refused while temporary overflow charges keep the counter above `mem_limit`, even when `increase == 0`, preventing temporary overflow from being laundered into permanent reservations exceeding `mem_limit`). `shrink_to_fit` shrinks the arena down to the bytes charged under it, or leaves its size unchanged when charged bytes already meet or exceed the reservation.

### Charging and Crediting

`token_for`, `charge` and `credit` account for bytes handed out and given back through a lightweight, copyable `noexcept` `host_reservation_ledger::charge_token` handle. Default-constructed `charge_token{}` represents unreserved accounting (`empty() == true`); a non-empty token retains the shared allocation state of one reservation (and its owning ledger) without heap allocation on copy, successful charge, or credit. While the arena is live with size `S` and `A` bytes charged under it, its state adds `max(S, A)` to the counter.

- `token_for(arena)` (`[[nodiscard]]`) validates `arena` (`nullptr` returns `charge_token{}`; an arena not from this ledger throws `cucascade::logic_error`) and returns its `charge_token`.
- `charge(bytes, token = {})` charges `bytes` against `token` (or as unreserved bytes when `token` is empty), throwing `cucascade::logic_error` if `token` is non-empty and from another ledger. A successful `charge` does not allocate on the heap.
- With a live reservation, bytes that fit inside the reservation are not charged again; only the overflow past it is. Without one (or if a token's `reserved_arena` was already destroyed), every byte is charged.
- Charges are bounded by the capacity, not by `mem_limit`. A charge that would pass it throws `rmm::out_of_memory` and changes nothing.
- A reservation need not outlive the bytes charged under it. Releasing the `reserved_arena` credits only its unused part and sets the state's reserved size to 0; bytes still charged stay counted on the state until credited back via `credit(bytes, token)`. Because `credit` takes a `charge_token` rather than `reserved_arena*`, crediting on one thread while another thread destroys the `reserved_arena` is race-free.
- `credit(bytes, token = {})` is `noexcept`:
  - Passing a `charge_token` created by another ledger triggers `assert` in debug builds, and in release builds leaves this ledger untouched (no subtraction, no channel post) and logs an error outside the ledger lock.
  - Crediting more bytes than are charged on `token` (or more unreserved bytes than are charged when `token.empty()`) triggers `assert` in debug builds, and in release builds clamps the credit to the charged amount (never wrapping `std::size_t` or eating into live reservations) and logs an error outside the ledger lock.
- `grow_by` over bytes already charged past the reservation charges nothing extra for them, provided the counter is within `mem_limit`.

### Notification

Whenever a lowering operation actually decreases the counter (`credit` when counted bytes drop, releasing a reservation with unused bytes, and `shrink_to_fit` when it releases unused bytes), the ledger posts to its channel after releasing its lock, so a receiver woken by it may call back into the ledger. Credits absorbed inside a live reservation, zero-byte credits, and releases with no unused bytes do not lower the counter and do not post. While at least one reservation is live (including size-0 arenas) or the counter is non-zero, the ledger keeps an active `event_notifier` on the channel; once both reach 0 (and any in-flight `post()` started before the idle transition finishes), no notifier remains active so `notification_channel::scoped_waiter::wait()` returns `IDLE`.

---

## Pinned Host Slab

**File**: `include/cucascade/memory/pinned_host_slab_resource.hpp`

`pinned_host_slab_resource` is a fixed-size block allocator layered on top of a `pinned_host_pool_memory_resource`. Rather than exposing an RMM stream-ordered byte interface (`allocate(bytes)` / `deallocate(...)`), it carves contiguous chunks from its backing pool into fixed-size aligned blocks and hands them out as non-contiguous `block_handle` spans owned by an RAII `allocation` or detached for explicit return via `return_blocks`. Multiple slabs with different `block_size` values can share a single `pinned_host_pool_memory_resource` and its `max_pool_bytes()` budget.

### Slab Configuration and Handle Semantics

| Parameter / Option | Type | Default | Rule |
|---|---|---|---|
| `pool` | `pinned_host_pool_memory_resource` | *(required)* | Backing HostNuma pinned pool supplying raw chunks and device access grants. |
| `block_size` | `std::size_t` | *(required)* | Non-zero multiple of `options.block_alignment`. |
| `options.blocks_per_chunk` | `std::size_t` | `128` | Non-zero; `block_size * blocks_per_chunk` must not overflow `std::size_t`. |
| `options.block_alignment` | `std::size_t` | `4096` | Power of two at least `pinned_host_pool_memory_resource::pool_alignment` (`256`). |

`pinned_host_slab_resource` is a copyable, `noexcept`-movable value handle backed by `std::shared_ptr<impl>`. Copies share one slab (chunk table, free lists, counters, private stream, and backing pool handle) and compare equal via `operator==`; distinct slabs compare unequal even when constructed over the same `pool`. Construction validates options before touching CUDA and starts with zero chunks allocated. All operations on a live handle (`allocate_blocks`, `return_blocks`, `release_free_chunks`, and the block-count getters) are thread-safe.

```cpp
using namespace cucascade::memory;

pinned_host_pool_memory_resource pool{/*numa_node=*/0, /*max_pool_bytes=*/1ull << 30};
pinned_host_slab_resource slab{
  pool, /*block_size=*/1ull << 20, {.blocks_per_chunk = 64, .block_alignment = 4096}};

// RAII multi-block allocation: returns blocks automatically on scope exit.
{
  auto owned = slab.allocate_blocks(3 * (1ull << 20));
  std::span<std::byte> first_block = owned[0];
}

// Explicit block lifecycle (for example, per-slot cache eviction):
auto batch   = slab.allocate_blocks(2 * (1ull << 20));
auto handles = batch.release_blocks();
slab.return_blocks(std::span{&handles[1], 1});
slab.return_blocks(std::span{&handles[0], 1});

// Return fully free chunks to the backing pool after a burst drains:
std::size_t released_usable_bytes = slab.release_free_chunks();
```

### Blocks, Owners, and Placement

- **`block_handle`:** Trivially copyable token exposing `std::byte* data() const noexcept`. Default construction produces `data() == nullptr` so fixed-size arrays can initialize or clear empty slots with `= {}`; non-null handles can only be minted by `pinned_host_slab_resource`.
- **`allocation`:** Move-only RAII owner of zero or more `block_handle`s (`empty()`, `size()`, `size_bytes()`, `block_size()`, `blocks()`, `operator[]`, `at()`, `release_blocks()`). Every `allocation` returned by `allocate_blocks` (including `allocate_blocks(0)` and after `release_blocks()`) retains shared ownership of the slab and its backing `pool` and reports `slab.block_size()`. Default-constructed and moved-from `allocation`s hold no slab reference and report `block_size() == 0`. Destroying or move-assigning over a non-empty `allocation` returns its blocks with zero heap allocations.
- **`allocate_blocks(total_bytes)` and `return_blocks(blocks)`:** `allocate_blocks(0)` returns immediately without locking, heap allocation, or CUDA calls. For `total_bytes > 0`, the slab computes `needed_blocks = (total_bytes - 1) / block_size() + 1` without overflow, reserves the owner's handle vector before locking, and pops free blocks from the **lowest-indexed non-full chunk** first (tracked with a 64-bit word bitmap and cached lowest slot index) so higher-indexed chunks drain toward idle. `return_blocks` returns detached handles in `O(1)` time per block with zero heap allocations (each chunk's LIFO index stack is pre-reserved to `blocks_per_chunk` before chunk commit) and accepts handles in any order or grouping. Each detached block must be returned once: returning any copy of a `block_handle` invalidates all copies of that handle, and returning a block more than once corrupts the chunk's free stack without diagnosis in any build.
- **`release_free_chunks()`:** Scans all chunk slots and frees every fully free chunk (`free_count == blocks_per_chunk`) at any slot to the backing pool on the slab's private stream, synchronizing that stream once before returning (doing no CUDA work when no chunk is fully free). Successful chunk release and no-op calls perform zero host heap allocations unless an active `level::debug` log sink formats a summary message after releasing `_mutex` (formatting `cucascade::cuda_error` on a CUDA failure may also allocate). Releasing `M` chunks returns `M * chunk_bytes()` usable bytes (excluding alignment slack), lowers `pool.allocated_bytes()` by `M * raw_chunk_bytes` and lowers `pool.used_bytes()` synchronously before returning (to `0` when no pool allocations remain), and leaves empty chunk slots with their pre-reserved index stacks intact so subsequent growth reuses the lowest empty slot first without moving live slots. Chunks with any block out remain in place. It never calls `pool.trim_to` and is never called automatically, including on out-of-memory.
- **Counters:** `block_size()` and `chunk_bytes()` (`block_size() * blocks_per_chunk`) are immutable; `free_blocks()`, `total_blocks()`, `allocated_blocks()`, and `peak_allocated_blocks()` report live block counts (`total_blocks()` and `free_blocks()` drop when `release_free_chunks()` frees chunks, while `peak_allocated_blocks()` is preserved and updates only when `allocate_blocks` completes).

### Pool Budget and Private Stream

- **Alignment slack (`raw_chunk_bytes`):** Because `pinned_host_pool_memory_resource` aligns pointers to `256` bytes while `block_alignment` may be larger (default `4096`), each chunk requests `raw_chunk_bytes = chunk_bytes() + (block_alignment - 256)` bytes from the pool and aligns the usable base upward with `std::align`. Each live chunk counts `raw_chunk_bytes` against `pool.allocated_bytes()` (and at least `raw_chunk_bytes` in `pool.used_bytes()`), whereas `slab.chunk_bytes()` reports usable block bytes. Sizing a pool for `K` live chunks requires `max_pool_bytes >= K * (chunk_bytes() + block_alignment - 256)`.
- **Private stream and context preservation:** At construction, the slab retains the primary context of `pool.accessing_devices().front()` and creates one non-blocking private stream via CUDA driver entry-point lookup (`cudaGetDriverEntryPointByVersion`, adding no link dependency on `libcuda`). Chunk growth and `release_free_chunks()` operate on that private stream inside a scoped context push/pop and synchronize the stream before returning, leaving the calling thread's current device and context (including having no context) unchanged and never activating device 0 when it is unlisted.
- **Teardown and synchronization contract:** Callers must ensure all GPU and asynchronous I/O work touching blocks has finished before returning or destroying them, and must return every block detached with `release_blocks()` before the last slab or `allocation` handle is destroyed (`assert(free_blocks == total_blocks)`). When the last reference drops, `~impl` enqueues `pool.deallocate` on the private stream for every live chunk without synchronizing (`pool.allocated_bytes()` drops to `0` immediately; `pool.used_bytes()` drops once the stream drains). If no live chunk remains (never grown, or all freed via `release_free_chunks()`), teardown never pushes a CUDA context.
- **Diagnostics:** When `allocate_blocks` commits one or more new chunks or `release_free_chunks` frees one or more chunks, it emits a single `CUCASCADE_LOG_DEBUG` summary after releasing `_mutex` so a host log sink may safely query slab counters without deadlocking.

### Slab Errors and Exception Guarantees

| Where | Condition | Throws |
|---|---|---|
| Construction | `block_alignment < 256` or not a power of two, `block_size == 0` or not a multiple of `block_alignment`, `blocks_per_chunk == 0`, or `block_size * blocks_per_chunk` overflows `std::size_t` (checked before any CUDA call) | `cucascade::logic_error` |
| Construction | Driver lookup, primary-context retention, context switch/restore, or private-stream creation fails | `cucascade::cuda_error` (`"pinned_host_slab: ..."`) |
| `allocate_blocks` | `needed_blocks > pool.max_pool_bytes() / block_size()` (checked before vector reservation, locking, or context switch) | `rmm::out_of_memory` |
| `allocate_blocks` | Pool byte limit or host pinned memory exhausted during chunk growth | `rmm::out_of_memory` |
| `allocate_blocks` | Context switch/restore or non-OOM CUDA failure during chunk growth | `rmm::bad_alloc` |
| `allocate_blocks` | Handle-vector reservation or host chunk-slot bookkeeping runs out of heap memory | `std::bad_alloc` |
| `release_free_chunks` | Context switch/restore, stream-ordered chunk deallocation, or private-stream synchronize failure when releasing at least one chunk | `cucascade::cuda_error` (`"pinned_host_slab: ..."`, or `std::bad_alloc` if formatting the error exhausts host memory) |
| `allocation::at` | `index >= size()` | `std::out_of_range` |

If a multi-chunk `allocate_blocks` call fails partway through growth (whether from `rmm::out_of_memory`, `rmm::bad_alloc`, or `std::bad_alloc`), every block already popped during that call is returned via the non-allocating return path before unlocking `_mutex`: chunks committed earlier in the same call remain free in the slab for later requests, while `allocated_blocks()` and `peak_allocated_blocks()` remain unchanged from before the call. In `release_free_chunks`, if context switching or the first chunk free fails before CUDA accepts any free, all chunks and slab/pool counters remain untouched and retryable; if a later chunk free, stream synchronization, or context restoration fails after `K` chunks have been accepted by the pool, those `K` slots, bitmap bits, and block counters are cleared (preventing double-free on teardown) while any remaining unfreed chunks stay live, charged, and retryable.

---

## Disk Memory Management

**File**: `include/cucascade/memory/disk_access_limiter.hpp`

The disk tier uses `disk_access_limiter` for **reservation tracking only** -- it doesn't allocate actual storage. Instead, it tracks how much disk space is reserved and enforces capacity limits.

- `disk_reserved_arena` stores a mount path (base filename) for the reservation
- No `grow_by()` or `shrink_to_fit()` support (reservations are fixed-size)
- Uses `null_device_memory_resource` as the "allocator" (returns `nullptr`)
- File I/O goes through the DISK `memory_space`'s io context (`get_io_context()`): the one passed
  in `disk_memory_space_config::io_context` (or to
  `reservation_manager_configurator::set_disk_mounting_point()`), else a process-shared default
  adopted on first use -- cuFile when the space allows GDS and its mount supports it, else uring
  (`resolve_disk_io_context()` in `include/cucascade/cudf/disk_io_context.hpp`). The built-in
  GPU/HOST <-> DISK converters use it to write and read files under the space's mount path.

---

## Downgrade and Upgrade Triggers

Each memory space has configurable thresholds that control when data should move between tiers:

```cpp
gpu_memory_space_config config;
config.downgrade_trigger_fraction = 0.85;
config.downgrade_stop_fraction = 0.65;
```

Both fractions are multiplied by `memory_capacity` and compared against the bytes in use,
`memory_capacity - get_available_memory()` (the bytes reserved or allocated in the space).
`should_downgrade_memory()` is true when usage is at least `downgrade_trigger_fraction *
memory_capacity`, `should_stop_downgrading_memory()` is true when it is at most
`downgrade_stop_fraction * memory_capacity`, and `get_amount_to_downgrade()` returns how far usage
is above the stop threshold.

The application queries these thresholds:

```cpp
if (gpu_space.should_downgrade_memory()) {
    size_t amount = gpu_space.get_amount_to_downgrade();
    // Move 'amount' bytes worth of data from GPU to HOST
}

if (!gpu_space.should_stop_downgrading_memory()) {
    // Continue downgrading more batches
}
```

The gap between the trigger and stop thresholds creates a **hysteresis band** that prevents thrashing -- data isn't immediately moved back when usage briefly drops below the trigger.

---

## Notification System

**File**: `include/cucascade/memory/notification_channel.hpp`

The `notification_channel` enables efficient waiting for memory to become available:

```
tier allocator (GPU/HOST/DISK)              memory_space::make_reservation()
         |                                            |
         | reserve() creates arena with               |
         | event_notifier attached                    |
         |                                            | create scoped_waiter
         | ... time passes ...                        | reservation attempt fails
         |                                            | scoped_waiter::wait()
         | reservation released                       |
         | -> arena destructor                        |
         | -> notify_on_exit::~notify_on_exit()       |
         | -> event_notifier::post()                  |
         | -> notification_channel::notify()          |
         |                                  --------> | every waiter wakes up
         |                                            | retries reservation request
```

`memory_reservation_manager::request_reservation()` blocks in `memory_space::make_reservation()`
of each candidate space; it returns `nullptr` when the strategy yields no candidate or every
candidate shuts down.

Key types:
- `notification_channel` -- shared channel with mutex/CV; `notify()` wakes every waiter, `shutdown()` stops the channel
- `notification_channel::scoped_waiter` -- a blocking caller's handle: create it before checking for memory, then call `wait()` after each failed check
- `event_notifier` -- lightweight handle whose `post()` calls `notify()` on the channel; it counts as an active notifier until destroyed
- `notify_on_exit` -- RAII wrapper that calls the notifier's `post()` in its destructor
- `wait_status` -- `IDLE` (no outstanding reservation can notify), `NOTIFIED` (reservation freed), `SHUTDOWN` (system stopping)

---

## Stream Pool

Each GPU `memory_space` owns an `rmm::cuda_stream_pool` of **16 non-blocking streams**.
`memory_space::acquire_stream()` returns a `cuda::stream_ref` from that pool. The streams are
shared, not lent exclusively, and nothing is returned to the pool. HOST and DISK spaces have no
stream pool, and `acquire_stream()` throws for them.

**File**: `include/cucascade/memory/stream_pool.hpp`

For exclusive use, the standalone `exclusive_stream_pool` pre-allocates CUDA streams (default:
16) and lends them via RAII `borrowed_stream` handles. `memory_space` does not use it:

```cpp
auto stream = pool.acquire_stream(exclusive_stream_pool::stream_acquire_policy::BLOCK);
// Use stream for GPU operations
// stream auto-returned to pool when handle goes out of scope
```

| Policy | Behavior |
|--------|----------|
| `BLOCK` | Wait on condition variable until a stream is available |
| `GROW` | Create a new stream if the pool is empty |

---

## Key Source Files

| File | Purpose |
|------|---------|
| `include/cucascade/memory/common.hpp` | `Tier` enum, `memory_space_id`, factory functions |
| `include/cucascade/memory/config.hpp` | `gpu_memory_space_config`, `host_memory_space_config`, `disk_memory_space_config` |
| `include/cucascade/memory/memory_reservation_manager.hpp` | Central coordinator, request strategies |
| `include/cucascade/memory/memory_space.hpp` | Per-location memory container |
| `include/cucascade/memory/memory_reservation.hpp` | `reservation`, `reserved_arena`, limit policies |
| `include/cucascade/memory/reservation_aware_resource_adaptor.hpp` | GPU allocator with per-stream tracking |
| `include/cucascade/memory/fixed_size_host_memory_resource.hpp` | Block-based pinned host allocator |
| `include/cucascade/memory/pinned_host_pool_memory_resource.hpp` | The HostNuma pinned pool handle |
| `include/cucascade/memory/detail/pinned_host_pool_memory_resource_impl.hpp` | Shared state behind the pinned host pool handle |
| `include/cucascade/memory/host_reservation_ledger.hpp` | Admission-control accounting for block bytes over a pinned host pool |
| `include/cucascade/memory/pinned_host_slab_resource.hpp` | Fixed-size block slab allocator layered on `pinned_host_pool_memory_resource` |
| `include/cucascade/memory/disk_access_limiter.hpp` | Disk tier reservation tracker |
| `include/cucascade/memory/notification_channel.hpp` | Cross-reservation signaling |
| `include/cucascade/memory/stream_pool.hpp` | `exclusive_stream_pool` with RAII borrowing |
| `include/cucascade/memory/oom_handling_policy.hpp` | OOM handling strategies |
| `include/cucascade/memory/error.hpp` | `MemoryError` enum, `cucascade_out_of_memory` exception |
| `include/cucascade/memory/numa_region_pinned_host_allocator.hpp` | NUMA-aware pinned host allocation |
| `include/cucascade/memory/column_metadata.hpp` | `column_metadata` shared by host and disk table layouts |
| `include/cucascade/cudf/host_table.hpp` | `host_table_allocation` for direct-copy host representations |
| `include/cucascade/cudf/host_table_packed.hpp` | `host_table_packed_allocation` for packed (cudf::pack) host representations |
| `include/cucascade/memory/null_device_memory_resource.hpp` | No-op resource for disk tier |
| `include/cucascade/cudf/disk_io_context.hpp` | Builds and shares the io contexts DISK memory spaces use |
| `include/cucascade/utils/atomics.hpp` | `atomic_peak_tracker`, `atomic_bounded_counter` |
