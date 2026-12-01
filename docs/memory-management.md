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
  - [Allocation Rules](#allocation-rules)
  - [Stream-Ordering and Host-Access Contract](#stream-ordering-and-host-access-contract)
  - [Errors](#errors)
  - [Lifetime](#lifetime)
  - [Guarantees](#guarantees)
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

- **Default allocator** (`rmm::mr::device_memory_resource*`) -- the underlying memory resource
- **Reservation allocator** (variant of GPU/HOST/DISK types) -- wraps the default allocator with reservation tracking
- **Stream pool** (`exclusive_stream_pool`) -- pre-allocated CUDA streams for async operations
- **Notification channel** (`shared_ptr<notification_channel>`) -- signals when reservations are freed
- **Thresholds** -- capacity, reservation limit, downgrade trigger, downgrade stop

Key methods:

| Method | Description |
|--------|-------------|
| `make_reservation(size)` | Create exact-size reservation, blocks if at limit |
| `make_reservation_or_null(size)` | Create reservation or return null if unavailable |
| `make_reservation_upto(size)` | Create reservation for as much as available (up to `size`) |
| `acquire_stream()` | Borrow a CUDA stream from the pool |
| `should_downgrade_memory()` | True if usage exceeds downgrade trigger threshold |
| `should_stop_downgrading_memory()` | True if usage is below downgrade stop threshold |
| `get_available_memory()` | Remaining allocatable memory |

---

## Reservation System

### Requesting Reservations

All reservations flow through `memory_reservation_manager::request_reservation()`, which uses the **Strategy pattern** to select a target memory space:

```cpp
auto manager = memory_reservation_manager(configs);

// Strategy 1: Any GPU
auto res = manager.request_reservation(any_memory_space_in_tier(Tier::GPU), 1ULL << 30);

// Strategy 2: Specific NUMA node
auto res = manager.request_reservation(specific_memory_space(Tier::HOST, 0), 2ULL << 30);

// Strategy 3: Try GPU first, fall back to HOST
auto res = manager.request_reservation(
    any_memory_space_in_tiers({Tier::GPU, Tier::HOST}), 512ULL << 20);

// Strategy 4: Downgrade from GPU to HOST
auto res = manager.request_reservation(
    any_memory_space_to_downgrade(gpu_space_id, Tier::HOST), data_size);
```

If no space can satisfy the request, the manager waits on a condition variable until a reservation is released somewhere in the system.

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
// Default: throw on over-reservation
auto policy = std::make_unique<fail_reservation_limit_policy>();

// Soft limits: allow over-reservation silently
auto policy = std::make_unique<ignore_reservation_limit_policy>();

// Auto-grow: increase reservation by 1.25x
auto policy = std::make_unique<increase_reservation_limit_policy>(
    1.25,   // padding_factor
    false   // allow_beyond_limit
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
                 └─> blocked request_reservation() calls unblock
```

---

## GPU Memory Management

**File**: `include/cucascade/memory/reservation_aware_resource_adaptor.hpp`

The `reservation_aware_resource_adaptor` wraps an RMM `device_memory_resource` (typically `cuda_async_memory_resource`) and adds:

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

### Allocation Flow

```mermaid
flowchart TD
    A[do_allocate called] --> B{Stream tracked?}
    B -->|No| C[Allocate unmanaged from upstream]
    B -->|Yes| D[Get tracker_state for stream]
    D --> E{Allocation within reservation?}
    E -->|Yes| F[Track bytes in arena counter]
    E -->|No| G[Call reservation_limit_policy]
    G --> H{Policy action}
    H -->|Fail| I[Throw out_of_memory]
    H -->|Ignore| F
    H -->|Increase| J[Grow reservation by 1.25x]
    J --> F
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
struct oom_handling_policy {
    using RetryFunc = std::function<void*(std::size_t, ::cuda::stream_ref)>;

    void* handle_oom(std::size_t bytes, ::cuda::stream_ref stream,
                     std::exception_ptr eptr, RetryFunc retry_function);
};
```

The default `throw_on_oom_policy` simply rethrows the exception. Custom policies could spill data to a lower tier and retry.

cuCascade also provides a custom exception `cucascade_out_of_memory` (extending `rmm::out_of_memory`) that includes `requested_bytes` and `global_usage` for diagnostics.

---

## Host Memory Management

**File**: `include/cucascade/memory/fixed_size_host_memory_resource.hpp`

The `fixed_size_host_memory_resource` manages pinned host memory using fixed-size blocks. This design avoids fragmentation and enables predictable allocation patterns.

### Block-Based Allocation

- All allocations are in fixed-size blocks (default: **1 MB**)
- Blocks are pre-allocated in pools from a NUMA-pinned upstream allocator
- A free list tracks available blocks
- Allocations that need more than one block use `multiple_blocks_allocation`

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

The memory comes from one CUDA HostNuma memory pool (`cudaMemPool_t`) that the resource creates and owns directly through the CUDA runtime. The CUDA driver manages page placement and reuse. Freed memory stays reserved in the pool for reuse; it is returned to the operating system when the pool is destroyed and no allocations from it remain outstanding. The GPUs in `accessing_devices` are given access to the pool, and the host may access it directly.

| Constructor parameter | Type | Rule |
|---|---|---|
| `numa_node` | `int` | 0 or more. Machines without NUMA use node 0. Unlike `numa_region_pinned_host_memory_resource` and `host_memory_space_config::numa_id`, -1 ("any node") is rejected. |
| `max_pool_bytes` | `std::size_t` | Not 0. Limits the bytes allocated at once and sets the CUDA pool size (see [Byte Limit](#byte-limit)). |
| `options` | `pinned_host_pool_options` | Optional settings; the default is `{}`. |

| `pinned_host_pool_options` field | Type | Rule |
|---|---|---|
| `accessing_devices` | `std::vector<int>` | The GPUs that may access the pool; empty (the default) means every visible GPU. Each id must be in `[0, cudaGetDeviceCount())`. Order and duplicates do not matter. |

`numa_node` and `max_pool_bytes` are required, so a pool cannot be created with a node or limit chosen by default. `pinned_host_pool_memory_resource::pool_alignment` (256) is the alignment of every returned pointer and the largest alignment a caller may request.

`pinned_host_pool_memory_resource` is a copyable handle that inherits `cuda::mr::shared_resource` over `detail::pinned_host_pool_memory_resource_impl`. Copies share one pool and compare equal; handles over different pools compare unequal; the pool is destroyed with the last handle. It declares the `cuda::mr::device_accessible` and `cuda::mr::host_accessible` properties, so it converts to `cuda::mr::any_resource` and `rmm::host_device_async_resource_ref`. Allocation, deallocation and the counters are safe to call from many threads at once, on one handle or across copies. As with `std::shared_ptr`, one handle object must not be assigned to while another thread uses it.

```cpp
using namespace cucascade::memory;

pinned_host_pool_memory_resource pool{/*numa_node=*/0, /*max_pool_bytes=*/4ull << 30};
void* p = pool.allocate(stream, 1 << 20, 256);  // stream-ordered on `stream`
pool.deallocate(stream, p, 1 << 20, 256);

// Only GPUs 2 and 3 may access this pool's memory.
pinned_host_pool_memory_resource narrow{0, 1ull << 30, {.accessing_devices = {2, 3}}};
```

### Device Access

- Construction gives each device in `accessing_devices` read-write access to the pool and revokes access from every other visible GPU that has it.
- `accessing_devices()` returns the resolved list: sorted, without duplicates, and every visible device when the option was empty.
- `is_accessible_from(device)` reads the access flag CUDA reports for `device`. An id outside `[0, cudaGetDeviceCount())` throws `cucascade::logic_error`.
- The private stream used by `allocate_sync` and `deallocate_sync` is created on the lowest id in `accessing_devices()`. A pool constructed with listed devices switches to that stream's context only for each synchronous call, so constructing, using or destroying it neither uses nor creates a context on device 0 when it is not listed (see [Allocation Rules](#allocation-rules)).
- Streams on unlisted devices are not checked per call. A kernel touching the memory from an unlisted GPU is a caller bug; expect a CUDA error that ends CUDA for the whole process (typically `cudaErrorIllegalAddress` at the next synchronization). Copies with `cudaMemcpyAsync` are unaffected by the list. This describes observed behavior and is not promised.

### Byte Limit

`allocated_bytes()` is the sum of the sizes of the live allocations: it rises when `allocate` or `allocate_sync` succeeds and falls when `deallocate` enqueues the free or `deallocate_sync` finishes waiting for the private stream, using the `bytes` the caller passes. If a free fails in CUDA, the allocation stays live in the pool and `allocated_bytes()` keeps counting it. After validating alignment, `allocate` and `allocate_sync` throw `rmm::out_of_memory` before calling CUDA if the request would raise `allocated_bytes()` above `max_pool_bytes`, so `allocated_bytes()` never exceeds it and `max_pool_bytes() - allocated_bytes()` cannot wrap.

The resource also passes `max_pool_bytes` to CUDA as the pool's maximum size. The driver has been observed to round the size up when growing the pool (32 MiB steps), so `reserved_bytes()` may exceed the configured value; the counter is what enforces the exact limit. With CUDA's default reuse policies enabled, the driver reuses queued frees across streams by inserting stream dependencies, though a request within the limit can still throw `rmm::out_of_memory` from CUDA (for example under fragmentation or host memory exhaustion).

### Allocation Rules

- `allocate(stream, bytes, alignment)` and `deallocate(stream, ptr, bytes, alignment)` run on the caller's stream.
- `allocate_sync(bytes, alignment)` and `deallocate_sync(ptr, bytes, alignment)` run on a private non-blocking stream and synchronize it before returning. A pool constructed with a non-empty `accessing_devices` pushes the private stream's context for the call and pops it afterwards, so the calling thread's current device and context, or its lack of one, are left as they were. A pool constructed without listed devices makes no such switch and uses the CUDA runtime on the calling thread, like `allocate`: on a thread with no current CUDA context, a successful call leaves the primary context of the thread's current device (device 0 unless the thread called `cudaSetDevice`) current.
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
| Construction | Negative `numa_node`, zero `max_pool_bytes`, or a negative device id in `accessing_devices` (checked before any CUDA call) | `cucascade::logic_error` |
| Construction | A device id in `accessing_devices` at least `cudaGetDeviceCount()` (checked before the pool is created) | `cucascade::logic_error` |
| Construction | CUDA initialization failure (for example no visible GPU), no HostNuma pool support, nonexistent NUMA node, failed device access grant or revocation, CUDA driver functions not found through the runtime's driver entry point, failed primary-context retention or private stream creation on the private stream's device | `cucascade::cuda_error` whose message contains the CUDA status and names the NUMA node, or the device for the private stream steps; a failed access grant or revocation names both the device and the node |
| `allocate`, `allocate_sync` | Invalid alignment | `cucascade::logic_error` |
| `allocate`, `allocate_sync` | Request that would raise `allocated_bytes()` above `max_pool_bytes` (checked before the driver call) | `rmm::out_of_memory` |
| `allocate`, `allocate_sync` | CUDA status `cudaErrorMemoryAllocation` (the byte limit or host memory is exhausted) | `rmm::out_of_memory` |
| `allocate`, `allocate_sync` | Any other CUDA failure, including a failure to make the private stream's context current in `allocate_sync` | `rmm::bad_alloc` |
| `is_accessible_from` | Device id outside `[0, cudaGetDeviceCount())` | `cucascade::logic_error` |
| `reserved_bytes`, `used_bytes`, `is_accessible_from` | CUDA query failure | `cucascade::cuda_error` |
| `deallocate`, `deallocate_sync` | CUDA fails to enqueue the free, to make the private stream's context current, or to synchronize the private stream | No exception. cuCascade logs an error through the log sink and asserts in debug builds; `allocated_bytes()` is unchanged so the still-live allocation stays counted. |

The exception type is chosen from the CUDA status code, never from the message. No CCCL or RMM-internal exception type such as `rmm::cuda_error` reaches callers. An out-of-memory error leaves the pool usable for later requests. Missing HostNuma support and a nonexistent node are not told apart by type, and there is no fallback to another allocator.

### Lifetime

- Submit a free for every allocation before destroying the last handle. Frees may still be queued on a stream. CUDA defers reclaiming the pool until all outstanding allocations have been freed.
- An allocation still outstanding when the last handle is destroyed can no longer be freed through the resource, so the pool's memory stays held by the process until it exits.
- Creating the private stream initializes the primary context of its device (the lowest id in `accessing_devices()`). Each pool holds its own retain of that context and releases it when the last handle is destroyed; the context stays alive afterwards only if something else, such as the CUDA runtime, still retains it. A pool built after `cudaDeviceReset` retains a fresh context. A pool that was alive across a reset is no longer usable, because the reset destroyed its CUDA pool and stream.
- Do not keep handles in static storage, and do not destroy a handle after the CUDA runtime has shut down.

### Guarantees

- **Promised:** page-locked; host-accessible; accessible from each configured device at the same address; allocated by CUDA from a stream-ordered pool.
- **Requested, not guaranteed:** placement on `numa_node`.
- **Never promised:** registered with `cudaHostRegister`; managed; access from unconfigured devices; any particular `cudaPointerGetAttributes` type; zero-filled memory; IPC export.

The configured devices are those in `accessing_devices()`.

### Design Notes

- The resource uses the CUDA runtime rather than CCCL's driver-API pool. A thread without a current context gets one lazily, so cudf's calls on the default streams behave as they do with `cudaHostAlloc`-based providers.
- The pool is owned from the moment it is created, so a later construction failure (release threshold, access grant, private stream) frees it. CCCL's pool constructor leaks the pool when its access grant throws.
- The pool has one owner. `cuda::mr::shared_resource` already shares the implementation object between handles, so a second reference count on the pool would add nothing.
- Statuses are runtime `cudaError_t` values, so the error names in messages are correct. The exception is the private stream and switching to and from its primary context, which have no runtime equivalents that leave a thread without a context unchanged; those driver calls are reached through `cudaGetDriverEntryPointByVersion`, so the library needs no link to `libcuda`, and report driver status names. CCCL reports driver codes, some of which name a different runtime error.
- Kept from CCCL and RMM: an unlimited release threshold and, when `accessing_devices` is empty, access for every visible device.
- Unlisted devices are never granted access: each one's access flag is read and revoked only if set, so a GPU that is not listed is not otherwise touched.
- Destruction does not synchronize the device. CUDA defers reclaiming a pool that still has outstanding allocations or queued frees.

---

## Disk Memory Management

**File**: `include/cucascade/memory/disk_access_limiter.hpp`

The disk tier uses `disk_access_limiter` for **reservation tracking only** -- it doesn't allocate actual storage. Instead, it tracks how much disk space is reserved and enforces capacity limits.

- `disk_reserved_arena` stores a mount path (base filename) for the reservation
- No `grow_by()` or `shrink_to_fit()` support (reservations are fixed-size)
- Uses `null_device_memory_resource` as the "allocator" (returns `nullptr`)
- Actual file I/O is handled by the application layer

---

## Downgrade and Upgrade Triggers

Each memory space has configurable thresholds that control when data should move between tiers:

```cpp
gpu_memory_space_config config;
config.downgrade_trigger_fraction = 0.85;  // Start downgrading at 85% usage
config.downgrade_stop_fraction = 0.65;     // Stop downgrading at 65% usage
```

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

The gap between trigger (85%) and stop (65%) creates a **hysteresis band** that prevents thrashing -- data isn't immediately moved back when usage briefly drops below the trigger.

---

## Notification System

**File**: `include/cucascade/memory/notification_channel.hpp`

The `notification_channel` enables efficient waiting for memory to become available:

```
reservation_aware_resource_adaptor          memory_reservation_manager
         |                                            |
         | reserve() creates arena with               |
         | event_notifier attached                     |
         |                                            |
         | ... time passes ...                        | request_reservation()
         |                                            | blocks on condition_variable
         | reservation released                       |
         | -> arena destructor                        |
         | -> event_notifier::~event_notifier()       |
         | -> notification_channel::notify()           |
         |                                  --------> | condition_variable wakes up
         |                                            | retries reservation request
```

Key types:
- `notification_channel` -- shared channel with mutex/CV, supports `wait()` and `shutdown()`
- `event_notifier` -- lightweight handle that calls `notify()` on the channel when destroyed
- `notify_on_exit` -- RAII wrapper that invokes the notifier in its destructor
- `wait_status` -- `IDLE` (spurious), `NOTIFIED` (reservation freed), `SHUTDOWN` (system stopping)

---

## Stream Pool

**File**: `include/cucascade/memory/stream_pool.hpp`

The `exclusive_stream_pool` pre-allocates CUDA streams and lends them via RAII `borrowed_stream` handles:

```cpp
auto stream = pool.acquire_stream(stream_acquire_policy::BLOCK);
// Use stream for GPU operations
// stream auto-returned to pool when handle goes out of scope
```

| Policy | Behavior |
|--------|----------|
| `BLOCK` | Wait on condition variable until a stream is available |
| `GROW` | Create a new stream if the pool is empty |

Default pool size: **16 streams** per memory space.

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
| `include/cucascade/memory/disk_access_limiter.hpp` | Disk tier reservation tracker |
| `include/cucascade/memory/notification_channel.hpp` | Cross-reservation signaling |
| `include/cucascade/memory/stream_pool.hpp` | CUDA stream pool with RAII borrowing |
| `include/cucascade/memory/oom_handling_policy.hpp` | OOM handling strategies |
| `include/cucascade/memory/error.hpp` | `MemoryError` enum, `cucascade_out_of_memory` exception |
| `include/cucascade/memory/numa_region_pinned_host_allocator.hpp` | NUMA-aware pinned host allocation |
| `include/cucascade/memory/host_table.hpp` | `host_table_allocation` + `column_metadata` for direct-copy host representations |
| `include/cucascade/memory/host_table_packed.hpp` | `host_table_packed_allocation` for packed (cudf::pack) host representations |
| `include/cucascade/memory/null_device_memory_resource.hpp` | No-op resource for disk tier |
| `include/cucascade/utils/atomics.hpp` | `atomic_peak_tracker`, `atomic_bounded_counter` |
