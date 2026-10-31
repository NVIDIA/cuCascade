# I/O execution contract: clarifications

Companion to [io-execution-plan.md](io-execution-plan.md). The contract itself is the doc
comments of `include/cucascade/io/io_execution.hpp` and the headers under
`include/cucascade/io/execution/`. This note records the decisions the plan leaves open, for the
Sirius side to build against. Where it disagrees with the headers, the headers are right.

## Units and the ledger

A context is one driver. Its capacity is counted in units: REST connections, io_uring
operations, cuFile lanes. Every unit is in exactly one place, and `usable_capacity` reports all of
them at one instant:

```
units   = control_units + general
general = reserved_units + unleased_busy_units + reservable_units
```

| Pool | Who can occupy it | Notes |
|---|---|---|
| `control_units` | Metadata only | Never legacy, never an exclusive lease. |
| `reserved_units` | The operations of one exclusive lease | Held idle or busy, from grant to release. |
| `unleased_busy_units` | Unleased work that is running, and metadata that overflowed | A backlog holds nothing. Never more than `general - protected_units`. |
| `reservable_units` | The next exclusive lease | What `try_acquire` can take now. |

`set_protected_units(n)` keeps `n` general units out of reach of unleased work, so a lease can be
granted whatever the legacy backlog. It is the only knob that makes `try_acquire` succeed under a
saturated legacy queue: without it, a unit that frees is taken again by the driver that freed it.

## Metadata

`traffic_class::metadata` is one pool for three kinds of caller:

1. the context's own control calls (LIST, HEAD, suffix probes);
2. an ordinary host read submitted with `submit_unleased(request, traffic_class::metadata)`,
   which is how a footer read after a stash miss reaches it;
3. submissions under a metadata lease.

A metadata lease is a ticket, not a reservation. It caps its holder's own concurrency and
reserves nothing, so the pool stays shared and what is guaranteed is that metadata waits only for
other metadata. It is refused when it asks for more than the pool holds. Metadata that finds the
pool full also takes a free general unit, counted in `unleased_busy_units`, and respects
`protected_units` there.

Sizing follows: with `control_units = C`, at most `C` metadata operations are guaranteed to run
at once per driver. Admit metadata against `C` in the manager if a bound on footer latency is
needed.

## Holding a lease across admission

`warmup(units)` prepares transport state and reports capacity. It reserves nothing. To keep
others off the capacity between warm-up and submission, reserve first:

```cpp
auto lease = ctx.try_acquire({traffic_class::demand, units});  // units are taken now
if (!lease) { /* wait on ctx.execution_returned(), recheck its generation, retry */ }
ctx.warm(lease);                       // connect or register for exactly these units
// ... storage admission, publication, anything else ...
auto op = ctx.submit(lease, std::move(request));
// op completes: the units are idle in the lease again, still reserved
lease.release();
```

- A grant is whole or empty. `try_extend` is all or nothing and leaves the grant intact on
  failure. `shrink` gives back idle units only.
- Releasing returns idle units at once and busy ones as their operations finish.
- `submit` takes a `lease_ref`, which a lease converts to. A component that issues several
  requests over time keeps the reference, not the units. Work submitted through a reference whose
  lease was released runs on unreserved capacity like unleased work. It is never stranded.

## Execution, storage and the split

- Execution is back before a result is delivered: inside an operation's completion callback its
  units are idle in the lease, and the transport has stopped touching the storage.
- Storage is whatever the `owned_span`s reference. A block returns to the pool and reservation it
  came from when the last span copy goes, which is after the last copy out of it retired.
- Execution return and storage return have separate notifiers: `execution_returned()` on a
  context, `storage_returned()` on a pool. Both carry a generation for lost-wakeup-free waits.
- An extent is valid only when every physical operation that fills it succeeded. Gap bytes go to
  the request's scratch and never count as logical bytes. `physical_bytes` includes them.
- A device read is usable when its `copy_operation` completed. `managed_reader` completes its
  operation only then, after every window it issued has drained.

## Errors and cancellation

- A malformed or refused submission is reported through the operation, completed before `submit`
  returns: `no_lease`, `invalid_request`, `not_supported`, `shutdown`.
- `submit` throws only for lack of memory, before anything was accepted.
- `cancel()` drops physical operations not yet issued. Issued ones drain and the result still
  says which extents are valid.
- After a failure the remaining unissued operations of the request are dropped as `cancelled`.

## The read handle

`read_registry` indexes extents by object generation and extent index. Use the staging block size
as the extent size, so one block holds one extent and adjacent extents fuse into one physical
read. An extent has one producer claim. `promote()` moves unstarted extents, extents a
speculative producer claimed but has not submitted, and failed extents with attempts left to the
caller. Extents on a driver keep their producer. `start()` returns null when the handle has
nothing to issue, which is how a late borrower learns to back out. `pin()` is each consumer's own
reference to shared storage and outlives the handle and the registry entry.

The registry is transient: an extent is dropped with its last subscriber. That is the `prefetch`
policy. Reuse across queries (`lru`) stays with `fs_cache`.

## Sizing the metadata pool

Every driver starts with the metadata pool its configuration names, and the defaults name none
(`rest::config::metadata_connections`, `uring::config::exec_metadata_units`, both 0; the lane
contexts start with none), so that callers that never lease keep every unit. An admitter that
issues leases sets the pool first:

```cpp
ctx.set_control_units(1);      // before the first try_acquire
ctx.set_protected_units(n);    // general units unleased work may not touch
```

- `set_control_units` grows only into units that are neither reserved nor busy, and shrinks only
  down to the control units that are running. It returns the size in force. Call it again from
  an `execution_returned()` subscription to finish a resize that could not complete.
- With a pool of 0, metadata still runs: it takes a free general unit like unleased work. It is
  then behind whatever holds those units, which is the case the pool exists to prevent.
- REST applies its own rule to that overflow: control-plane work holds at most half of the
  connections while data waits. The pool itself is never subject to it.
- A unit that stands for something that went out of service (a GPU slot whose last use cannot be
  shown to have ended) is taken out with `execution_ledger::retire`. `units` shrinks, the lease
  that held it shrinks with it, and waiters are told.

## Order within a driver

| Driver | Order of one turn |
|---|---|
| REST worker | retries that came due; leased reads on their lease's connections; metadata on the pool, then on free unreserved connections; unleased reads and the legacy backlog in turn |
| io_uring ring, cuFile lanes (`driver_core`) | leased; metadata; unleased in arrival order; unleased `speculative` in arrival order |

Leased work waits only for the units of its own lease. Unleased `speculative` work on a
`driver_core` context runs on what every other queue left idle. REST does not order unleased
speculative reads behind other unleased reads.

## The contexts of each backend

`ioctx::rx_contexts()` and `tx_contexts()` return one context per physical driver. Each pointer
keeps the `ioctx` alive, so the `ioctx` must be owned by a `shared_ptr`. `capacity()` names the
GPU and NUMA node of the driver, `capabilities()` what it reads into. A backend without a
complete leased path returns none.

| Backend | Unit | Context | Configuration |
|---|---|---|---|
| REST | connection | `rest_reactor::rx()` / `tx()`, one ledger for both | `metadata_connections`, `exec_target_bytes`, `exec_max_gap_bytes`, `write_split_bytes`, `max_write_connections` |
| Local io_uring | ring operation | `uring_reactor::rx()` / `tx()`, a ring of their own | `exec_queue_depth`, `exec_metadata_units`, `exec_target_bytes`, `exec_max_gap_bytes` |
| cuFile | lane | `cufile_reactor::rx()` / `tx()` into device memory, `host_rx()` / `host_tx()` into host memory | `exec_lanes` |

REST. A read receives straight into the attached spans and is cut into GETs from what its lease
holds. A gap of at most `exec_max_gap_bytes` is bridged into the request's scratch. A request
without scratch is never bridged. A read whose every range lies in the footer stash completes
inline, without a connection. Signing, TLS, retries, the stale-connection retry and the ETag
precondition stay in the reactor.

REST writes. `tx()` writes host storage to an object opened with `open_io_object_for_write`
(an S3 upload: single PUT or multipart). One physical operation is one part of the upload
(`write_split_bytes`): an extent is cut at the object's part boundaries, a whole part is sent
from the extent's storage and anything else is assembled in a part buffer of the context's host
resource. Every S3 call of the request (CreateMultipartUpload, UploadPart, PUT,
CompleteMultipartUpload) holds a unit of its lease while it holds a connection. `flush` commits
the object after the last piece; nothing is visible in the store before that, and a request with
no extent only commits. `rx()` and `tx()` of a reactor share its ledger, so a lease reserves
connections whichever direction it is used in, and shutting either down closes both. Unleased
writes (`submit_unleased`, and the managed `ioctx` write calls) are held to
`max_write_connections`. A request the worker has taken is not cancelled: its pieces finish and
the result says which extents are in the upload. Device sources are refused with
`not_supported`. See `rest-transport.md`, "Writes".

Local io_uring. The contract runs on a dedicated ring with its own driver thread, created at the
first `warmup`, `warm` or submission. Legacy traffic stays on the reactor's ring and never shares
a queue with it. There is no staging: an operation whose offset, length and addresses are block
aligned uses the `O_DIRECT` descriptor, anything else the page cache. The reactor's `shutdown`
stops the context, and it is usable again afterwards.

cuFile. A lease reserves lanes and, with `execution_request::device_slots`, slots of the GPU's
registered arena. The arena is the one the reactor's own lanes use, through one `arena_slots`
ledger: a reserved slot is out of their reach and a slot they hold is not reservable.
`checkout_slots(lease, n)` hands slots out as `owned_span`s and never waits. One operation fills
one span with one call, so there is no gather and no gap fusion. A file cuFile could not register
is refused with `not_supported`: read it through `host_rx()` into host storage and copy. `ioctx`
lists, per reactor, the device context and then the host context.

Completion callbacks run on the driver's thread (REST worker, ring driver, lane) or, for device
reads, on the copy engine's completion thread. Keep them short and never block in one.

## Default staging and copies

`managed_reader` reads for a caller that supplies no storage. It backs `floor_windows` windows
when it is built and keeps them, so HOST pressure later cannot shorten a read. A read larger than
one window advances window by window and never needs a second window to finish the first.
`close()` waits out a turn on another thread, after which nothing is submitted.

A context with a direct path (`io_capabilities::alignment` above 1) gets the aligned layout:
each block holds a block-aligned file window, so every operation takes the direct path. Two
ranges at most `aligned_gap_bytes` apart share a window. Extents then hold more than the wanted
bytes, so copies take the logical intersections (`plan_copies`), never whole extents.

`make_cuda_copy_engine` queues one batch of copies per request on the request's stream and one
completion event. It makes no CUDA call before the first device copy. The stream must be
resolved by the submitter. A copy whose state CUDA cannot report stays pending with its sources
alive; after `undecided_timeout` it fails and the sources are quarantined, never returned to
their pool.

`host_block_pool` (outside the umbrella) is a `storage_pool` over the fixed-size HOST resource.
Under pressure a checkout comes back short or empty, never blocked.

## The managed ioctx path

`ioctx::enable_managed_execution(config)` is opt-in. Without it every call runs on the reactors
as before. With it, `host_device_readv_async_io` hands a request to the contract when every slice
is a plain read with caller memory on exactly one side (contiguous host, scattered host
fragments, or device with no host buffer) and carries no completion of its own. Anything else,
including cache fills, stays on the reactors.

- One `managed_reader` per host RX context. The driver is chosen by destination GPU, then by the
  hinted NUMA node, then in turn.
- `io_priority::low` runs as `speculative`, everything else as `legacy`. Reads are unleased.
- The public contract holds: ranges are clamped to the object's size, the future resolves when
  every destination is usable, a short delivery fails with `std::errc::io_error`, and a null or
  per-thread stream is resolved on the submitting thread.
- `disable_managed_execution()` and `pre_destroy()` close the readers. A waiting read fails with
  `io_exec_errc::shutdown`; a read whose copy is queued drains.

## Routes and the cuDF bridge

`read_route` (`execution/read_route.hpp`) is how a datasource reaches the context its reads were
assigned to. `datasource::bind_route(route)` forwards every read form to it, through
`route_host_read` and `route_device_read` (`execution/managed_ioctx.hpp`). A bound datasource
does not use `fs_cache`: `uses_fs_cache()` is false, `fadvise` does nothing and `prefetch_async`
reports `no_cache`. `duplicate()` does not copy the route.

The admitter implements `read_route`, or uses `leased_route`, the implementation over a
`managed_reader`, an optional lease and an optional `read_registry`:

| Extent of the read's ranges | What the read does |
|---|---|
| ready | pins it and copies from the shared block, no I/O |
| being read by another producer | joins that operation, then copies. If it failed, reads the bytes itself |
| anything else | takes the claim, so a speculative producer that had not submitted backs out, and reads the bytes itself |

A read waits for an in-flight extent only if it asked for bytes of that extent. Bytes it fetched
itself are not published to the registry. `routed_read::attached` reads straight into
caller-attached host spans (`managed_reader::read_attached`), with no staging and no copy.

`leased_route_config::resident` is the hook for a persistent cache. `fs_cache::pin_resident(obj,
ranges)` fits it: it returns the valid chunks it could pin without waiting, per extent. The read
copies from them and looks elsewhere only for the rest. A pin holds the chunk, the generation and
the cache's in-flight slot, so `shutdown_cache` waits for it.

## Scatter/gather host fragments

`host_buffer` has a fourth form: a list of `host_fragment { file, data, owner, completion }`.
Each fragment is one file range landing in one caller block, with what keeps the block alive and
a `host_fragment_completion` that settles exactly once (false if dropped unsettled).
`cache::as_host_fragment` builds one from a cache chunk.

Only the managed path serves it. A slice succeeds as a whole or not at all, a fragment past the
end of the object settles false, and the byte count is what was written into fragments. Without
the managed path the request is refused with `std::errc::not_supported` and every fragment
settles false.

## Not covered

- The legacy `fs_cache` path is unchanged: its fills run on the reactors, not through RX
  contexts, and `await_inflight_prefetch` still waits for a whole request. The routed path does
  not use either.
- `fs_cache` does not build `host_fragment` requests itself. The adapter exists; the cache's
  fill path does not call it.
- A read on a leased context does not fill `lru` blocks: there is no call that hands claimed
  cache chunks to an admitted reader and publishes them when it reports the fill. What such a
  read fetches stays in its own window. Until that exists, the cache is filled the old way
  (`fadvise`, `prepare_prefetch`, `prefetch_async` on a datasource without a route; `duplicate()`
  gives one), and routed reads meet those bytes through `resident`.
- REST has no background queue for unleased speculative reads.
- `ioctx::enable_managed_execution` reads unleased. Admission with leases is the route's side.
