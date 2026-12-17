# REST (S3) transport: reads and writes

The REST backend (`rest_ioctx` / `rest_reactor`, `s3://` paths) runs on its own io_uring HTTP/1.1
transport; libcurl is gone. The design is a dedicated HTTPS transport plus an S3 reactor
(measured faster than the libcurl stack and than #221's pool), wired to cuCascade's TLS layer
(`include/cucascade/io/tls`, `src/io/tls`), HTTP codec (`src/io/rest/http`), authorizers and
reactor contract.

## Migrating from the libcurl reactor and kvikIO

Check these before upgrading a deployment that used the removed paths. `rest.*` below is
`io_config::rest` (`rest::config`).

- **io_uring is mandatory.** There is no fallback transport. Each reactor creates its ring when
  its worker starts; when `io_uring_queue_init` fails (no io_uring in the kernel,
  `kernel.io_uring_disabled`, a seccomp profile that blocks `io_uring_setup`, as some container
  runtimes' defaults do) the reactor logs `rest_reactor rest-<i>: cannot start: rest transport:
  io_uring_queue_init: <errno>` and stops accepting work: queued reads fail with that error, later
  reads are cancelled, and blocking control-plane calls (the HEAD of an open, LIST) run on a private
  helper whose ring fails the same way, so they throw. The local-file path (`uring_ioctx`) already
  required io_uring.
- **No proxies.** Connections go straight to the endpoint's resolved addresses. The proxy
  environment variables libcurl honoured by default (`http_proxy`, `HTTPS_PROXY`, `ALL_PROXY`,
  `NO_PROXY`, ...) are ignored, there is no HTTP `CONNECT` tunnelling and no proxy setting. A
  deployment behind an egress proxy needs a direct route to the object store (e.g. a VPC endpoint).
- **kvikIO is removed.** `io_backend::kvikio`, `io_config::kvikio`, `io_context_type::kvikio` and
  the kvikIO link dependency are gone. `io_backend::native` routes local files to `uring_ioctx`
  (device reads through pinned bounce staging; no GDS path) and `s3://` objects to `rest_ioctx`;
  `io_backend::cufile` routes local files to the cuFile / GPUDirect Storage backend instead (see
  [cufile-gds.md](cufile-gds.md)). The datasource registry has no catch-all any more: a
  path neither claims (not a regular local file, not `s3://`) resolves to no backend
  (`io_context_registry::lookup_path` returns `std::nullopt`) instead of falling back to kvikIO.
- **AES-GCM cipher suites only by default.** `rest.tls.ciphersuites` (TLS 1.3,
  `TLS_AES_128_GCM_SHA256:TLS_AES_256_GCM_SHA384`) and `rest.tls.cipher_list` (TLS 1.2, ECDHE
  with AES-128/256-GCM) are set explicitly, where the libcurl stack set no cipher list and took
  libcurl's broader defaults; `rest.tls.min_version` is TLS 1.2. An endpoint that offers only
  ChaCha20-Poly1305, CBC or non-ECDHE suites fails the handshake. Both strings take OpenSSL
  syntax and can be widened, but only AES-GCM runs on kTLS or the built-in record layer: any other
  suite runs on OpenSSL's own record layer (`rest.tls.ktls = prefer`, counted in
  `ktls_fallbacks`) or fails with `ktls_unavailable` (`require`).
- **Generic TLS handshake failures are retried.** Any handshake failure other than certificate or
  host-name verification is `tls_handshake_failed`, retried like libcurl's `SSL_CONNECT_ERROR` was:
  a fresh connection per attempt with backoff, up to `rest.max_retry_attempts` (10). That includes
  deterministic failures (no shared cipher suite or protocol version), so with the narrower
  defaults above a mismatched endpoint fails only after the whole retry budget, with a warning
  per attempt and a final `exhausted retries (TLS handshake failed)`. Verification failures
  (`tls_verify_failed`) and `ktls_unavailable` are final.
- **Data GETs need `Content-Length`.** A 2xx data or footer-probe GET whose body is chunked or
  close-delimited fails at once with `http_unsupported_framing` and is not retried; libcurl
  decoded such bodies. S3, MinIO and Ceph always send `Content-Length`; CloudFront, S3 Object
  Lambda and some gateways or proxies may not. There is no setting to accept them. LIST pages may
  still be chunked.

## Layers

| Layer | Where | Role |
|---|---|---|
| `rest_ioctx` | `src/io/rest/rest_ioctx.cpp` | pool sizing and placement (`plan_rest_pool`), dispatch fan-out, warm-up rate limit, LIST, batched footer resolve, `stats()` |
| `rest_reactor` + `reactor_worker` | `src/io/rest/rest_reactor.cpp` | one worker thread: two-tier request queue (demand before prefetch), control-plane queue (HEAD, footer probe, LIST, warm-up), adaptive physical GET planner, retries, staged device copies |
| `uring_transport` | `src/io/rest/net/uring_transport.{hpp,cpp}` | one ring, `max_connections` slots, one keep-alive connection per slot, the HTTP exchange state machine |
| `tls_stream` / `tls_support` | `src/io/rest/net/tls_stream.{hpp,cpp}` | after the handshake: kTLS, or the user-space record layer (ciphertext ring + `tls::record_opener` / `record_sealer`) |
| `dns_resolver` | `src/io/rest/net/dns_resolver.{hpp,cpp}` | resolver thread shared by the pool: TTL, refresh-ahead, round robin, benching |

Blocking control-plane calls (`head_object`, `fetch_footer_suffix`, `list_page`,
`resolve_footer_batch`) go to the least-backlogged reactor of the pool, ties rotated across calls
(`rest_ioctx::control_reactor`). They run on that reactor's own connections while its worker
accepts work; before the pool is started, after it stopped, or when called from a reactor thread,
on a private transport on a short-lived helper thread. io_uring never runs on the caller's thread.

## Transport

- Slots: at most one primary SQE and one cancel SQE per slot; a slot completes only after both
  CQEs are reaped. `queue_depth >= 2 x max_connections`.
- Connect: `IORING_OP_CONNECT` over the resolved addresses (IP literals bypass DNS; a failed
  address is benched and the next one tried), `connect_timeout` bounds TCP + TLS. Socket
  options: `TCP_NODELAY`, `SO_KEEPALIVE` (`keepalive_idle_s` 60, `keepalive_interval_s` 60,
  `keepalive_count`), optional `SO_RCVBUF` / `SO_SNDBUF`, `SO_BUSY_POLL`, `TCP_USER_TIMEOUT`.
- `min_mtu` (0 = off): right after the TCP connect, effective MTU = `TCP_MAXSEG` + 40 (IPv4) /
  60 (IPv6) + 12 with TCP timestamps; below `min_mtu` the connection is reset and the next address
  tried, up to `mtu_reject_max_attempts` per request, then accepted (`mtu_fallbacks`).
- Every close is an RST (`SO_LINGER {1, 0}`, `close_with_rst`), so nothing lingers in TIME_WAIT.
- TLS: the TLS layer's non-blocking handshake (readiness through `IORING_OP_POLL_ADD`), then per
  `tls.ktls`: kTLS RX+TX installed by cuCascade (plain SEND / RECV; a `-EIO` receive is drained
  with a `TLS_GET_RECORD_TYPE` cmsg and handled by `tls::ktls::on_control_record`: tickets
  skipped, TLS 1.3 KeyUpdate re-keyed on Linux >= 6.14, otherwise the connection is retired and
  the request retried); else (`prefer`) the user-space record layer, counted in
  `ktls_fallbacks`; `require` fails with `ktls_unavailable`. `recv_placement` puts kTLS receives
  on io-wq (`iowq`, or `automatic` on EC2 by DMI vendor). `max_connection_bytes` retires a
  connection at check-in (KeyUpdate guard).
- HTTP/1.1: heads written by the codec's `request_head` (authorizer headers verbatim, then
  `Range`, then `If-Match` for a strong ETag), parsed by `response_parser` through the slot's
  `receive_buffer_bytes` scratch. Data GET bodies go straight into the destination iovecs
  (`max_recv_iovecs` per `recvmsg`). 2xx GET bodies must be `Content-Length`-framed: a chunked or
  close-delimited data or footer GET body (CloudFront, S3 Object Lambda, some proxies) fails at
  once with `http_unsupported_framing` and is not retried. libcurl decoded these; S3, MinIO and
  Ceph never send them. LIST pages are decoded when chunked; a close-delimited body never counts
  as complete. Error bodies up to 64 KiB are drained (the connection is kept), larger ones close
  the connection; their bytes never reach the destination. The S3 `<Code>` of a drained error
  body is extracted into `response_meta::amz_error_code`, and `exchange_result::error_body_complete`
  says whether the body was drained to its end.
- Generic exchange: `submit(slot, exchange)` with an optional request body (fixed iovecs or a
  generator, at most 64 iovecs per SENDMSG) and optional `Expect: 100-continue`. With
  `continue_timeout` the held body goes out anyway when no interim or final response arrived in
  time (a server that ignores `Expect`; curl's 1 s default): the wait is a `POLL_ADD` that the
  deadline cancels, so a TLS stream's receive state is never disturbed.
  `exchange_result::request_sent` is set once the head and the whole body were written; with
  `!response_started` and an error the server may have acted on a request whose answer was lost.
  On the user-space TLS path a body is sealed `stream_options::tx_batch_records` (16) records
  per SEND.
- Time bounds: data GETs use the stall detector (fail when fewer than
  `stall_speed_limit_bytes x stall_time_s` bytes moved during the last `stall_time_s`; request
  body bytes sent count as well as response bytes received, so an upload is never cancelled
  while it is still sending: curl's low-speed check measures either direction); control-plane
  requests use `request_timeout_s` (curl's LOW_SPEED vs TIMEOUT rule).

## Pool behaviour (libcurl parity)

1. A pooled connection is reused only while idle for less than `conn_max_age` (20 s) and when a
   zero-timeout poll finds it quiet (TLS control records that arrived while idle are consumed
   first); otherwise it is closed and replaced in its slot when a request needs it. No sweeps.
2. A request that fails on a reused connection before any response byte is retried once on a
   fresh connection without counting against `max_retry_attempts`.
3. `rest_ioctx::warmup(bucket)` is rate-limited to once per `conn_max_age` per bucket; each
   reactor then runs one zero-key `ListObjectsV2` exchange per idle slot on a fresh connection.
   Failures are logged at debug and never fail a read.
4. TCP keepalive and `TCP_NODELAY` are on.
5. Nothing is sent while idle unless `upkeep_http1` is on: then one zero-key LIST per idle
   connection every `upkeep_interval`, staggered across the interval. (A bucket HEAD would need a
   signer for an empty key, which `sigv4_authorizer` refuses.)
6. No mass reconnects: not after warm-up, not at a query's end, not on a DNS refresh (new
   addresses serve new connections only).

## Scheduler

`physical_ranges(slice, dynamic_segment_target(backlog, free_connections))` with
`min_segment_bytes` (4 MiB) and `max_segment_bytes` (16 MiB); an fs_cache fill keeps whole chunk
fills.

With `fuse_cache_reads` (on by default) the cache hands over a run of adjacent chunks as one
slice instead of one slice per chunk (`io_context::read_fusion`), and a device read that misses
the cache carries the destinations of neighbouring ranges in one slice (`d_parts`). Such a slice
names the chunk size as its smallest read, so the GET size follows the backlog per free
connection from one chunk up to `max_segment_bytes`: with connections to spare every chunk and
every range still gets its own GET, and as they run short the reads grow and the bytes between
ranges up to `merge_max_gap` apart are fetched and dropped instead of costing a round trip. A
run is never fused across a resident chunk, or between chunks that have cache buffers and reads
that do not. Completion rules: Content-Range start and total checked on a 206; a 200 is accepted only
for a whole-object range ("server ignored Range" otherwise, final); short reads, transport
failures and HTTP 408/429/500/502/503/504 retry with exponential backoff and jitter or a numeric
Retry-After, up to `max_retry_attempts`; 403 re-signs up to `max_auth_retry_attempts` attempts;
412 or a different ETag on a conditional read is `object_changed_error`. Device destinations
stage through pinned blocks of the context's host memory resource, copied per block on the
slice's stream (`cudaStreamLegacy` when the handle is null) with the destination device
current; the slot is held until the copy lands (`hold_slot_during_copy`).

Staging comes from a per-worker `staging_arena` (`src/io/rest/staging_arena.hpp`), a cache of
whole blocks in front of the host resource that only its worker touches (no lock, no atomic and
no heap allocation to take or return a lease). Per connection it keeps a floor
(`staging_floor_bytes`, 1 MiB), taken when the worker starts and never returned; grows on demand
to `min_segment_bytes`, which it keeps; and holds at most `max_segment_bytes`, returning what is
above `min_segment_bytes` when another reactor is short (below), when it has not needed that
much over the last two 500 ms windows, when the worker has been idle for 200 ms, or on
`rest_ioctx::trim_staging()` (which goes down to the floor). `staging_max_bytes` lowers the
most a connection may hold; at the floor an arena is its floors and nothing else, so the
reactors' share of the host resource is fixed (a REMOTE spill context does this to keep its part
buffers' share apart, remote-tier-design.md). Arenas do not hand blocks to each
other; they share through the host resource. A reactor whose growth is refused bumps a counter
in the shared `reactor_context`, and every other reactor of the pool, at its next lease or loop
pass, returns the blocks it has free above `min_segment_bytes` (not those in use, and it keeps
growing when it needs to), so memory one reactor is not using reaches the one that is short. A GET is given
its staging together with its connection, so it always gets at least the floor. When it gets
less than its segment it fetches what fits and the rest of its range is queued as the next GET
(`staging_splits`): staging never stalls a reactor and never fails a request. While the host
resource is short a worker stops asking it (backoff, 2 to 64 ms) and shares what it holds
evenly between its connections. A retried GET returns its staging for the backoff and takes it
again when it runs. With `hold_slot_during_copy` off, a copy leaves its connection only when
the arena can cover that connection's floor again. A host resource that cannot cover the floor
of every connection at start runs the worker on the connections it covers (an error is logged);
one that cannot cover a single connection keeps the worker from starting.

Control-plane jobs go ahead of fresh
reads, but while reads wait they hold at most half of the connections and take at most that many
free slots in a row (on one connection the two alternate). Work queued during a loop pass (a
retry due now, a control job, a request that arrived meanwhile) starts in the same pass; the
loop blocks only when nothing is
runnable (`epoll_pwait2` over the wake-up eventfd, the retry timerfd and the ring fd, or
`io_uring_submit_and_wait_timeout` with `wait_mode = uring`).

## Writes

S3 writes run on the same reactors and connections as reads (sources:
`src/io/rest/rest_reactor_write.cpp`, `src/io/rest/write/`, `src/io/rest/s3/multipart.*`). The
transport-agnostic `s3::upload_state` of each object decides; the worker moves bytes and settles
every claim exactly once.

- **Open:** `create_or_truncate` (default) starts a new upload; `create_new` adds
  `If-None-Match: *` to the final PUT or CompleteMultipartUpload (412 -> `std::errc::file_exists`);
  `create_or_open` and `open_existing` fail with `not_supported` (an S3 object cannot be modified
  in place). `size_hint` raises the part size when `write_split_bytes x 10000` is too small. No
  request is sent at open.
- **Parts:** part size `P` = `write_split_bytes` (16 MiB, in [5 MiB, 5 GiB], rounded down to the
  write granule); templated_ioctx and `rest_ioctx` cut every write slice at its multiples, so a
  write operation never spans two parts. Part `k + 1` holds bytes `[kP, (k+1)P)`.
  - A host slice covering a whole part is uploaded straight from the caller's buffer (UploadPart);
    the write completes when S3 answered.
  - Anything else is copied into the part's buffer: a memcpy on the worker (at most one part per
    write, about 1-2 ms per 16 MiB, which the loop pays), or a D2H on the caller's stream for a
    device source (an event polled like the H2D copies of reads; no connection is held). Part
    buffers come from the context's host memory resource (pageable memory without one), beside
    the staging arenas of the reactors, never out of them: the staging floor of every connection
    stays with the reads, which therefore never wait for a part buffer. When the resource is
    short, the worker gives back what its arena holds free above the floor, tells the other
    reactors of the pool to do the same (the staging pressure counter) and asks once more. If
    there is still none, the write parks while write work of the reactor (calls, D2H copies) is
    in flight and retries when it settles or a buffer is released (on any thread; the release
    wakes the loop); with nothing in flight it fails with `rmm::out_of_memory`, which the engine
    retries. A partly written part keeps its buffer until the flush. The loop never blocks while
    a write call could start. The write that completes a part's coverage uploads it and completes
    when S3 answered, so upload errors surface on a write.
  - The UploadId is created lazily by the first part upload. CreateMultipartUpload is never re-sent
    once it went out whole and its answer was lost (the orphan it may have created would be
    invisible to the abort); a status answer, a refused connection and a pooled connection that
    died before any response byte (the free stale retry: the request was not read) are retried.
- **Flush (= commit):** one flush slice on the least-backlogged reactor. Waits for the writes and
  uploads in flight (writes meanwhile fail with `device_or_resource_busy`), uploads the remaining
  parts (the last with its real size; gaps zero-filled; a never-written part as zeros from a
  static 1 MiB zero block, in windows of 64 iovecs), then CompleteMultipartUpload; an object of
  at most one part that was never uploaded is one PUT (an empty object: `Content-Length: 0`).
  After a commit `flush` is a no-op and writes fail with `bad_file_descriptor`; after a failed
  flush the upload stays usable (flush again). Destroying an uncommitted object that has an
  UploadId aborts it (AbortMultipartUpload through a live reactor of the ioctx; dropped when none
  runs: bucket lifecycle rules collect it).
- **Requests** (`s3_call`, each with its own retry envelope; signed afresh per attempt through
  `authorize_request`, bodies `UNSIGNED-PAYLOAD`): PUT and UploadPart are data plane (stall
  detector, both directions; 403 re-signed up to `max_auth_retry_attempts`; ETag required);
  CreateMultipartUpload and AbortMultipartUpload use `request_timeout_s`;
  CompleteMultipartUpload uses `complete_timeout_s` (300 s: S3 may assemble for minutes while it
  trickles whitespace). Transport errors and 408/429/500/502/503/504 retry with backoff up to
  `max_retry_attempts`; a pooled connection that died before any response byte gets the free
  stale retry. A `200 OK` whose body is an S3 `<Error>` re-sends Complete up to 3 times; a 2xx
  Complete without a `CompleteMultipartUploadResult` fails (never a false success). Create,
  Complete and Abort are final on 403. A 409 `ConditionalRequestConflict` on a conditional
  commit is retried. AbortMultipartUpload is one attempt, without the stale retry (best effort).
- **Never a false commit:** the object remembers (across flushes) that a commit request (PUT,
  Complete) of it went out whole and lost its answer. A conditional (`create_new`) PUT or
  Complete that then answers 412 reports `errc::io_error` ("commit outcome unknown"), not
  `file_exists`: the key may be ours. A Complete answered 404 `NoSuchUpload` after such a lost
  answer is checked with one HEAD: the commit succeeded when the object's ETag is
  `md5(concat(binary part MD5s))-N` of the recorded part ETags; otherwise (or when a part ETag is
  not a plain MD5: SSE-KMS / SSE-C) the flush fails with "commit outcome unknown". Without a lost
  answer the upload is gone (aborted, expired): the 404 fails the flush.
- **Failed requests and connections:** any transport error closes the connection with an RST
  (never reused; S3 drops a partial request). A mid-body failure is retried on a new connection.
  With `expect_continue` the body goes out only after `100 Continue` (or after
  `continue_timeout`, 1 s, when the server ignores `Expect`), so an early 4xx / 5xx costs no body
  bytes and keeps its Retry-After.
- **Scheduling:** writes and reads share the reactor's connections, and every S3 call takes an
  execution unit of the reactor's ledger for as long as it holds a connection, as a GET does. A
  call of a managed write (`ioctx::host_write`, `flush`, ...) is unleased work of the general
  pool; `max_write_connections` (0 = all) caps the connections such calls hold at once. A call
  of a write submitted on a lease (below) runs on that lease's units and is bounded by them
  alone. Write and flush requests have their own intake.
  Writes of one object may run on several reactors (fan-out); work parked on an object (parts
  waiting for the UploadId, a flush waiting for in-flight writes) is released by a settlement on
  any reactor: the settling reactor runs its own in that pass and hands the rest back to the
  reactors that parked them (an intake queue and an eventfd wake), which start them in the pass
  that wakes them, so the parts of a burst upload on the reactors they were dispatched to. The
  abort of an object destroyed uncommitted is posted to a running reactor as a control job.
  Shutdown waits for D2H copies in flight, then cancels the writes (`operation_canceled`)
  without sending them.
- **Execution contract:** `rest_reactor::tx()` is the reactor's connections as a `tx_context`
  (`ioctx::tx_contexts()` lists one per reactor). It shares the ledger of `rx()`: a lease taken
  through either reserves connections for both directions, and `shutdown()` of either closes
  both. `submit(lease, tx_request)` takes an object from `open_io_object_for_write` and extents
  of host storage; an extent is cut at the object's part boundaries, a whole part goes out
  straight from the extent's storage (which the request keeps alive), anything else is copied
  into its part buffer. Create, UploadPart, PUT, Complete and the HEAD of a commit recovery all
  run on the lease's units. With `flush` the commit follows the last piece on the reactor that
  accepted the request; a request with no extent only commits. The result names each extent
  `valid`, `failed` or `cancelled`; `physical_ops` counts the pieces written plus the commit. A
  failed piece stops the pieces of the request that have not been sent, and the request does
  not commit. `capabilities()`: `tx_host` only (device sources are refused with `not_supported`;
  use the managed path, which stages them), one operation is one part (`target_op_bytes` =
  `max_op_bytes` = the part size). `cancel()` drops a request the worker has not taken yet; one
  it has taken runs to its end. `submit_unleased` runs the same request on the general pool,
  under `max_write_connections`.
- **User-space TLS:** bodies are sealed 16 records (256 KiB) per SEND (`tx_batch_records`).
  kTLS sends straight from the body iovecs.
- **Delete:** `ioctx::remove_io_object[_async]` maps to `DeleteObject` (`DELETE /bucket/key`), a
  control job on the ioctx's control reactor signed from its request spec like
  AbortMultipartUpload, retried with `max_retry_attempts` (403 final). 2xx is success; so is a
  404 `NoSuchKey`, or a 404 without a code whose error body was read to its end (the key is gone,
  also while the reactor stops); another 404 (e.g. `NoSuchBucket`) fails, and a 404 whose error
  body was cut or not drained is retried like a transport error. On the reactor's ledger a
  delete someone waits for is control-plane work (a metadata unit, like HEAD); `io_priority::low`
  makes it background work: unleased, never on the metadata pool, and started only when no reads
  or writes were handed out. The job owns the promise, so the
  future may be dropped; before `start()` / after `shutdown()` it runs on a private helper like
  `head_object`; a delete queued or in flight at shutdown fails with `operation_canceled`. The
  ioctx front end invalidates the path before and after, as for a write. The REMOTE memory tier
  deletes its objects this way (remote-tier-design.md); the local backends report
  `not_supported`.
- **Object:** `rest_write_object::size()` is the end of the highest byte written,
  `validation_tag()` empty until the commit and the new ETag after it; its identity is
  `opened_handle` of size 0, as for every writable object. Lifetime: flush or drop every write
  object before destroying the ioctx. One that outlives it gives back its part buffers in the
  ioctx's destructor (they belong to the context's host memory resource), then fails every write
  and flush (`operation_canceled`); its upload is not aborted.

### Zero-copy request bodies

`send_zerocopy` (off by default) sends the request bodies of plain-HTTP connections with io_uring
`SENDMSG_ZC` (`SEND_ZC` for a single buffer): the kernel builds the packets from the caller's
pages instead of copying them. A zero-copy send posts its result (`IORING_CQE_F_MORE`: a
notification follows) and, once the kernel no longer references the pages (the data is
acknowledged), a notification (`IORING_CQE_F_NOTIF`) under the same id. The transport counts the
notifications each connection awaits and parks an exchange's completion until they are in, so the
caller never gets its body back while the kernel may still read it; a parked connection is busy.
Sends smaller than `send_zerocopy_min_bytes` (64 KiB) and TLS connections copy. The pages a
zero-copy send pins count against `RLIMIT_MEMLOCK` (unless the process has `CAP_IPC_LOCK`); a send
the kernel refuses for it (`ENOMEM`) is copied instead (`zc_refused`), so the limit must cover the
bodies in flight for the zero-copy path to be taken (8 MiB is systemd's default: services need
`LimitMEMLOCK=infinity`). `max_send_iovecs` (64) is how many buffers one send call gathers, and
`notsent_lowat` sets `TCP_NOTSENT_LOWAT` per socket. `rest_driver_stats` counts zero-copy sends,
those the kernel copied after all (`IORING_SEND_ZC_REPORT_USAGE`) and those refused.

Measured with `cucascade_tpch_s3_spill_benchmark` (`benchmark/tpch_s3_configs/`) on a
g7e.12xlarge (ENA, 400 Gbps, Linux 7.0), rest_writer over plain HTTP to S3 in-region, bodies in
pinned 1 MiB host blocks, 16 MiB objects, every ETag checked against the MD5 of the bytes
(`--verify`):

| one writer thread | connections | GiB/s |
|---|---|---|
| copying | 256 | 3.85 |
| zero-copy, `notsent_lowat` 128 KiB (the system's) | 256 | 10.5 |
| zero-copy, one 1 MiB buffer per call (`max_send_iovecs 1`) | 256 | 8.6 |
| zero-copy, `notsent_lowat` 1 MiB | 256 | 20.1 |
| zero-copy, `notsent_lowat` 4 MiB | 256 | 21.3 (24 steady) |
| zero-copy, `notsent_lowat` 4 MiB | 512 | 24.9 (35 steady) |
| zero-copy, `notsent_lowat` 4 MiB | 1024 | 29.8 (46 steady) |

Two GPUs, 64 connections per writer: 4 writer threads per GPU reach line rate with zero-copy
(39.1 GiB/s, 45.5 steady) against 21 copying; copying needs 8.

- Copying, a writer thread is one CPU: 31 % copying bodies into socket buffers
  (`rep_movs_alternative`), 17 % zeroing the new pages (`kernel_init_pages`: `init_on_alloc`, on
  by default in Ubuntu's kernels). That caps it near 3.5 GiB/s whatever its connections.
- Zero-copy, the thread uses ~0.7 CPU and is bound by its connections: S3 takes a PUT stream at
  about 90 MiB/s, so throughput grows with connections until the NIC. Past ~500 connections on
  one thread the bursts cost retransmissions (6-7 % of segments).
- `TCP_NOTSENT_LOWAT` matters as much as the copy: the system's 128 KiB ends a send once that much
  is unsent, so a 16 MiB body takes many sends (and as many notifications). 1-4 MiB is enough;
  16 MiB is no better.
- Gathering a PUT's blocks into one `SENDMSG_ZC` is ~20 % faster than one `SEND_ZC` per block.
- Uploads run in the softirq of the CPUs that take the ACKs (`tcp_write_xmit`, GSO: ENA has no
  TSO). With the NIC's IRQs steered to 8 CPUs, they run at 80 % in ksoftirqd and cap writes at
  25-28 GiB/s; 16 queues (8 more on the IRQ cores' hyperthreads) reach line rate, RFS on 8 queues
  37-40 GiB/s. Reads were ~10 % slower with 16 queues.
- PUTs under 4 MiB are capped by S3's request rate on a new prefix (~4,000-4,500 PUT/s, then 503
  SlowDown), not by the transport.
- Reads have no counterpart on this NIC: receive zero-copy (`TCP_ZEROCOPY_RECEIVE`, io_uring
  zero-copy receive, devmem TCP into GPU memory) needs header/data split, which ENA lacks
  (`TCP data split: n/a`). With kTLS the decryption already writes the plaintext into the
  destination once.

## Pool size and placement

`rest_n_reactors` is the number of reactors per served GPU (default 2).
For example, setting 1 creates four reactors for four GPUs, two local to each
NUMA node when the GPUs are evenly split across two nodes. Zero uses the egress
NIC's steered IRQ CPU count, with a fallback of two workers for the pool and
a minimum of one worker per served GPU. The datasource factory supplies the
GPUs in its memory reservation manager. A worker selects its GPU at startup and
reuses events on that device. It prefers the GPU's NUMA CPUs, with an IRQ pin
when the planned IRQ CPU belongs to that mask.

Device slices fan out within their GPU's workers. Host reads can set queue
priority and a preferred NUMA node together in `io_req_hint`. Unhinted host
reads use the cache chunk's node when known, then the submitting thread's node. A remote worker becomes eligible when the
best local backlog exceeds 8 MiB plus four times its queued bytes. Unknown
locality uses ordinary backlog ranking. `fan_out` (default 2) bounds the number
of eligible workers used per group. REST, io_uring, and cuFile each accept
`config.workers`, a list of CPU masks, nice values, and scheduling policies and
priorities applied in reactor order. Short lists repeat.

Pinning does not change a reactor's priority. `raise_reactor_priority` (off by default) opts in to
raising each pinned reactor to the highest priority the process may set: `SCHED_FIFO` at the top
priority `CAP_SYS_NICE` or `RLIMIT_RTPRIO` permits, else the lowest nice value `CAP_SYS_NICE` or
`RLIMIT_NICE` permits; unpinned reactors are never raised. It is opt-in because a `SCHED_FIFO`
thread preempts every normal-class thread on its CPU with no starvation bound beyond the kernel's
RT throttling (`sched_rt_runtime_us`). The startup line reports what was applied (`prio ...`).

A pinned reactor registers its ring's io-wq affinity (`io_uring_register_iowq_aff`) as its
inherited mask minus every CPU the pool pins to. io-wq workers otherwise inherit the reactor's
single CPU, and with `recv_placement` `iowq` (`automatic` on EC2) they do the kTLS decryption, so
the whole pool would decrypt on the IRQ CPUs: on a g7e.12xlarge (8 IRQ CPUs of 48) a raw S3 read
ran at 12 GiB/s pinned without this, 32 GiB/s with it and 35 GiB/s unpinned. Raising the
reactors' priority (nice -20 or `SCHED_FIFO`, `raise_reactor_priority`) measured within noise
there.

On Linux 7.0 the registered io-wq mask only narrows: io-wq workers run on its CPUs that the
submitting thread may run on too (measured: a thread pinned to one CPU that registers all 48
gets its io-wq workers on that CPU alone), so a wider io-wq needs a wider thread mask.
`driver::thread_options::iowq_cpus` documents the same for the drivers.

`planned_reactor_cpus(n_reactors, rest_config)` returns the CPUs a pool built now would pin to,
without starting it, so an embedder can keep its own thread pools off them.

## Counters

`rest_ioctx::stats()` sums every reactor's `transport_stats`: gets, heads, bytes, retries
(transient, auth, stale), failures, passes, waits, established connections, connects,
handshakes, kTLS and user-space TLS sessions, kTLS fallbacks, reused, closed (idle / dead),
sends, receives, direct and scratch bytes, timeouts and stalls, kTLS control records, MTU
rejects and fallbacks, the smallest and largest MSS observed; for writes: PUTs and UploadParts
(and their bytes, of which zeros), creates, completes, Complete re-sends after a `200 OK` +
`<Error>`, aborts, commits and commit failures, write failures, D2H copies, part-buffer waits,
the part buffers live and the writes accepted through the TX context (`exec_writes`);
DeleteObject requests (`deletes`).
