# REST (S3) read transport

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
`rest_ioctx::trim_staging()` (which goes down to the floor). Arenas do not hand blocks to each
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

`planned_reactor_cpus(n_reactors, rest_config)` returns the CPUs a pool built now would pin to,
without starting it, so an embedder can keep its own thread pools off them.

## Counters

`rest_ioctx::stats()` sums every reactor's `transport_stats`: gets, heads, bytes, retries
(transient, auth, stale), failures, passes, waits, established connections, connects,
handshakes, kTLS and user-space TLS sessions, kTLS fallbacks, reused, closed (idle / dead),
sends, receives, direct and scratch bytes, timeouts and stalls, kTLS control records, MTU
rejects and fallbacks, the smallest and largest MSS observed.
