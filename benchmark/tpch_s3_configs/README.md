# TPC-H S3 experiments: configurations

The settings the scan and spill experiments ran with, on a g7e.12xlarge (2x RTX PRO 6000, 48
vCPUs on 24 cores, one ENA NIC rated 400 Gbps) in eu-west-2, against
`s3://sae-dataproc-aws-dev-sirius-scratch-eu-west-2/datasets/tpch_sf{3000,10000}_regenerated`
(uncompressed parquet).

| script | what | measured |
|---|---|---|
| `scan_sf3000.sh` | scans of warm data: 8 threads/GPU, a driver each, 256 connections, 4 MiB x 64 staging slots (256 MiB per driver, 4 GiB in all) | queries 1,5,6,7,18,21 on 2 GPUs: 30.1-30.9 GiB/s io, 27.7-27.9 decode |
| `scan_sf10000.sh` | scans of cold data, and as good on warm: 24 threads/GPU on 8 drivers, 256 connections, 4 MiB x 128 slots (512 MiB per driver, 8 GiB in all) | SF10K: 30.0 io, 28.1 decode; SF3K: 28.8 io |
| `spill.sh` | spills: GPUs filled to 75 % with q1 tables, converted to host tables, PUT as 1-16 MiB objects over plain HTTP, 1/4/8 writer threads per GPU x 64 connections | 8 threads/GPU, 16 MiB PUTs: 44.6-46.1 GiB/s steady, 46.3 best second; ~3.5 GiB/s per writer thread |
| `nic_queues.sh 8\|16` | NIC queue layout: 8 for scans, 16 for spills | |
| `system_check.sh` | prints the settings below | |

Each script takes `BUILD`, `DATASET`, `PROFILE`, `N_GPU`, `MODE` / `QUERIES` (scans) and
`PUT_SIZES` / `WRITER_THREADS` / `SPILL_URI` (spill) from the environment and passes extra
arguments through. A first run with `DATASET=s3://...` builds the profile; credentials come from
`AWS_*` or `aws configure export-credentials` (the instance role).

## Host settings

Left as found, except the NIC queues:

| setting | value |
|---|---|
| `tls` module | loaded (`/etc/modules-load.d/tls.conf`); cuCascade installs the kTLS keys itself |
| congestion control / qdisc | `bbr` / `fq` (under `mq`, one per TX queue) |
| `tcp_rmem` / `tcp_wmem` | `4096 131072 16777216` / `4096 65536 16777216` |
| `tcp_mem` (pages) | `524288 1048576 2097152` |
| `rmem_max` / `wmem_max` | 64 MiB / 64 MiB |
| `tcp_notsent_lowat` / `tcp_limit_output_bytes` | 128 KiB / 4 MiB |
| `tcp_slow_start_after_idle` / `tcp_mtu_probing` | 0 / 1 |
| `netdev_max_backlog` / `netdev_budget` | 30000 / 600 |
| MTU, RX ring, TX ring | 9001, 8192, 1024 (the maxima) |
| TSO | off, fixed (ENA has none): GSO segments in software |
| GSO, GRO, TX checksum, scatter-gather | on |
| NIC queues | **8 for scans** (IRQs on 0-7), **16 for spills** (8-15 on 24-31); see below |
| open files | 524288 |
| `init_on_alloc` | on (kernel default): zeroes every page the send path allocates |

Per socket, set by the benchmarks: `SO_RCVBUF` 256 KiB on reads, `SO_SNDBUF` autotuned on
writes, connections with an effective MTU under 8000 dropped (`--min_mtu 8000`).

NIC queues: transmits run in the softirq of the CPUs that take the ACKs. With 8 queues those 8
CPUs sit at 80 % in ksoftirqd and cap spills at 25-28 GiB/s; 16 queues reach line rate. Scans
were 25.6-28.2 GiB/s with 16 queues against 29.9-30.2 with 8. RFS on 8 queues gave spills
37.5-40 GiB/s steady.
