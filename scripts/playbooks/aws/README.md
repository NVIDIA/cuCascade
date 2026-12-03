<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# EC2 network tuning

`network.yml` applies the network-only tuning from the bootstrap playbook: TCP
socket buffers, `fq` as the default queuing discipline, BBR congestion control,
and kernel TLS support. It resizes RX/TX rings on ENA interfaces, can enable
jumbo frames, and, for profiles with steering enabled, sets combined queue
counts and pins queue IRQs to cores on the NIC's NUMA node. Hardware limits cap
queue counts and ring sizes. A systemd service reapplies NIC settings at boot.
This playbook does not install or replace the ENA driver or run any other
bootstrap roles.

## Prerequisites

- On the controller: Ansible and the collection in `requirements.yml`.
- On the target: Linux with systemd, Python, privilege escalation, a kernel
  providing BBR, `fq`, and TLS, and `ethtool`. Setting the MTU requires `ip`
  from iproute2; the optional application CPU wrapper requires `taskset`.
- For IRQ steering, the EC2 target must be able to reach IMDSv2 at
  `169.254.169.254`. The playbook requests a short-lived token and reads
  `instance-type` directly on the target. No AWS CLI, credentials, instance
  ID, region, or `ec2:DescribeInstances` permission is needed.

Use a dedicated `aws` inventory group for SSH targets:

```yaml
aws:
  hosts:
    benchmark-1:
      ansible_host: benchmark-1.example.com
      ansible_user: ubuntu
```

From this directory:

```sh
ansible-galaxy collection install -r requirements.yml
ansible-playbook -i inventory.yml network.yml --limit benchmark-1 --check --diff
ansible-playbook -i inventory.yml network.yml --limit benchmark-1
```

On the target itself, run:

```sh
ansible-playbook -c local network.yml -e aws_network_hosts=localhost --check --diff
```

Remove `--check --diff` to apply locally. The selected target must allow
privilege escalation for writes. Check mode reads IMDSv2 and host state and
shows the plan without applying it. It cannot verify that the kernel or NIC
will accept a change.

**If IMDSv2 is unavailable or the family is unknown**, the role still applies
TCP and any selected NIC ring/MTU settings on explicitly targeted Linux hosts
with systemd. It does not change combined channels, IRQ affinity, or
`irqbalance` in this case.

## Profiles and operational notes

- See [`roles/aws_network/defaults/main.yml`](roles/aws_network/defaults/main.yml) for
  the P- and G-family profiles. For known families the planner uses, in order:
  an explicit rate in `aws_network_nic_bandwidth_gbps` (for example,
  `{ens5: 400, ens6: 200}`), the NIC's reported link speed, or an estimate for
  the exact instance size. The estimate divides the advertised instance
  bandwidth by the larger of the known network-card count and the number of
  discovered NICs, including NICs not selected for tuning. When both a link
  speed and an estimate exist, the estimate caps the link speed. When only an
  estimate exists, `aws_network_max_inferred_nic_gbps` (400 by default) caps it
  per NIC. EFA and UltraServer rack totals are not per-NIC TCP bandwidth;
  rack figures are never used for sizing. If no usable rate is known, that NIC
  is not steered.
- IRQ steering requests **two physical cores per 100 Gbps per NIC**, rounded
  up (400 Gbps requests eight). The planner uses the actual NUMA topology and
  gives each NIC a separate core pool, even when NICs share a NUMA node. Cores
  are allocated round-robin among NICs if constrained, leaving at least one
  physical core per node for applications. SMT siblings of IRQ cores are kept
  out of the application CPU set. The planner targets eight combined queues,
  or more when the IRQ core budget calls for it, capped by the NIC's reported
  maximum. NICs without usable combined channels or a known NUMA node on a
  multi-node host are not steered.
- For parallel reads up to 400 Gbps per NIC, the default TCP autotuning cap is
  16 MiB per socket in each direction, and receive buffers start at 1 MiB
  rather than growing from 128 KiB. The playbook leaves generic
  `net.core.rmem_*` and `net.core.wmem_*` limits and global `net.ipv4.tcp_mem`
  at OS defaults. If the older playbook already set these values, rerun the
  playbook to replace the drop-in, then reboot or restore the baseline values
  explicitly: removing a key from the file does not reset its live value.
- By default, every ENA interface is selected. Set `aws_network_interfaces`
  to an explicit list to limit the NICs, and set `aws_network_ring_buffer: 0`
  to leave rings alone.
- **Changing NIC queues, rings, or MTU can interrupt SSH.** Use a maintenance
  window. Set `aws_network_apply_now: false` to defer NIC changes to reboot;
  sysctls still apply immediately. When the plan pins IRQs, the playbook stops
  `irqbalance` before applying live NIC changes and disables it at boot. If
  deferring NIC changes, it disables `irqbalance` for future boots but leaves
  it running now. Changing only rings or MTU does not affect `irqbalance`.
- `fq` is the default for newly initialized qdiscs; the playbook does not
  replace the current qdisc with `tc`. BBR is the default for new connections.
- Use `cucascade-app-cpus <command> [args...]` on the instance to run a
  benchmark outside the planned IRQ CPU set. It does not reserve cores from
  other processes or move already-running workloads.
- Do not run this alongside another playbook or unit managing the same
  settings. Switching profiles does not restore old settings. To roll back,
  disable `cucascade-nic-steering.service`, remove the playbook-managed sysctl
  drop-in, restore the previous `irqbalance` configuration if it was changed,
  and reboot or reapply your baseline network settings.

## Jumbo frames

Set `aws_network_mtu: 9001` in host or group vars to enable jumbo frames on the
selected NICs. The default is `0` (leave the MTU unchanged); use `1500` to set
standard Ethernet MTU explicitly. Confirm the full traffic path supports the
chosen MTU, especially if the host uses an internet gateway, VPN, or tunnel.
To try it on one host, start with:

```sh
ansible-playbook -i inventory.yml network.yml --limit benchmark-1 \
  -e aws_network_mtu=9001 --check --diff
```

Remove `--check --diff` to apply. The steering script checks the current MTU,
changes it only if needed, and sets it after queues and rings but before IRQ
pinning. The existing systemd service reapplies it on boot. Setting the option
back to `0` stops managing the MTU; it does not restore the previous value.

## Tests

Run the tests from this directory with `python -m pytest tests` in an
environment with `ansible-core` and `pytest`.
