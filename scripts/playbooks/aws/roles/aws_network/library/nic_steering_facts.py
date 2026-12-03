#!/usr/bin/python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from __future__ import absolute_import, division, print_function

__metaclass__ = type

DOCUMENTATION = r"""
---
module: nic_steering_facts
short_description: Plan NIC queue counts, IRQ CPUs and application CPUs from the host topology
description:
  - Reads the CPU, NUMA and NIC topology from sysfs and returns a plan for
    steering NIC interrupts - how many combined queues each NIC gets, which CPU
    each queue's interrupt is pinned to, and which CPUs are left for
    applications.
  - Allocates one physical core per 50 Gbps per NIC, rounded up, using only
    that NIC's NUMA node. NICs on the same node never share cores. One logical
    CPU per core handles interrupts and its SMT siblings are excluded from the
    application CPU set. At least one physical core per node stays available.
  - This module only reads state. It never changes queues, rings, MTU or affinity.
options:
  profile_known:
    description: Whether the EC2 family is known. False skips IRQ steering.
    type: bool
    default: false
  instance_bandwidth_gbps:
    description: Aggregate bandwidth estimate for the exact EC2 size. Zero is unknown.
    type: float
    default: 0
  family_max_gbps:
    description: Optional upper bound on instance bandwidth, not an estimate for smaller sizes.
    type: float
    default: 0
  network_cards:
    description: Expected number of NICs, if known, for dividing the aggregate bandwidth.
    type: int
    default: 0
  max_inferred_nic_gbps:
    description: Cap per-NIC bandwidth inferred from the instance aggregate without a link speed.
    type: float
    default: 400
  nic_bandwidth_gbps:
    description: Explicit per-interface bandwidth overrides, in Gbps, for known families.
    type: dict
    default: {}
  ring_buffer:
    description:
      - Requested rx/tx ring depth, reported per NIC. The NIC maximum is applied
        when the rings are set, not here.
    type: int
    default: 0
  mtu:
    description:
      - Requested MTU in bytes, from 1500 to 9001 inclusive.
      - V(0) leaves the interface MTU unchanged.
    type: int
    default: 0
  driver:
    description:
      - Kernel driver that selects which NICs are planned, for example V(ena).
    type: str
    default: ena
  interfaces:
    description:
      - Interface names to plan. Empty plans every interface using O(driver).
    type: list
    elements: str
    default: []
  sysfs_root:
    description:
      - Where sysfs is mounted. Only useful for tests.
    type: path
    default: /sys
attributes:
  check_mode:
    description: Can run in check_mode and return changed status prediction without modifying target.
    support: full
  diff_mode:
    description: Will return details on what has changed (or possibly needs changing in check_mode), when in diff mode.
    support: none
  facts:
    description: Action returns an C(ansible_facts) dictionary that will update existing host facts.
    support: full
requirements:
  - ethtool, to read each NIC's maximum queue count (optional)
author:
  - Amin Aramoon (@aminaramoon)
"""

EXAMPLES = r"""
- name: Plan IRQ steering for a 400 Gbps instance
  nic_steering_facts:
    profile_known: true
    instance_bandwidth_gbps: 400

- name: Show the plan
  ansible.builtin.debug:
    msg: >-
      {% for nic in ansible_facts.nic_steering.interfaces %}
      {{ nic.name }}: {{ nic.queues }} queues on CPUs {{ nic.irq_cpus }};
      {% endfor %}
      applications on {{ ansible_facts.nic_steering.app_cpuset }}
"""

RETURN = r"""
ansible_facts:
  description: Facts set by this module.
  returned: always
  type: complex
  contains:
    nic_steering:
      description: The plan.
      returned: always
      type: dict
      contains:
        steering:
          description: Whether IRQ steering is planned at all.
          type: bool
        interfaces:
          description:
            - One entry per planned NIC with C(name), C(driver), C(numa_node),
              C(max_queues) (null when unknown), C(queues) (0 = leave alone),
              C(ring), C(mtu) (0 = leave alone), the estimated C(bandwidth_gbps)
              and C(bandwidth_source), C(irq_cores), and C(irq_cpus) (the CPU
              for each queue, in queue order).
          type: list
          elements: dict
        irq_cpus:
          description: Every CPU that takes NIC interrupts.
          type: list
          elements: int
        reserved_cpus:
          description: SMT siblings of the IRQ cores kept idle.
          type: list
          elements: int
        app_cpus:
          description: CPUs left for applications.
          type: list
          elements: int
        app_cpuset:
          description: C(app_cpus) as a cpulist string, for taskset or systemd.
          type: str
          sample: 8-47
        cpus:
          description: Number of online CPUs.
          type: int
        nodes:
          description: NUMA nodes with their CPU count and planned NICs.
          type: list
          elements: dict
        warnings:
          description: Requests that could not be met as asked.
          type: list
          elements: str
"""

from itertools import repeat, zip_longest
import math
import os

from ansible.module_utils.basic import AnsibleModule


def parse_cpulist(text):
    """'0-3,8,10-11' -> [0, 1, 2, 3, 8, 10, 11]."""
    cpus = set()
    for chunk in (text or "").strip().split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            lo, hi = chunk.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(chunk))
    return sorted(cpus)


def format_cpulist(cpus):
    """[0, 1, 2, 3, 8, 10, 11] -> '0-3,8,10-11'."""
    out = []
    ordered = sorted(set(cpus))
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1] == ordered[j] + 1:
            j += 1
        out.append(str(ordered[i]) if i == j else "%d-%d" % (ordered[i], ordered[j]))
        i = j + 1
    return ",".join(out)


def _read(path, default=None):
    try:
        with open(path) as handle:
            return handle.read().strip()
    except (IOError, OSError):
        return default


def read_cpus(sysfs_root):
    """Online CPUs as dicts with cpu, node and core (package, core_id)."""
    base = os.path.join(sysfs_root, "devices", "system")
    online = parse_cpulist(_read(os.path.join(base, "cpu", "online"), ""))
    node_of = {}
    node_dir = os.path.join(base, "node")
    if os.path.isdir(node_dir):
        for entry in sorted(os.listdir(node_dir)):
            if entry.startswith("node") and entry[4:].isdigit():
                for cpu in parse_cpulist(
                    _read(os.path.join(node_dir, entry, "cpulist"), "")
                ):
                    node_of[cpu] = int(entry[4:])
    cpus = []
    for cpu in online:
        topo = os.path.join(base, "cpu", "cpu%d" % cpu, "topology")
        siblings = _read(os.path.join(topo, "thread_siblings_list"))
        if siblings:
            core = ("siblings", *parse_cpulist(siblings))
        else:
            package = _read(os.path.join(topo, "physical_package_id"), "0")
            core_id = _read(os.path.join(topo, "core_id"), str(cpu))
            core = ("topology", int(package), int(core_id))
        cpus.append(dict(cpu=cpu, node=node_of.get(cpu, 0), core=core))
    return cpus


def read_nics(sysfs_root, driver, names=None):
    """Interfaces bound to `driver` (or exactly `names`) with their NUMA node."""
    net = os.path.join(sysfs_root, "class", "net")
    nics = []
    for name in sorted(os.listdir(net)) if os.path.isdir(net) else []:
        device = os.path.join(net, name, "device")
        bound = os.path.basename(os.path.realpath(os.path.join(device, "driver")))
        if names:
            if name not in names:
                continue
        elif not os.path.exists(os.path.join(device, "driver")) or bound != driver:
            continue
        numa = _read(os.path.join(device, "numa_node"), "-1")
        speed = _read(os.path.join(net, name, "speed"), "")
        nics.append(
            dict(
                name=name,
                driver=bound,
                numa_node=int(numa),
                speed_mbps=int(speed) if speed.isdigit() else 0,
            )
        )
    return nics


def nic_rate(nic, overrides, aggregate_share, family_max, inferred_cap):
    """Use an explicit rate, a reported link rate, or a capped aggregate share."""
    name = nic["name"]
    if name in overrides:
        return overrides[name], "override"
    reported = nic.get("speed_mbps", 0) / 1000
    if reported > 0:
        limits = [rate for rate in (aggregate_share, family_max) if rate > 0]
        return min([reported, *limits]), "link_speed"
    if aggregate_share > 0:
        return min(aggregate_share, inferred_cap), "instance_estimate"
    return 0, "unknown"


def build_plan(
    cpus,
    nics,
    *,
    profile_known=False,
    instance_bandwidth_gbps=0,
    family_max_gbps=0,
    nic_count=0,
    max_inferred_nic_gbps=400,
    nic_bandwidth_gbps=None,
    ring=0,
    mtu=0,
):
    """Plan disjoint, NUMA-local physical core pools from the target topology."""
    warnings = []
    cores_by_node = {}
    for cpu in cpus:
        cores_by_node.setdefault(cpu["node"], {}).setdefault(cpu["core"], []).append(
            cpu["cpu"]
        )
    nodes = sorted(cores_by_node)
    all_cpus = sorted(c["cpu"] for c in cpus)
    aggregate_share = instance_bandwidth_gbps / max(nic_count, len(nics), 1)
    overrides = nic_bandwidth_gbps or {}
    requests = {}
    planned = {}
    for nic in sorted(nics, key=lambda n: n["name"]):
        name = nic["name"]
        node = nic.get("numa_node")
        if node not in cores_by_node:
            # Unknown locality is safe only when there is one NUMA node.
            node = nodes[0] if len(nodes) == 1 else None
        max_queues = nic.get("max_queues")
        rate, source = (0, "unknown")
        if profile_known:
            rate, source = nic_rate(
                nic, overrides, aggregate_share, family_max_gbps, max_inferred_nic_gbps
            )
        planned[name] = dict(
            name=name,
            driver=nic.get("driver", ""),
            numa_node=node,
            max_queues=max_queues,
            queues=0,
            ring=ring,
            mtu=mtu,
            bandwidth_gbps=rate,
            bandwidth_source=source,
            irq_cores=0,
            irq_cpus=[],
        )
        if not profile_known:
            continue
        if rate <= 0:
            warnings.append(
                f"{name}: no bandwidth estimate; leaving queues and IRQs alone"
            )
            continue
        if node is None or not max_queues:
            warnings.append(
                f"{name}: missing NUMA locality or combined channel support; skipping steering"
            )
            continue
        wanted = math.ceil(rate / 50)
        queues = min(max(8, wanted), max_queues)
        if wanted > queues:
            warnings.append(
                f"{name}: {wanted} IRQ cores requested but only {queues} combined channels are available"
            )
        requests.setdefault(node, {})[name] = (min(wanted, queues), queues)

    reserved = set()
    for node, nics_on_node in requests.items():
        cores = sorted(
            (sorted(threads) for threads in cores_by_node[node].values()),
            key=lambda t: t[0],
        )
        pools = {name: [] for name in nics_on_node}
        # Allocate one core per NIC per pass to avoid starving a NIC on a busy
        # node. Never reuse a core and leave the last physical core to apps.
        slots = (
            name
            for batch in zip_longest(
                *(repeat(name, want) for name, (want, _) in nics_on_node.items())
            )
            for name in batch
            if name is not None
        )
        for threads, name in zip(cores[:-1], slots):
            pools[name].append(threads[0])
            reserved.update(threads[1:])
        for name, pool in pools.items():
            want, queues = nics_on_node[name]
            if len(pool) < want:
                warnings.append(
                    f"{name}: node {node} has room for {len(pool)} of {want} requested IRQ cores"
                )
            if pool:
                planned[name].update(
                    queues=queues,
                    irq_cores=len(pool),
                    irq_cpus=[pool[i % len(pool)] for i in range(queues)],
                )

    irq_cpus = sorted({cpu for nic in planned.values() for cpu in nic["irq_cpus"]})
    app = sorted(set(all_cpus) - set(irq_cpus) - reserved)
    return dict(
        steering=bool(irq_cpus),
        interfaces=list(planned.values()),
        irq_cpus=irq_cpus,
        reserved_cpus=sorted(reserved),
        app_cpus=app,
        app_cpuset=format_cpulist(app),
        cpus=len(all_cpus),
        nodes=[
            dict(
                node=node,
                cpus=sum(1 for c in cpus if c["node"] == node),
                interfaces=[
                    n["name"] for n in planned.values() if n["numa_node"] == node
                ],
            )
            for node in nodes
        ],
        warnings=warnings,
    )


def max_combined(module, name):
    """The NIC's pre-set maximum combined queues, or None when unknown."""
    ethtool = module.get_bin_path("ethtool")
    if not ethtool:
        return None
    rc, out, _ = module.run_command(
        [ethtool, "-l", name], environ_update={"LC_ALL": "C"}
    )
    if rc != 0:
        return None
    preset = out.split("Current hardware settings:")[0]
    for line in preset.splitlines():
        if line.strip().startswith("Combined:"):
            value = line.split(":", 1)[1].strip()
            return int(value) if value.isdigit() else None
    return None


def build_argument_spec():
    return dict(
        profile_known=dict(type="bool", default=False),
        instance_bandwidth_gbps=dict(type="float", default=0),
        family_max_gbps=dict(type="float", default=0),
        network_cards=dict(type="int", default=0),
        max_inferred_nic_gbps=dict(type="float", default=400),
        nic_bandwidth_gbps=dict(type="dict", default={}),
        ring_buffer=dict(type="int", default=0),
        mtu=dict(type="int", default=0),
        driver=dict(type="str", default="ena"),
        interfaces=dict(type="list", elements="str", default=[]),
        sysfs_root=dict(type="path", default="/sys"),
    )


def run_module():
    module = AnsibleModule(
        argument_spec=build_argument_spec(), supports_check_mode=True
    )
    p = module.params
    if p["mtu"] != 0 and not 1500 <= p["mtu"] <= 9001:
        module.fail_json(msg="mtu must be 0 (unchanged) or between 1500 and 9001")
    cpus = read_cpus(p["sysfs_root"])
    if not cpus:
        module.fail_json(msg="no online CPUs found under %s" % p["sysfs_root"])
    for key in ("instance_bandwidth_gbps", "family_max_gbps", "max_inferred_nic_gbps"):
        if not math.isfinite(p[key]) or p[key] < 0:
            module.fail_json(msg=f"{key} must be a finite, nonnegative rate")
    overrides = {}
    for name, value in p["nic_bandwidth_gbps"].items():
        try:
            rate = float(value)
            if not math.isfinite(rate) or rate <= 0:
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            module.fail_json(
                msg=f"nic_bandwidth_gbps[{name!r}] must be a finite, positive rate"
            )
        overrides[name] = rate

    available = read_nics(p["sysfs_root"], p["driver"])
    nics = (
        read_nics(p["sysfs_root"], p["driver"], p["interfaces"])
        if p["interfaces"]
        else available
    )
    if p["profile_known"]:
        for nic in nics:
            nic["max_queues"] = max_combined(module, nic["name"])
    plan = build_plan(
        cpus,
        nics,
        profile_known=p["profile_known"],
        instance_bandwidth_gbps=p["instance_bandwidth_gbps"],
        family_max_gbps=p["family_max_gbps"],
        nic_count=max(len(available), p["network_cards"]),
        max_inferred_nic_gbps=p["max_inferred_nic_gbps"],
        nic_bandwidth_gbps=overrides,
        ring=p["ring_buffer"],
        mtu=p["mtu"],
    )
    module.exit_json(changed=False, ansible_facts=dict(nic_steering=plan))


def main():
    run_module()


if __name__ == "__main__":
    main()
