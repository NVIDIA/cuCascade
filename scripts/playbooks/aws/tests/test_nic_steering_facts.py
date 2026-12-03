# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "roles/aws_network/library"))

from nic_steering_facts import (
    build_plan,
    format_cpulist,
    nic_rate,
    parse_cpulist,
    read_cpus,
    read_nics,
)


def smt_host(nodes):
    """Online CPUs with SMT IDs offset by the physical core count."""
    total = sum(nodes)
    cpus = []
    first = 0
    for node, cores in enumerate(nodes):
        for core in range(first, first + cores):
            cpus.extend(
                dict(cpu=cpu, node=node, core=core) for cpu in (core, core + total)
            )
        first += cores
    return cpus


def nic(name, node=0, max_queues=32, speed_mbps=0):
    return dict(
        name=name,
        driver="ena",
        numa_node=node,
        max_queues=max_queues,
        speed_mbps=speed_mbps,
    )


@pytest.mark.parametrize(
    "text,cpus", [("0-3,8,10-11", [0, 1, 2, 3, 8, 10, 11]), ("5", [5]), ("", [])]
)
def test_cpulist_round_trip(text, cpus):
    assert parse_cpulist(text) == cpus
    assert format_cpulist(cpus) == text


@pytest.mark.parametrize(
    "gbps,cores", [(25, 1), (50, 1), (100, 2), (175, 4), (350, 7), (400, 8), (800, 16)]
)
def test_core_budget(gbps, cores):
    plan = build_plan(
        smt_host([24]), [nic("ens5", speed_mbps=gbps * 1000)], profile_known=True
    )
    interface = plan["interfaces"][0]
    assert interface["irq_cores"] == cores
    assert interface["queues"] == max(8, cores)
    assert set(interface["irq_cpus"]) == set(range(cores))
    assert plan["reserved_cpus"] == list(range(24, 24 + cores))
    assert not set(plan["app_cpus"]) & (
        set(plan["irq_cpus"]) | set(plan["reserved_cpus"])
    )


def test_four_400g_nics_get_disjoint_local_cores():
    nics = [nic("ens5"), nic("ens6"), nic("ens7", 1), nic("ens8", 1)]
    plan = build_plan(
        smt_host([48, 48]), nics, profile_known=True, instance_bandwidth_gbps=1600
    )
    per_nic = [set(n["irq_cpus"]) for n in plan["interfaces"]]
    assert all(len(pool) == 8 for pool in per_nic)
    assert len(set.union(*per_nic)) == 32
    assert per_nic[0] | per_nic[1] == set(range(16))
    assert per_nic[2] | per_nic[3] == set(range(48, 64))


def test_contended_node_shares_available_cores_fairly_without_overlap():
    nics = [nic("ens5", speed_mbps=400000), nic("ens6", speed_mbps=400000)]
    plan = build_plan(smt_host([4]), nics, profile_known=True)
    first, second = plan["interfaces"]
    assert set(first["irq_cpus"]) == {0, 2}
    assert set(second["irq_cpus"]) == {1}
    assert plan["app_cpus"] == [3, 7]
    assert len(plan["warnings"]) == 2


def test_nic_with_no_available_core_is_not_reconfigured():
    nics = [nic("ens5", speed_mbps=400000), nic("ens6", speed_mbps=400000)]
    plan = build_plan(smt_host([2]), nics, profile_known=True)
    assert plan["interfaces"][1]["irq_cpus"] == []
    assert plan["interfaces"][1]["queues"] == 0


def test_one_selected_nic_does_not_inherit_the_whole_instance_rate():
    plan = build_plan(
        smt_host([24]),
        [nic("ens5")],
        profile_known=True,
        instance_bandwidth_gbps=1600,
        nic_count=4,
    )
    assert plan["interfaces"][0]["bandwidth_gbps"] == 400
    assert plan["interfaces"][0]["irq_cores"] == 8


@pytest.mark.parametrize(
    "speed,share,maximum,override,expected",
    [
        (0, 1600, 0, {}, (400, "instance_estimate")),
        (25000, 0, 0, {}, (25, "link_speed")),
        (100000, 0, 25, {}, (25, "link_speed")),
        (100000, 50, 0, {}, (50, "link_speed")),
        (0, 0, 100, {}, (0, "unknown")),
        (100000, 50, 25, {"ens5": 400}, (400, "override")),
    ],
)
def test_bandwidth_sources(speed, share, maximum, override, expected):
    assert (
        nic_rate(nic("ens5", speed_mbps=speed), override, share, maximum, 400)
        == expected
    )


def test_queue_limit_caps_core_count():
    plan = build_plan(
        smt_host([24]),
        [nic("ens5", max_queues=4, speed_mbps=400000)],
        profile_known=True,
    )
    interface = plan["interfaces"][0]
    assert interface["queues"] == interface["irq_cores"] == 4
    assert plan["warnings"]


@pytest.mark.parametrize("max_queues", [0, None])
def test_no_combined_queue_support_disables_steering(max_queues):
    plan = build_plan(
        smt_host([24]),
        [nic("ens5", max_queues=max_queues, speed_mbps=400000)],
        profile_known=True,
    )
    assert not plan["steering"]


def test_unknown_locality_only_works_with_a_single_node():
    nics = [nic("ens5", -1, speed_mbps=400000)]
    assert build_plan(smt_host([24]), nics, profile_known=True)["steering"]
    assert not build_plan(smt_host([24, 24]), nics, profile_known=True)["steering"]


def test_unknown_profile_never_steers_even_with_an_override():
    plan = build_plan(
        smt_host([4]),
        [nic("ens5", speed_mbps=400000)],
        nic_bandwidth_gbps={"ens5": 400},
        ring=8192,
        mtu=9001,
    )
    assert not plan["steering"]
    assert plan["app_cpuset"] == "0-7"
    interface = plan["interfaces"][0]
    assert interface["queues"] == 0
    assert interface["ring"] == 8192
    assert interface["mtu"] == 9001


def test_no_nics_means_no_steering():
    plan = build_plan(
        smt_host([24]), [], profile_known=True, instance_bandwidth_gbps=400
    )
    assert not plan["steering"]
    assert plan["app_cpuset"] == "0-47"


def test_read_sysfs(tmp_path):
    base = tmp_path / "devices/system"
    for path, text in {
        "cpu/online": "0-3\n",
        "node/node0/cpulist": "0-3\n",
        "cpu/cpu0/topology/thread_siblings_list": "0,2\n",
        "cpu/cpu1/topology/thread_siblings_list": "1,3\n",
        "cpu/cpu2/topology/thread_siblings_list": "0,2\n",
        "cpu/cpu3/topology/thread_siblings_list": "1,3\n",
    }.items():
        entry = base / path
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_text(text)
    ena = tmp_path / "drivers/ena"
    ena.mkdir(parents=True)
    for name, speed in [("ens5", "400000"), ("ens6", "-1")]:
        interface = tmp_path / "class/net" / name
        (interface / "device").mkdir(parents=True)
        (interface / "device/numa_node").write_text("0\n")
        (interface / "device/driver").symlink_to(ena)
        (interface / "speed").write_text(speed)
    (tmp_path / "class/net/docker0").mkdir()
    cpus = read_cpus(tmp_path)
    assert cpus[0]["core"] == cpus[2]["core"] != cpus[1]["core"]
    assert [n["name"] for n in read_nics(tmp_path, "ena")] == ["ens5", "ens6"]
    assert read_nics(tmp_path, "ena", ["ens5"])[0]["speed_mbps"] == 400000
    assert read_nics(tmp_path, "ena", ["ens6"])[0]["speed_mbps"] == 0
