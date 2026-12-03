# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
import subprocess

import pytest


@pytest.fixture
def mtu_fixture(tmp_path):
    source = (
        Path(__file__).resolve().parents[1]
        / "roles/aws_network/files/cucascade-nic-steering"
    )
    net = tmp_path / "net"
    nic = net / "ens5"
    nic.mkdir(parents=True)
    mtu = nic / "mtu"
    mtu.write_text("1500\n")
    # Use a fake sysfs and ip; these tests never change any real NIC.
    script = tmp_path / "steering"
    script.write_text(source.read_text().replace("/sys/class/net", str(net)))
    ip = tmp_path / "ip"
    ip.write_text(
        "#!/bin/sh\n"
        '[ "$*" = "link set dev ens5 mtu 9001" ] || exit 2\n'
        '[ "${REJECT_MTU:-0}" = 0 ] || exit 1\n'
        'printf "%s\\n" "$6" > "$FAKE_MTU"\n'
    )
    ip.chmod(0o755)

    def run(line, reject=False):
        plan = tmp_path / "plan.conf"
        plan.write_text(line + "\n")
        env = dict(
            os.environ,
            PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            FAKE_MTU=str(mtu),
            REJECT_MTU=str(int(reject)),
        )
        return subprocess.run(
            ["bash", str(script), str(plan)], env=env, capture_output=True, text=True
        )

    return mtu, run


def test_mtu_is_applied_only_when_different(mtu_fixture):
    mtu, run = mtu_fixture
    first = run("ens5 0 0 - 9001")
    assert first.returncode == 0, first.stderr
    assert "changed: ens5 MTU 1500 -> 9001" in first.stdout
    assert mtu.read_text() == "9001\n"

    second = run("ens5 0 0 - 9001", reject=True)
    assert second.returncode == 0, second.stderr
    assert "changed:" not in second.stdout


@pytest.mark.parametrize("plan", ["ens5 0 0 -", "ens5 0 0 - 0"])
def test_mtu_is_not_changed_when_unset(mtu_fixture, plan):
    mtu, run = mtu_fixture
    result = run(plan, reject=True)
    assert result.returncode == 0, result.stderr
    assert "changed:" not in result.stdout
    assert mtu.read_text() == "1500\n"


def test_mtu_failure_is_reported(mtu_fixture):
    mtu, run = mtu_fixture
    result = run("ens5 0 0 - 9001", reject=True)
    assert result.returncode == 1
    assert "ip link set mtu 9001 failed" in result.stderr
    assert mtu.read_text() == "1500\n"
