#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Print the host settings the TPC-H S3 experiments ran with (see README.md for the values).
IF="${1:-$(ip route show default | awk '{print $5; exit}')}"
lsmod | grep -E '^tls ' || echo "tls module NOT loaded (sudo modprobe tls)"
sysctl net.ipv4.tcp_congestion_control net.core.default_qdisc net.ipv4.tcp_rmem \
  net.ipv4.tcp_wmem net.ipv4.tcp_mem net.core.rmem_max net.core.wmem_max \
  net.ipv4.tcp_notsent_lowat net.ipv4.tcp_limit_output_bytes net.ipv4.tcp_slow_start_after_idle \
  net.ipv4.tcp_mtu_probing net.core.netdev_max_backlog net.core.netdev_budget
ethtool -k "${IF}" | grep -E '^(tcp-segmentation-offload|generic-segmentation-offload|generic-receive-offload|scatter-gather|tx-checksumming)'
ethtool -l "${IF}" | tail -1
ethtool -g "${IF}" | grep -A2 Current | tail -2
for irq in $(grep "${IF}-Tx-Rx" /proc/interrupts | awk -F: '{print $1}'); do
  echo -n "$(grep -E "^ *${irq}:" /proc/interrupts | awk '{print $NF}')->$(cat "/proc/irq/${irq}/smp_affinity_list") "
done
echo
ulimit -n
