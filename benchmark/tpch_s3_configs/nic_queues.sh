#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Set the NIC's combined queues and steer their IRQs (needs sudo; resets the link for ~1 s).
#   nic_queues.sh 8    queues 0-7 on CPUs 0-7: the scan setting
#   nic_queues.sh 16   queues 0-7 on CPUs 0-7, 8-15 on their hyperthreads 24-31: the spill
#                      setting (transmits run in the softirq of the CPUs that take the ACKs)
# The CPU numbers are those of a g7e.12xlarge (24 cores, siblings N and N+24).
set -euo pipefail
QUEUES="${1:?usage: nic_queues.sh 8|16 [interface]}"
IF="${2:-$(ip route show default | awk '{print $5; exit}')}"
sudo ethtool -L "${IF}" combined "${QUEUES}"
sleep 2
for irq in $(grep "${IF}-Tx-Rx" /proc/interrupts | awk -F: '{print $1}'); do
  q=$(grep -E "^ *${irq}:" /proc/interrupts | awk '{print $NF}' | sed 's/.*-//')
  if (( q < 8 )); then cpu=${q}; else cpu=$(( q + 16 )); fi
  echo "${cpu}" | sudo tee "/proc/irq/${irq}/smp_affinity_list" > /dev/null
done
ethtool -l "${IF}" | tail -1
