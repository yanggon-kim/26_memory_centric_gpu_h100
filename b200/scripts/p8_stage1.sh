#!/bin/bash
# P8 stage 1: attention split pilots after the P6 follow-ups.
while pgrep -f "^bash b200/scripts/(queue|p6_trace|p6_serving_repeat).sh" >/dev/null; do sleep 5; done
O=$(ls -d b200/runs/*-p8 2>/dev/null | tail -1); [ -n "$O" ] || { O=b200/runs/$(date -u +%Y%m%dT%H%M%SZ)-p8; mkdir -p $O; }
bash b200/scripts/p8_attn.sh 7B 32 4 $O
bash b200/scripts/p8_attn.sh 7B 64 4 $O
bash b200/scripts/p8_attn.sh 7B 8 4 $O
bash b200/scripts/p8_attn.sh 7B 8 4 $O 16384
bash b200/scripts/p8_attn.sh 14B 8 8 $O
bash b200/scripts/p8_attn.sh 32B 8 8 $O
