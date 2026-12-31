#!/bin/bash
# P8 stage 4: isolated attention comparison for every confirmed case (custom kernel variants and TRTLLM splits 1-4).
. b200/scripts/env.sh; export PYTHONPATH=b200/scripts; O=$(ls -d b200/runs/*-p8 | tail -1)
for c in ${CASES:-7B:8:4096 7B:64:4096 7B:1:4096 14B:8:4096 1.5B:8:4096 7B:8:16384 7B:8:32768 14B:28:mixed 1.5B:28:mixed}; do IFS=: read m b l <<< $c; k=$O/g2-$m-b$b-L$l
  python b200/scripts/p8_gqa_test.py $k.jsonl $b 148,112,96,88,72,56 $m $l > $k.txt 2>&1; echo "g2 $c exit $?"; done
