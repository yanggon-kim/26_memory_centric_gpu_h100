#!/bin/bash
# P8 stage 3: isolated attention split / custom kernel comparison. Runs BEFORE stage 1 pilots (short).
. b200/scripts/env.sh; export PYTHONPATH=b200/scripts
O=$(ls -d b200/runs/*-p8 2>/dev/null | tail -1); [ -n "$O" ] || { O=b200/runs/$(date -u +%Y%m%dT%H%M%SZ)-p8; mkdir -p $O; }
for B in 8 32 64; do python b200/scripts/p8_gqa_test.py $O/gqa-b$B.jsonl $B 148,112,96,88,72,56 > $O/gqa-b$B.txt 2>&1; echo "gqa B$B exit $?"; grep "^GQA\|^ERR" $O/gqa-b$B.txt; done
