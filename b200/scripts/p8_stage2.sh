#!/bin/bash
# P8 stage 2: wider cuBLASLt search, after the attention pilots.
. b200/scripts/env.sh; export PYTHONPATH=b200/scripts
O=$(ls -d b200/runs/*-p8 | tail -1)
for c in ${CASES:-7B:8 7B:32 7B:64 14B:8 32B:8}; do m=${c%:*}; b=${c#*:}; k=$O/ltwide${TAG}-$m-b$b; lock=$(ls b200/runs/*-p2/lock-$m-b$b.json b200/runs/*-p6/lock-$m-b$b.json 2>/dev/null | head -1)
  python b200/scripts/p8_screen.py $k.jsonl $m $b ${SMS:-148,112,96,88,72} $lock ${SHAPES:-gate_up,down,o,qkv,lm_head} > $k.txt 2> $k.err; echo "ltwide $c exit $?"; grep ^P8 $k.txt | cut -c1-170; done
