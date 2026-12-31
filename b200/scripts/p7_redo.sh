#!/bin/bash
# Redo energy cases superseded by the separate-process sampler, then resume the paused stage given as $1.
. b200/scripts/env.sh; export PYTHONPATH=b200/scripts VLLM_DISABLE_COMPILE_CACHE=1
P2=$(ls -d b200/runs/*-p2|tail -1); P7=$(ls -d b200/runs/*-p7|tail -1)
for c in 7B:8 7B:1; do m=${c%:*}; b=${c#*:}; o=$P7/energy-$m-b$b
  python b200/scripts/p7_energy.py --model $m --B $b --steps 3072 --lock $P2/lock-$m-b$b.json --out $o.jsonl > $o.log 2>&1; echo "p7 $c exit $?"; grep ^ENERGY $o.log; done
kill -CONT $1; echo resumed
