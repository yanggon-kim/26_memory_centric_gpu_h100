#!/bin/bash
# P3 breakdown and P4 sensitivity, after P2 releases the GPU.
. b200/scripts/env.sh; export PYTHONPATH=b200/scripts VLLM_DISABLE_COMPILE_CACHE=1
while pgrep -f p2_all.sh >/dev/null; do sleep 5; done
P2=$(ls -d b200/runs/*-p2|tail -1); P3=$(ls -d b200/runs/*-p3|tail -1); P4=b200/runs/$(date -u +%Y%m%dT%H%M%SZ)-p4; mkdir -p $P4
for c in 7B:8 7B:1 1.5B:8 1.5B:1; do m=${c%:*}; b=${c#*:}; o=$P3/breakdown-$m-b$b
  python b200/scripts/p3_trace.py --model $m --B $b --lock $P2/lock-$m-b$b.json --out $o.jsonl $([ $c = 7B:8 ] && echo --gemm) > $o.log 2>&1; echo "p3 $c exit $?"; grep -E "^BRK|^GEMM" $o.log; done
for c in 7B:8:96 7B:8:72 7B:1:96 1.5B:8:96; do IFS=: read m b v <<< $c; o=$P4/sens-$m-b$b-v$v
  timeout 900 python b200/scripts/p4_sensitivity.py --model $m --B $b --victim $v --lock $P2/lock-$m-b$b.json --out $o.jsonl > $o.log 2>&1; echo "p4 $c exit $?"; grep ^PROOF $o.log; done
