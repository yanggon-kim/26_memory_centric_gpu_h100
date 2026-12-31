#!/bin/bash
# Redo the P4 cases that hung or were superseded, then resume the paused stage given as $1.
. b200/scripts/env.sh; export PYTHONPATH=b200/scripts VLLM_DISABLE_COMPILE_CACHE=1
P2=$(ls -d b200/runs/*-p2|tail -1); P4=$(ls -d b200/runs/*-p4|tail -1)
for c in 7B:8:96 7B:8:72 7B:1:96; do IFS=: read m b v <<< $c; o=$P4/sens-$m-b$b-v$v; timeout 900 python b200/scripts/p4_sensitivity.py --model $m --B $b --victim $v --lock $P2/lock-$m-b$b.json --out $o.jsonl > $o.log 2>&1; echo "p4 $c exit $?"; grep ^PROOF $o.log; done
kill -CONT $1; echo resumed
