#!/bin/bash
# Redo the two hung P4 cases, then resume the paused stage given as $1.
. b200/scripts/env.sh; export PYTHONPATH=b200/scripts VLLM_DISABLE_COMPILE_CACHE=1
P2=$(ls -d b200/runs/*-p2|tail -1); P4=$(ls -d b200/runs/*-p4|tail -1)
for v in 96 72; do o=$P4/sens-7B-b8-v$v; timeout 900 python b200/scripts/p4_sensitivity.py --model 7B --B 8 --victim $v --lock $P2/lock-7B-b8.json --out $o.jsonl > $o.log 2>&1; echo "p4 7B:8:$v exit $?"; grep ^PROOF $o.log; done
kill -CONT $1; echo resumed
