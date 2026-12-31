#!/bin/bash
# Kernel breakdown for the large-batch cases, after the main queue.
. b200/scripts/env.sh; export PYTHONPATH=b200/scripts VLLM_DISABLE_COMPILE_CACHE=1
while pgrep -f "^bash b200/scripts/queue.sh" >/dev/null; do sleep 5; done
P6=$(ls -d b200/runs/*-p6|tail -1)
for b in 32 64; do o=$P6/breakdown-7B-b$b
  python b200/scripts/p3_trace.py --model 7B --B $b --sms 112,88,72 --lock $P6/lock-7B-b$b.json --out $o.jsonl > $o.log 2>&1; echo "trace 7B:$b exit $?"; grep ^BRK $o.log; done
