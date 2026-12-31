#!/bin/bash
# Preregistered logits check; GPU jobs stay serial so they cannot disturb timed runs.
. b200/scripts/env.sh; export PYTHONPATH=b200/scripts VLLM_DISABLE_COMPILE_CACHE=1
while pgrep -f p6_rest.sh >/dev/null; do sleep 5; done
P2=$(ls -d b200/runs/*-p2|tail -1)
for c in 7B:8 1.5B:8 7B:1 1.5B:1; do m=${c%:*}; b=${c#*:}; o=$P2/logits-$m-b$b
  python b200/scripts/p2_logits.py --model $m --B $b --lock $P2/lock-$m-b$b.json --out $o.jsonl > $o.log 2>&1; echo "logits $c exit $?"; grep ^LOGITS $o.log; done
