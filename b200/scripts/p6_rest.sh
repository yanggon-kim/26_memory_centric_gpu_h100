#!/bin/bash
# P6b: long contexts (locked B8/B1 choices, no re-tuning), serving.
. b200/scripts/env.sh; export PYTHONPATH=b200/scripts VLLM_DISABLE_COMPILE_CACHE=1
while pgrep -f p6_scale.sh >/dev/null; do sleep 5; done
P2=$(ls -d b200/runs/*-p2|tail -1); P6=$(ls -d b200/runs/*-p6|tail -1)
for c in 32B:8 14B:8 32B:1 7B:32; do m=${c%:*}; b=${c#*:}; o=$P6/logits_ref-$m-b$b  # FP32 accuracy control at scale
  case $m in 14B|32B) export HF_HUB_CACHE=/dev/shm/hf;; *) unset HF_HUB_CACHE;; esac
  python b200/scripts/p2_logits_ref.py --model $m --B $b --lock $P6/lock-$m-b$b.json --out $o.jsonl > $o.log 2>&1; echo "logits_ref $c exit $?"; grep ^REF $o.log; done
unset HF_HUB_CACHE
python b200/scripts/p6_serving.py --out $P6/serving-7B.jsonl > $P6/serving-7B.log 2>&1; echo "serving exit $?"; grep ^SERVE $P6/serving-7B.log; tail -1 $P6/serving-7B.log | cut -c1-200
for st in 0 1 2; do for c in 7B:8 7B:1; do m=${c%:*}; b=${c#*:}; k=$P6/longctx-$m-b$b-s$st
  python b200/scripts/run_tuned.py confirm --model $m --B $b --L 16384,32000 --sms 148,112,96,88,72 --max-len 32768 --mnbt 262144 --start $st --lock $P2/lock-$m-b$b.json --out $k.jsonl > $k.log 2>&1; echo "longctx $c start $st exit $?"; grep ^CONFIRM $k.log; done; done
