#!/bin/bash
# P6b: long contexts (locked B8/B1 choices, no re-tuning), serving.
. b200/scripts/env.sh; export PYTHONPATH=b200/scripts VLLM_DISABLE_COMPILE_CACHE=1
while pgrep -f p6_scale.sh >/dev/null; do sleep 5; done
P2=$(ls -d b200/runs/*-p2|tail -1); P6=$(ls -d b200/runs/*-p6|tail -1)
mkdir -p $P6/failed_prefill_budget; mv $P6/lock-7B-b32.* $P6/confirm-7B-b32-* $P6/failed_prefill_budget/  # first attempt: batch split across prefill steps
k=$P6/lock-7B-b32; python b200/scripts/run_tuned.py lock --model 7B --B 32 --blocks 5 --screen $P6/screen-7B-b32.jsonl --lock $k.json --out $k.jsonl > $k.log 2>&1; echo "relock 7B:32 exit $?"; grep ^LOCK $k.log
for st in 0 1 2; do k=$P6/confirm-7B-b32-s$st; python b200/scripts/run_tuned.py confirm --model 7B --B 32 --L 4096 --start $st --lock $P6/lock-7B-b32.json --out $k.jsonl > $k.log 2>&1; echo "reconfirm 7B:32 start $st exit $?"; grep ^CONFIRM $k.log; done
for c in 32B:8 14B:8 32B:1 7B:32; do m=${c%:*}; b=${c#*:}; o=$P6/logits_ref-$m-b$b  # FP32 accuracy control at scale
  case $m in 14B|32B) export HF_HUB_CACHE=/dev/shm/hf;; *) unset HF_HUB_CACHE;; esac
  python b200/scripts/p2_logits_ref.py --model $m --B $b --lock $P6/lock-$m-b$b.json --out $o.jsonl > $o.log 2>&1; echo "logits_ref $c exit $?"; grep ^REF $o.log; done
unset HF_HUB_CACHE
python b200/scripts/p6_serving.py --out $P6/serving-7B.jsonl > $P6/serving-7B.log 2>&1; echo "serving exit $?"; grep ^SERVE $P6/serving-7B.log; tail -1 $P6/serving-7B.log | cut -c1-200
for st in 0 1 2; do for c in 7B:8 7B:1; do m=${c%:*}; b=${c#*:}; k=$P6/longctx-$m-b$b-s$st
  python b200/scripts/run_tuned.py confirm --model $m --B $b --L 16384,32000 --sms 148,112,96,88,72 --max-len 32768 --mnbt 262144 --start $st --lock $P2/lock-$m-b$b.json --out $k.jsonl > $k.log 2>&1; echo "longctx $c start $st exit $?"; grep ^CONFIRM $k.log; done; done
