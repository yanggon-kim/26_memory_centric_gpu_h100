#!/bin/bash
# P6a: larger models and batches with the same screen -> lock -> confirm method. P7: energy.
. b200/scripts/env.sh; export PYTHONPATH=b200/scripts VLLM_DISABLE_COMPILE_CACHE=1
while pgrep -f p34_all.sh >/dev/null; do sleep 5; done
P2=$(ls -d b200/runs/*-p2|tail -1); P7=b200/runs/$(date -u +%Y%m%dT%H%M%SZ)-p7; mkdir -p $P7
P3=$(ls -d b200/runs/*-p3|tail -1); python b200/scripts/p3_gemm.py $P3/gemm.jsonl > $P3/gemm.log 2>&1; echo "gemm exit $?"; grep ^GEMM $P3/gemm.log
for c in 7B:8 1.5B:8 7B:1 1.5B:1; do m=${c%:*}; b=${c#*:}; o=$P2/logits_ref-$m-b$b  # FP32 control for the logits check
  python b200/scripts/p2_logits_ref.py --model $m --B $b --lock $P2/lock-$m-b$b.json --out $o.jsonl > $o.log 2>&1; echo "logits_ref $c exit $?"; grep ^REF $o.log; done
for c in 7B:8 7B:1 1.5B:8; do m=${c%:*}; b=${c#*:}; o=$P7/energy-$m-b$b
  python b200/scripts/p7_energy.py --model $m --B $b --steps $([ $m = 7B ] && echo 2048 || echo 4096) --lock $P2/lock-$m-b$b.json --out $o.jsonl > $o.log 2>&1; echo "p7 $c exit $?"; grep ^ENERGY $o.log; done
P6=b200/runs/$(date -u +%Y%m%dT%H%M%SZ)-p6; mkdir -p $P6
for c in 32B:8 7B:32 32B:1 14B:8 7B:64; do m=${c%:*}; b=${c#*:}
  case $m in 14B|32B) export HF_HUB_CACHE=/dev/shm/hf;; *) unset HF_HUB_CACHE;; esac
  python b200/scripts/proj_screen.py $P6/screen-$m-b$b.jsonl $m $b 148,112,96,88,72,56 > $P6/screen-$m-b$b.txt 2> $P6/screen-$m-b$b.err; echo "screen $c exit $?"
  k=$P6/lock-$m-b$b; python b200/scripts/run_tuned.py lock --model $m --B $b --blocks 5 --screen $P6/screen-$m-b$b.jsonl --lock $k.json --out $k.jsonl > $k.log 2>&1; echo "lock $c exit $?"; grep ^LOCK $k.log
  for st in 0 1 2; do k=$P6/confirm-$m-b$b-s$st; python b200/scripts/run_tuned.py confirm --model $m --B $b --L 4096 --start $st --lock $P6/lock-$m-b$b.json --out $k.jsonl > $k.log 2>&1; echo "confirm $c start $st exit $?"; grep ^CONFIRM $k.log; done
done
