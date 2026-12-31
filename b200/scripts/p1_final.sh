#!/bin/bash
# P1 stock curves: three engine starts per model.
. b200/scripts/env.sh; OUT=$1
for st in 0 1 2; do for m in 1.5B 7B; do
  o=$OUT/final-$m-s$st; [ -e $o.jsonl ] && continue
  python b200/scripts/run_curve.py --model Qwen/Qwen2.5-$m-Instruct --shapes 8x4096,1x4096,8x1024,1x1024 \
    --sms 148,144,136,128,120,112,96,88,72,56,40 --start $st --out $o.jsonl > $o.log 2>&1; echo "$m start $st exit $?"
done; done
