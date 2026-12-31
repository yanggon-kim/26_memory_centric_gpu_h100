#!/bin/bash
# P8 stage 5, shorter candidate list (used after 7B:32): new projection choices + attention chosen inside the decoder (custom kernel variants against TRTLLM targets, same list
# at every SM count, full GPU included), then three fresh confirmation starts. 80 SMs added, 56 dropped (failed by >20% before).
. b200/scripts/env.sh; export PYTHONPATH=b200/scripts VLLM_DISABLE_COMPILE_CACHE=1; O=$(ls -d b200/runs/*-p8 | tail -1); S=148,112,96,88,80,72
for c in ${CASES:-7B:32:4 7B:8:4 7B:64:4 14B:8:8 32B:8:8}; do IFS=: read m b h <<< $c; n=$((b*h)); case $m in 14B|32B) export HF_HUB_CACHE=/dev/shm/hf;; *) unset HF_HUB_CACHE;; esac
  old=$(ls b200/runs/*-p2/lock-$m-b$b.json b200/runs/*-p6/lock-$m-b$b.json 2>/dev/null | head -1); k=$O/lock-$m-b$b
  python b200/scripts/p8_mklock.py $old $O/proj-$m-b$b.json $O/ltwide-$m-b$b.jsonl $O/ltwide80-$m-b$b.jsonl
  # One target per distinct TRTLLM launch: targets up to 2*n-1 all mean one split (no reduction), so keep one of them. Below that, targets matter.
  a=$(python -c "
import json;n=$n;T=sorted({v['attn'][1] for v in json.load(open('$old')).values()}|{148,n,2*n,3*n,4*n});one=[t for t in T if t<2*n]
print(','.join(map(str,(([n] if n>=128 else one)+[t for t in T if t>=2*n]))))"),${GQA:-gqa:4:2:1,gqa:4:3:1,gqa:8:2:1,gqa:8:3:1,gqa:16:2:1,gqa:8:2:2,gqa:16:2:2}
  [ -s $k.json ] || { python b200/scripts/run_tuned.py lock --model $m --B $b --sms $S --blocks 5 --attn $a --proj-lock $O/proj-$m-b$b.json --lock $k.json --out $k.jsonl > $k.log 2>&1; echo "lock $c exit $?"; grep ^LOCK $k.log; }
  for st in 0 1 2; do q=$O/confirm-$m-b$b-s$st; [ -e $q.jsonl ] && continue; python b200/scripts/run_tuned.py confirm --model $m --B $b --sms $S --L 4096 --start $st --lock $k.json --out $q.jsonl > $q.log 2>&1; echo "confirm $c start $st exit $?"; grep ^CONFIRM $q.log; done
done
