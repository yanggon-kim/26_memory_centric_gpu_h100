#!/bin/bash
# 64 SMs for every P8 case that passes at 72 (72 was the lowest count tested, so the boundary is still open).
# Same steps and budget: wide matmul search, in-decoder attention selection (148 kept from the P8 lock), three fresh starts.
while pgrep -f "^bash b200/scripts/p8_(handover|confirm2|accuracy|base).sh" >/dev/null; do sleep 5; done
. b200/scripts/env.sh; export PYTHONPATH=b200/scripts VLLM_DISABLE_COMPILE_CACHE=1; O=$(ls -d b200/runs/*-p8 | tail -1); mkdir -p $O/sm64
for c in ${CASES:-14B:8:8 7B:32:4 32B:8:8}; do IFS=: read m b h <<< $c; n=$((b*h)); case $m in 14B|32B) export HF_HUB_CACHE=/dev/shm/hf;; *) unset HF_HUB_CACHE;; esac
  python - "b200/analysis/p8_ratios_$m-b$b.json" <<'P' || { echo "sm64 $c skipped: 72 SMs does not pass"; continue; }
import json,sys
r=json.load(open(sys.argv[1])); r=r if isinstance(r,list) else list(r.values()); sys.exit(0 if any(x.get("sms")==72 and x["fair"][2]<=.05 for x in r) else 1)
P
  old=$(ls b200/runs/*-p2/lock-$m-b$b.json b200/runs/*-p6/lock-$m-b$b.json 2>/dev/null | head -1); k=$O/sm64/lock-$m-b$b
  SMS=64 TAG=64 CASES=$m:$b bash b200/scripts/p8_stage2.sh; python b200/scripts/p8_mklock.py $old $O/sm64/proj-$m-b$b.json $O/ltwide64-$m-b$b.jsonl
  a=$(grep -o '"attn": "[^"]*"' $O/lock-$m-b$b.jsonl | head -1 | cut -d'"' -f4)
  python b200/scripts/run_tuned.py lock --model $m --B $b --sms 64 --blocks 5 --attn $a --proj-lock $O/sm64/proj-$m-b$b.json --lock $k.json --out $k.jsonl > $k.log 2>&1; echo "sm64 lock $c exit $?"; grep ^LOCK $k.log
  python -c "
import json;a=json.load(open('$O/lock-$m-b$b.json'));b=json.load(open('$k.json'));json.dump({'148':a['148'],'72':a['72'],'64':b['64']},open('$k-merged.json','w'),indent=1)"
  for st in 0 1 2; do q=$O/sm64/confirm-$m-b$b-s$st; python b200/scripts/run_tuned.py confirm --model $m --B $b --sms 148,72,64 --L 4096 --start $((st+20)) --lock $k-merged.json --out $q.jsonl > $q.log 2>&1; echo "sm64 confirm $c start $st exit $?"; grep ^CONFIRM $q.log; done
done
