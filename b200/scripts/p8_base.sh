#!/bin/bash
# Extra comparison requested by the owner: full GPU with the EXISTING attention kernel (E148) as baseline for 7B B32 and B64,
# next to the new-kernel full GPU (T148). Same locked reduced-count kernels, three fresh starts, 80 and 72 SMs only.
while pgrep -f "^bash b200/scripts/p8_(handover|confirm2|accuracy).sh" >/dev/null; do sleep 5; done
. b200/scripts/env.sh; export PYTHONPATH=b200/scripts VLLM_DISABLE_COMPILE_CACHE=1; O=$(ls -d b200/runs/*-p8 | tail -1); mkdir -p $O/base
for c in 64:256 32:148; do b=${c%:*}; for st in 0 1 2; do q=$O/base/confirm-7B-b$b-s$st; [ -e $q.jsonl ] && continue
  python b200/scripts/run_tuned.py confirm --model 7B --B $b --sms 148,80,72 --L 4096 --start $((st+10)) --lock $O/lock-7B-b$b.json --base-attn ${c#*:} --out $q.jsonl > $q.log 2>&1; echo "base 7B:$b start $st exit $?"; grep ^CONFIRM $q.log; done; done
