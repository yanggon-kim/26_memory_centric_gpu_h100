#!/bin/bash
# P2: lock choices, then confirm on fresh engine starts (3 bridge starts + 1 held-out prompt start).
. b200/scripts/env.sh; export PYTHONPATH=b200/scripts VLLM_DISABLE_COMPILE_CACHE=1; O=$1
for c in 7B:8 1.5B:8 7B:1 1.5B:1; do m=${c%:*}; b=${c#*:}; k=$O/lock-$m-b$b
  [ -e $k.json ] || { python b200/scripts/run_tuned.py lock --model $m --B $b --blocks 5 --screen $O/screen-$m-b$b.jsonl --lock $k.json --out $k.jsonl > $k.log 2>&1; echo "lock $c exit $?"; grep ^LOCK $k.log; }
done
for st in 0 1 2 3; do for c in 7B:8 1.5B:8 7B:1 1.5B:1; do m=${c%:*}; b=${c#*:}; k=$O/confirm-$m-b$b-s$st; [ -e $k.jsonl ] && continue
  python b200/scripts/run_tuned.py confirm --model $m --B $b --L 4096,1024 --start $st --corpus $([ $st = 3 ] && echo heldout || echo bridge) --lock $O/lock-$m-b$b.json --out $k.jsonl > $k.log 2>&1; echo "confirm $c start $st exit $?"; grep ^CONFIRM $k.log
done; done
