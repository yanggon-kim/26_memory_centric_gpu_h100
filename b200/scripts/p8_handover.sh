#!/bin/bash
# After 7B:32 finishes under p8_confirm.sh ($1 = its output file), stop that script and continue with the shorter list.
until grep -q "confirm 7B:32:4 start 2 exit" $1; do sleep 2; done
p=$(pgrep -f "^bash b200/scripts/p8_confirm.sh"); c=$(pgrep -P $p); kill $p $c; while pgrep -f "^python b200/scripts/run_tuned.py" >/dev/null; do sleep 1; done
O=$(ls -d b200/runs/*-p8 | tail -1); for f in $O/lock-7B-b8.*; do [ -e $f ] && mv $f ${f%.*}-stopped1.${f##*.}; done
CASES="7B:8:4 7B:64:4 14B:8:8 32B:8:8" bash b200/scripts/p8_confirm2.sh; exec bash b200/scripts/p8_accuracy.sh
