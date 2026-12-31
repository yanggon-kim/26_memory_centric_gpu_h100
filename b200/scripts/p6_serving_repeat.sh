#!/bin/bash
# Two more serving passes at the first pass's offered rates, with rotated variant order, after the trace stage.
. b200/scripts/env.sh; export PYTHONPATH=b200/scripts VLLM_DISABLE_COMPILE_CACHE=1
while pgrep -f "^bash b200/scripts/(queue|p6_trace).sh" >/dev/null; do sleep 5; done
P6=$(ls -d b200/runs/*-p6|tail -1)
caps=$(python -c "import json; print(','.join(str(r['req_s']) for r in map(json.loads, open('$P6/serving-7B.jsonl')) if r['kind']=='capacity'))")
for o in 1 2; do k=$P6/serving-7B-r$o; python b200/scripts/p6_serving.py --order $o --caps $caps --out $k.jsonl > $k.log 2>&1; echo "serving repeat $o exit $?"; grep ^SERVE $k.log | cut -c1-200; done
