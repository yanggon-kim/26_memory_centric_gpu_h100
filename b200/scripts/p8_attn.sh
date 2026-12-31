#!/bin/bash
# P8 pilot: attention sm_targets that force more KV splits than P2/P6 tried. Same list at every SM count, full GPU included.
# Usage: p8_attn.sh model B kv_heads out_dir [L]. Projections stay at the P2/P6 locks.
. b200/scripts/env.sh; export PYTHONPATH=b200/scripts VLLM_DISABLE_COMPILE_CACHE=1
m=$1; B=$2; n=$(($2*$3)); O=$4; L=${5:-4096}
case $m in 14B|32B) export HF_HUB_CACHE=/dev/shm/hf;; esac
lock=$(ls b200/runs/*-p2/lock-$m-b$B.json b200/runs/*-p6/lock-$m-b$B.json 2>/dev/null | head -1)
base=$(python -c "import json;print(','.join(str(x) for x in sorted({v['attn'][1] for v in json.load(open('$lock')).values()})))")
t=$base; for k in 1 2 3 4 5 6 7 8 12 16; do t=$t,$((n*k)); done; t=$(echo $t | tr , '\n' | sort -nu | paste -sd,)
k=$O/attn-$m-b$B-L$L
python b200/scripts/run_tuned.py lock --model $m --B $B --L $L --blocks 5 --attn $t --proj-lock $lock --lock $k.json --out $k.jsonl $([ $L -gt 4096 ] && echo --max-len 32768 --mnbt 262144) > $k.log 2>&1
echo "attn $m:$B L$L exit $? targets $t"; grep ^LOCK $k.log
