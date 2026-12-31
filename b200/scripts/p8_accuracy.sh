#!/bin/bash
# P8 accuracy: decode logits of the new kernel choices against FP32 matmuls on identical prefixes, one case after another.
. b200/scripts/env.sh; export PYTHONPATH=b200/scripts VLLM_DISABLE_COMPILE_CACHE=1; O=$(ls -d b200/runs/*-p8 | tail -1)
for c in ${CASES:-7B:32 7B:8 7B:64 14B:8 32B:8}; do m=${c%:*}; b=${c#*:}; case $m in 14B|32B) export HF_HUB_CACHE=/dev/shm/hf;; *) unset HF_HUB_CACHE;; esac
  o=$O/logits_ref-$m-b$b; [ -e $o.jsonl ] && continue; python b200/scripts/p2_logits_ref.py --model $m --B $b --lock $O/lock-$m-b$b.json --out $o.jsonl > $o.log 2>&1; echo "accuracy $c exit $?"; done
