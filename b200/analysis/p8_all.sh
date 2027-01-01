#!/bin/bash
# P8 re-measurement tables for every case with three confirmation starts. Run from the repository root.
O=$(ls -d b200/runs/*-p8 | tail -1); python3 b200/analysis/p8_tables.py > b200/analysis/p8_kernels.md
for c in 7B-b32 7B-b8 7B-b64 14B-b8 32B-b8; do f=$O/confirm-$c; [ "$(grep -c '"trial"' $f-s2.jsonl 2>/dev/null)" -gt 0 ] 2>/dev/null || continue; pgrep -f "out $f-s2.jsonl" >/dev/null && continue
  j=b200/analysis/p8_ratios_$c.json; o=b200/analysis/p8_${c/-/_}.md
  { python b200/analysis/tuned.py --json=$j $f-s[012].jsonl > $o; printf '\nHost-noise guard (can only remove a pass):\n\n' >> $o; python b200/analysis/p2_floor.py $O $j >> $o; } &
done; wait
for c in 7B-b32 14B-b8 32B-b8; do python b200/analysis/tuned.py --json=b200/analysis/p8sm64_ratios_$c.json $O/sm64/confirm-$c-s[012].jsonl > b200/analysis/p8_sm64_${c/-/_}.md & done; wait
python b200/analysis/p8_base.py > b200/analysis/p8_base.md; python b200/analysis/p8_pooled.py > b200/analysis/p8_pooled.md
