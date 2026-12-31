#!/bin/bash
# Regenerate every completed P6 table (needs three confirmation starts) and its ratio JSON. Run from the repository root.
P6=$(ls -d b200/runs/*-p6 | tail -1)
for c in 32B-b8 32B-b1 14B-b8 7B-b64 7B-b32; do
  f=$P6/confirm-$c; [ "$(cat $f-s2.jsonl 2>/dev/null | grep -c '"trial"')" -gt 0 ] || continue
  j=b200/analysis/p6_ratios_$c.json; o=b200/analysis/p6_${c/-/_}.md
  { python b200/analysis/tuned.py --json=$j $f-s[012].jsonl > $o; printf '\nHost-noise guard (can only remove a pass):\n\n' >> $o; python b200/analysis/p2_floor.py $P6 $j >> $o; } &
done; wait
