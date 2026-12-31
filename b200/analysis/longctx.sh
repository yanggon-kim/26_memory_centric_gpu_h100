#!/bin/bash
# Long-context tables (kernels locked at 4K), one process per batch size. Run from the repository root.
P6=$(ls -d b200/runs/*-p6 | tail -1)
for b in 8 1; do
  { python b200/analysis/tuned.py --json=b200/analysis/p6_ratios_longctx-b$b.json $P6/longctx-7B-b$b-s[012].jsonl > b200/analysis/p6_longctx_b$b.md; } &
done; wait
