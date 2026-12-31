#!/bin/bash
# One sequential queue: a stage starts only when the previous one has returned.
for s in p2_logits p34_all p6_scale p6_rest; do echo "=== $s $(date -u +%H:%M:%S)"; bash b200/scripts/$s.sh; done
