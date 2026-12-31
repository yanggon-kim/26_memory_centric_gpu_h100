#!/bin/bash
. b200/scripts/env.sh
while pgrep -f p1_final.sh >/dev/null; do sleep 5; done
P3=b200/runs/$(date -u +%Y%m%dT%H%M%SZ)-p3; mkdir -p $P3; echo "P3 $P3"
./build/stream_ceiling 7 148,144,136,128,112,96,88,72,56,40 > $P3/stream.jsonl 2> $P3/stream.err; echo "stream exit $?"
P2=b200/runs/$(date -u +%Y%m%dT%H%M%SZ)-p2; mkdir -p $P2; echo "P2 $P2"
for m in 1.5B 7B; do for b in 8 1; do
  PYTHONPATH=b200/scripts python b200/scripts/proj_screen.py $P2/screen-$m-b$b.jsonl $m $b 148,112,96,72 2>$P2/screen-$m-b$b.err; echo "screen $m B$b exit $?"
done; done
