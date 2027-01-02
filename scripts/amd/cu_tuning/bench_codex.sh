#!/usr/bin/env bash
# Import kernel libraries written in $WORK/codex_kern, build them with our flags, and benchmark them on two GPU types.
# usage: bench_codex.sh <tag> <B list> <lib> [lib ...]
set -euo pipefail
cd "$(dirname "$0")"; tag=$1; B=$2; shift 2
for l in "$@"; do cp "$WORK/codex_kern/$l.hip" .; done
./build.sh "$WORK/bin/cut" $(printf '%s.hip ' "$@") | cut -c1-100
L=$(IFS=,; echo "$*")
# two halves of the shape list run on separate nodes so each answer arrives sooner
echo "{py}/kbench.py --libs $L --B $B --shapes 5120x55296,27648x5120,5120x7168,5120x5120 --out {root}/kb.jsonl" > lanes/kb_${tag}_a.txt
echo "{py}/kbench.py --libs $L --B $B --shapes 3584x37888,18944x3584,3584x4608,3584x3584 --out {root}/kb.jsonl" > lanes/kb_${tag}_b.txt
git add "${@/%/.hip}" bench_codex.sh lanes/kb_${tag}_*.txt
git commit -qm "cu_tuning: kernel benchmark $tag ($L)" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01HosjJD9Q8QrKxmdMM6TWby"
for h in a b; do for g in mi300x:mi3001x mi350x:mi3501x; do
  ./submit.sh "${g%%:*}_kb_${tag}$h" "${g##*:}" 00:05:00 lanes/kb_${tag}_$h.txt | tail -1; done; done
