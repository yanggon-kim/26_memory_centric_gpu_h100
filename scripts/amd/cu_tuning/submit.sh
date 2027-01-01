#!/usr/bin/env bash
# Freeze a release of the committed campaign code (scripts plus built libraries) and submit one job.
# Usage: submit.sh <name> <partition> <HH:MM:SS> <lanes-file> [sbatch args...]     DRY=1 prints without submitting
set -euo pipefail
name=$1; part=$2; tl=$3; lanes=$(realpath "$4"); shift 4
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"; repo=$(cd "$here/../../.." && pwd); cd "$repo"
WORK=${WORK:-/work1/proj_blaisetine/yanggon}
[ -z "$(git status --porcelain -- scripts/amd/cu_tuning scripts/amd/vllm_in_container.sh)" ] || { echo "uncommitted changes" >&2; exit 1; }
sha=$(git rev-parse HEAD); rel=$WORK/cut_release/$sha
if [ ! -e "$rel/READY" ]; then
  mkdir -p "$rel"; git archive "$sha" scripts/amd scripts/sitecustomize.py | tar -x -C "$rel"; echo "$sha" > "$rel/RELEASE_COMMIT"
  bash "$rel/scripts/amd/cu_tuning/build.sh" "$rel/lib" > "$rel/build.log"; (cd "$rel/lib" && sha256sum *.so > SHA256SUMS); touch "$rel/READY"
fi
case $part in *8x) n=8;; *) n=1;; esac
grep -v '^#' "$lanes" | grep . | nl -v0
[ "${DRY:-0}" = 1 ] && exit 0
mkdir -p "$WORK/cut_lanes"; cp "$lanes" "$WORK/cut_lanes/${name}_$(date +%Y%m%d_%H%M%S).txt"
sbatch -p "$part" -N 1 -n $n -t "$tl" -J "cut-$name" --export=ALL,CUT_REL=$rel,CUT_LANES=$WORK/cut_lanes/$(ls -t "$WORK/cut_lanes" | grep "^${name}_" | head -1),CUT_NAME=$name,CUT_NGPU=$n "$@" \
  "$rel/scripts/amd/cu_tuning/cut.sbatch"
