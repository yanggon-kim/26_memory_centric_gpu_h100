#!/bin/bash
#SBATCH -J cut
#SBATCH -N 1
#SBATCH -o /work1/proj_blaisetine/yanggon/cut_%j.out
# CU-tuning campaign job. Runs from a frozen release (git archive of one commit), see submit.sh.
# CUT_REL release dir; CUT_LANES file with one shell command line per GPU lane ('{root}' = run root, '{py}' = container python
# on this release). Lane i gets HIP_VISIBLE_DEVICES=i. Lines after the GPU count run as soon as a lane is free.
set -uo pipefail
WORK=${WORK:-/work1/proj_blaisetine/yanggon}
REL=${CUT_REL:?}; LANES=${CUT_LANES:?}; NAME=${CUT_NAME:?}
root=$WORK/results_amd/amd_$(date +%Y%m%d)_${NAME}_job${SLURM_JOB_ID}
mkdir -p "$root/done"; cp "$LANES" "$root/lanes.txt"; cp "$REL/RELEASE_COMMIT" "$root/"
status() { echo "$(date +%FT%T) $*" | tee -a "$root/RUN_STATUS.log"; }
ng=$(rocm-smi --showid 2>/dev/null | grep -c "Device Name" || true); [ "$ng" -ge 1 ] || ng=1
[ -n "${CUT_NGPU:-}" ] && ng=$CUT_NGPU
status "start $(hostname) gpus=$ng release=$(cat "$REL/RELEASE_COMMIT")"
{ rocm-smi; rocm-smi --showdriverversion --showmemuse --showcomputepartition --showmemorypartition; lscpu | head -20; } > "$root/node.txt" 2>&1
export AMD_EXTRA_ENV_BASE="CUT_LIB=$REL/lib"
mapfile -t cmds < <(grep -v '^#' "$root/lanes.txt" | grep .)
next="$root/.next"; echo 0 > "$next"
take() { ( flock 9; i=$(cat "$next"); echo $((i + 1)) > "$next"; echo "$i" ) 9> "$root/.lock"; }
lane() {
  local g=$1 i c rc
  while i=$(take); [ "$i" -lt "${#cmds[@]}" ]; do
    c=${cmds[$i]//\{root\}/$root}; c=${c//\{py\}/$REL/scripts/amd/vllm_in_container.sh $REL/scripts/amd/cu_tuning}
    status "lane $g step $i start: $c"
    HIP_VISIBLE_DEVICES=$g AMD_EXTRA_ENV="CUT_LIB=$REL/lib,HIP_VISIBLE_DEVICES=$g,SLURM_JOB_ID=$SLURM_JOB_ID,DEBUG_HIP_DYNAMIC_QUEUES=${CUT_DYNQ:-0},CUT_MIXED=${CUT_MIXED:-0}" \
      timeout -k 60 "${CUT_STEP_S:-28800}" bash -c "$c" > "$root/step_$i.log" 2>&1; rc=$?
    echo $rc > "$root/done/step_$i.rc"; status "lane $g step $i rc=$rc"
  done
}
for g in $(seq 0 $((ng - 1))); do lane "$g" & done; wait
(cd "$root" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
status "COMPLETE"
