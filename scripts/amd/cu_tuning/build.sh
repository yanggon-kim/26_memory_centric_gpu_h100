#!/usr/bin/env bash
# Build the campaign libraries (CPU only, at most 4 compiler processes) inside the vLLM container. Objects are cached by
# source hash in $WORK/cut_release/libcache, so an unchanged source is not recompiled.
# Usage: scripts/amd/cu_tuning/build.sh <outdir> [source ...]
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORK=${WORK:-/work1/proj_blaisetine/yanggon}
SIF=${AMD_VLLM_SIF:-$WORK/containers/vllm_rocm7.14.1_cdna_ubuntu24.04_py3.14_pytorch_2.11_vllm_0.23.0.sif}
out=$1; shift; cache=$WORK/cut_release/libcache; mkdir -p "$out" "$cache"
srcs=("$@"); [ ${#srcs[@]} -gt 0 ] || srcs=("$here"/*.hip)
one() {
  local f=$1 b h; b=$(basename "$f" .hip); h=$({ cat "$f"; basename "$SIF"; } | sha256sum | cut -c1-20)
  if [ ! -e "$cache/$h.so" ]; then
    apptainer exec --cleanenv --home "$WORK/container_home" -B /work1 -B /home1 "$SIF" \
      hipcc -O3 -std=c++17 -fPIC -shared --offload-arch=gfx942 --offload-arch=gfx950 "$f" -lhipblaslt -o "$cache/$h.$$.tmp"
    mv "$cache/$h.$$.tmp" "$cache/$h.so"
  fi
  cp "$cache/$h.so" "$out/lib$b.so"; echo "built $out/lib$b.so src=$h so=$(sha256sum "$out/lib$b.so" | cut -c1-16)"
}
pids=(); for f in "${srcs[@]}"; do one "$f" & pids+=($!); [ ${#pids[@]} -lt 4 ] || { wait "${pids[0]}"; pids=("${pids[@]:1}"); }; done
for p in "${pids[@]}"; do wait "$p"; done
