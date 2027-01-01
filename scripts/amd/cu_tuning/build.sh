#!/usr/bin/env bash
# Build the campaign libraries (CPU only, one compiler process) inside the vLLM container.
# Usage: scripts/amd/cu_tuning/build.sh <outdir> [source ...]
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORK=${WORK:-/work1/proj_blaisetine/yanggon}
SIF=${AMD_VLLM_SIF:-$WORK/containers/vllm_rocm7.14.1_cdna_ubuntu24.04_py3.14_pytorch_2.11_vllm_0.23.0.sif}
out=$1; shift; mkdir -p "$out"
srcs=("$@"); [ ${#srcs[@]} -gt 0 ] || srcs=("$here"/*.hip)
for f in "${srcs[@]}"; do
  b=$(basename "$f" .hip)
  apptainer exec --cleanenv --home "$WORK/container_home" -B /work1 -B /home1 "$SIF" \
    hipcc -O3 -std=c++17 -fPIC -shared --offload-arch=gfx942 --offload-arch=gfx950 ${HIP_EXTRA:-} "$f" -lhipblaslt -o "$out/lib$b.so"
  echo "built $out/lib$b.so $(sha256sum "$out/lib$b.so" | cut -c1-16)"
done
