#!/bin/bash
set -euo pipefail
cd /storage/scratch1/6/jkim4112/gpullm/02_mem_centric/26_memory_centric_gpu_h100
test "${SLURM_JOB_ID:-}" = 16616778
export CUDA_HOME=/usr/local/pace-apps/spack/packages/linux-rhel9-x86_64_v3/none-none/cuda-13.0.1-ne4hey4ce57lmd34nixeikyfribdqln3
export CUDA_INSTALL_PATH="$CUDA_HOME"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=4
export HF_HUB_CACHE=/storage/scratch1/6/jkim4112/models/h200_priority_hub
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
unset PYTHONPATH PYTHONHOME LD_PRELOAD LD_LIBRARY_PATH LIBRARY_PATH CPATH CUDA_INJECTION64_PATH NVBIT_INSTRUMENTATION_ENABLED H200_SESSION_CONFIG
source h200/20261204_job16616778_locality_stage/results/locality.env
export PATH="$H200_LOCAL_LAUNCHERS_DIR:$(dirname "$H200_LOCAL_RUNTIME_PYTHON"):$CUDA_HOME/bin:$PATH"
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h200_clean_bytecode_16616778_XXXXXX)"
exec "$H200_LOCAL_RUNTIME_PYTHON" -u h200/20261127_resident_preparation/contention_clean_followup_16616778/run.py \
  --source "$PWD/h200/20261204_job16616778_contention_prefill_competition" \
  --root "$PWD/h200/20261127_resident_preparation/job16616778_clean_contention"
