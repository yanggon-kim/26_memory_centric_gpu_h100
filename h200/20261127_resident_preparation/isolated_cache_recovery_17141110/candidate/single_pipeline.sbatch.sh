#!/bin/bash
# Independent1Kphysical controls; requires separately verified future activation.
#SBATCH --job-name=yg-h200-1k-cache
#SBATCH --account=gts-dmahajan7
#SBATCH --partition=gpu-h200
#SBATCH --qos=embers
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H200:1
#SBATCH --mem=196G
#SBATCH --time=01:45:00
#SBATCH --time-min=01:30:00
#SBATCH --exclude=atl1-1-02-014-9-0,atl1-1-02-012-23-0,atl1-1-02-012-2-0
#SBATCH --no-requeue
#SBATCH --output=h200-1k-controls-%j.out
set -euo pipefail
test "$#" -gt 0 # explicit preceding job and continuation scope
test -n "${H200_LOCAL_ASSET_PLAN:-}" # require verified node-local assets
repo=/storage/scratch1/6/jkim4112/gpullm/02_mem_centric/26_memory_centric_gpu_h100
cd "$repo"
/usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -B h200/20261127_resident_preparation/isolated_cache_recovery_17141110/candidate/allocation_entrypoint.py --verify-source-only
# Fail before staging/model startup if metadata quota cannot support this run.
# Keep this receipt node-local so EDQUOT cannot prevent recording rejection.
/usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -B scripts/h200_quota_guard.py \
  --minimum-files 10000 --output "/tmp/h200_quota_admission_${UID}_${SLURM_JOB_ID}.json"
exec 9>.git/h200_priority_batch.lock
flock -n 9
test "$(git --no-optional-locks branch --show-current)" = codex/h200-phase01
git --no-optional-locks merge-base --is-ancestor 7843c845 HEAD
git --no-optional-locks merge-base --is-ancestor f2bc4f90 HEAD
export CUDA_HOME=/usr/local/pace-apps/spack/packages/linux-rhel9-x86_64_v3/none-none/cuda-13.0.1-ne4hey4ce57lmd34nixeikyfribdqln3
export CUDA_INSTALL_PATH="$CUDA_HOME" PATH="$CUDA_HOME/bin:$PATH"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=4
# Per-job node-local bytecode hints: no regenerated .pyc files on scratch.
h200_bytecode_cache=$(mktemp -d "/tmp/h200_python_${UID}_${SLURM_JOB_ID}_XXXXXX")
export PYTHONPYCACHEPREFIX="$h200_bytecode_cache"
unset PYTHONDONTWRITEBYTECODE
trap 'rm -rf -- "$h200_bytecode_cache"' EXIT
export HF_HUB_CACHE=/storage/scratch1/6/jkim4112/models/h200_priority_hub
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
unset PYTHONPATH PYTHONHOME LD_PRELOAD LD_LIBRARY_PATH LIBRARY_PATH CPATH CUDA_INJECTION64_PATH NVBIT_INSTRUMENTATION_ENABLED
h200_task_cpus=${SLURM_CPUS_PER_TASK:-8}
test "$h200_task_cpus" -ge 8
export H200_VISIBILITY_MANIFEST="/tmp/h200_native_visibility_${SLURM_JOB_ID}_${UID}.json"
srun --ntasks=1 --cpus-per-task="$h200_task_cpus" --gpus-per-task=1 --gpu-bind=none \
  bash -c 'set -euo pipefail
    /usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 h200/20261127_resident_preparation/isolated_cache_recovery_17141110/candidate/visibility.py --output "$H200_VISIBILITY_MANIFEST"
    CUDA_VISIBLE_DEVICES=$(/usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -c '\''import json,os; print(json.load(open(os.environ["H200_VISIBILITY_MANIFEST"]))["selected_cuda_visible_devices"])'\'')
    export CUDA_VISIBLE_DEVICES CUDA_DEVICE_ORDER=PCI_BUS_ID
    h200_runtime_python=/storage/scratch1/6/jkim4112/envs/h200_priority_20261125/bin/python
    if test -n "${H200_LOCAL_ASSET_PLAN:-}"; then
      h200_stage_root="$PWD/h200/$(date +%Y%m%d)_job${SLURM_JOB_ID}_locality_stage"
      timeout --signal=INT --kill-after=30s 900s /usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -B scripts/h200_locality_bootstrap.py stage --plan "$H200_LOCAL_ASSET_PLAN" --root "$h200_stage_root"
      source "$h200_stage_root/results/locality.env"
      export PATH="$H200_LOCAL_LAUNCHERS_DIR:$(dirname "$H200_LOCAL_RUNTIME_PYTHON"):$PATH"
      h200_runtime_python="$H200_LOCAL_RUNTIME_PYTHON"
    fi
    exec "$h200_runtime_python" -u h200/20261127_resident_preparation/isolated_cache_recovery_17141110/candidate/allocation_entrypoint.py "$@"' h200-native "$@"
