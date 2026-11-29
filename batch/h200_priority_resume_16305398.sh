#!/bin/bash
# Controlled fresh step inside the existing held allocation; never sbatch this.
set -euo pipefail
test "${SLURM_JOB_ID:-}" = 16305398
repo=/storage/scratch1/6/jkim4112/gpullm/02_mem_centric/26_memory_centric_gpu_h100
cd "$repo"
export CUDA_HOME=/usr/local/pace-apps/spack/packages/linux-rhel9-x86_64_v3/none-none/cuda-13.0.1-ne4hey4ce57lmd34nixeikyfribdqln3
export CUDA_INSTALL_PATH="$CUDA_HOME" PATH="$CUDA_HOME/bin:$PATH"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=4
export HF_HUB_CACHE=/storage/scratch1/6/jkim4112/models/h200_priority_hub
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
unset PYTHONPATH PYTHONHOME LD_PRELOAD LD_LIBRARY_PATH LIBRARY_PATH CPATH CUDA_INJECTION64_PATH NVBIT_INSTRUMENTATION_ENABLED
h200_bytecode_cache=$(mktemp -d "/tmp/h200_resume_python_${UID}_${SLURM_JOB_ID}_XXXXXX")
export PYTHONPYCACHEPREFIX="$h200_bytecode_cache"
unset PYTHONDONTWRITEBYTECODE
trap 'rm -rf -- "$h200_bytecode_cache"' EXIT
export H200_VISIBILITY_MANIFEST="/tmp/h200_resume_visibility_${SLURM_JOB_ID}_${UID}.json"
bootpy=/usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3
runtime=/storage/scratch1/6/jkim4112/envs/h200_priority_20261125/bin/python
"$bootpy" scripts/h200_allocated_visibility.py --output "$H200_VISIBILITY_MANIFEST"
CUDA_VISIBLE_DEVICES=$("$bootpy" -c 'import json,os; print(json.load(open(os.environ["H200_VISIBILITY_MANIFEST"]))["selected_cuda_visible_devices"])')
export CUDA_VISIBLE_DEVICES CUDA_DEVICE_ORDER=PCI_BUS_ID
"$runtime" - <<'PY'
import json,os,socket,sys
from pathlib import Path
sys.path.insert(0,'scripts')
from h200_priority_campaign import prior_kv_software_validation,load
assert os.environ['SLURM_JOB_ID']=='16305398'
assert socket.gethostname().split('.')[0]=='atl1-1-03-020-11-0'
visibility=load(os.environ['H200_VISIBILITY_MANIFEST'])
expected=['GPU-65a6b105-6e04-92aa-fa60-593cfe4d76ca','GPU-7838118b-b9d4-2865-898f-f2dc79e741e7']
assert visibility['gpu_uuids']==expected
for name in ('20261128_job16305398_priority','20261128_job16305398_priority_repair1'):
    assert not list((Path('h200')/name).glob('gpu*/session.json')), 'a numerical cohort already exists'
assert load('h200/20261128_job16305398_bootstrap_repair1/STATUS.json')['status']=='blocked'
assert not Path('h200/20261128_job16305398_priority_repair2').exists()
proof=Path('h200/20261128_job16305398_priority_repair1/results/P0_real_hf_kv.json')
prior_kv_software_validation(proof,load('h200/20261125_priority_preparation/qwen32b_smoke.json'))
actual=load(proof);assert actual['devices']==expected and actual['monitor_failures']==[]
import pynvml as nv
nv.nvmlInit()
try:
    for uuid in expected:
        assert not nv.nvmlDeviceGetComputeRunningProcesses(nv.nvmlDeviceGetHandleByUUID(uuid)), 'owned GPU is not idle'
finally:nv.nvmlShutdown()
print(json.dumps({'status':'held_pair_fresh_proof_idle_resume_preflight_passed','job_id':'16305398','GPU_UUIDs':expected}),flush=True)
PY
"$runtime" -u scripts/h200_priority_campaign.py --cuda "$CUDA_HOME" \
  --core-first --prior-kv-pilot "$repo/h200/20261128_job16305398_priority_repair1/results/P0_real_hf_kv.json" \
  --eager-first --resident-first --resident-batch 1 --resident-context 16384 \
  --resident-conditioned --coordinator-suffix repair2
