set -euo pipefail
source /storage/scratch1/6/jkim4112/gpullm/02_mem_centric/26_memory_centric_gpu_h100/h200/20261130_job16374593_locality_stage/results/locality.env
export CUDA_HOME=/usr/local/pace-apps/spack/packages/linux-rhel9-x86_64_v3/none-none/cuda-13.0.1-ne4hey4ce57lmd34nixeikyfribdqln3
export CUDA_INSTALL_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$H200_LOCAL_LAUNCHERS_DIR:$(dirname "$H200_LOCAL_RUNTIME_PYTHON"):$PATH"
export PYTHONPYCACHEPREFIX=/tmp/h200_longoutput2048_16374593_bytecode
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=4
unset PYTHONPATH PYTHONHOME LD_PRELOAD LD_LIBRARY_PATH LIBRARY_PATH CPATH CUDA_INJECTION64_PATH NVBIT_INSTRUMENTATION_ENABLED
exec "$H200_LOCAL_RUNTIME_PYTHON" -u /storage/scratch1/6/jkim4112/gpullm/02_mem_centric/26_memory_centric_gpu_h100/h200/20261127_resident_preparation/longoutput2048_preparation_16374593/launch_controller.py --root /storage/scratch1/6/jkim4112/gpullm/02_mem_centric/26_memory_centric_gpu_h100/h200/20261127_resident_preparation/longoutput2048_case_16374593
