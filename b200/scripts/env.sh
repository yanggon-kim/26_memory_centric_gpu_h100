# Source before every B200 run.
export VENV=/workspace/envs/vllm036
export PATH=$VENV/bin:/usr/local/cuda/bin:$PATH
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
