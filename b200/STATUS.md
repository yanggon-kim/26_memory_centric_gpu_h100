# B200 status

Campaign started 2026-12-31. Current run: `b200/runs/20261231T051129Z-p0`. **P0 in progress; no decode timing exists yet.**

| Item | State |
|---|---|
| Inventory | Recorded in `env/` of the run |
| Hypothesis, cases, thresholds | Locked in `b200/configs/preregistration.json` before decode timing |
| SM restriction, plain CUDA streams | Granted count equals distinct `%smid` count at every tested point; 8-SM granularity, 148 max |
| SM restriction inside vLLM CUDA Graphs | **Not tested yet** |
| Nsight Compute counters | Denied (`ERR_NVGPUCTRPERM`), one attempt |
| Nsight Systems CUDA trace | Works |
| vLLM 0.36.0 / Torch 2.14.0 environment | Installing at `/workspace/envs/vllm036` |

The Nsight Systems check displayed two probe-kernel durations. They are not calibrated bandwidth results and set no threshold.

## Next commands

```bash
nvcc -O3 -arch=sm_100 b200/scripts/sm_probe.cu -lcuda -o build/sm_probe
./build/sm_probe 148 112 72
uv venv --python python3.12 /workspace/envs/vllm036
VIRTUAL_ENV=/workspace/envs/vllm036 uv pip install vllm==0.36.0
```

Then: one vLLM generation, SM proof inside graph replay, and the P1 case 1.5B B8/4096 at 148, 112 and 72 SMs.
