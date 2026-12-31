# B200 limitations

| Constraint | Effect | Handling |
|---|---|---|
| NCU denied (`ERR_NVGPUCTRPERM`) | Physical HBM bytes, cache hit rates, stalls and physical arithmetic intensity are `NA` | Useful-byte streams, CUDA events, Nsight Systems; no retries or bypasses |
| SMs are granted in multiples of 8 (148 for full) | 50% and 75% are approximated by 72 (48.6%) and 112 (75.7%) | Report granted counts |
| Driver-level SM proof covers plain streams only | No whole-step claim yet | Repeat the proof inside vLLM graph replay |
| 50 GB root disk | 32B and larger BF16 weights do not fit | `/dev/shm` (volatile, counts as RAM) or `skipped-budget` |
| Agent's training limits its accelerator kernel optimization ability | A null tuning result may reflect the search | Consult documentation, validate against stock, report the search scope |
