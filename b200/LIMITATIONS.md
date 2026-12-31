# B200 limitations

| Constraint | Effect | Handling |
|---|---|---|
| NCU denied (`ERR_NVGPUCTRPERM`) | Physical HBM bytes, cache hit rates, stalls and physical arithmetic intensity are `NA` | Useful-byte streams, CUDA events, Nsight Systems; no retries or bypasses |
| SMs are granted in multiples of 8 (148 for full) | 50% and 75% are approximated by 72 (48.6%) and 112 (75.7%) | Report granted counts |
| Driver-level SM proof covers plain streams only | No whole-step claim yet | Repeat the proof inside vLLM graph replay |
| 50 GB root disk | 32B and larger BF16 weights do not fit | `/dev/shm` (volatile, counts as RAM) or `skipped-budget` |
| Agent's training limits its accelerator kernel optimization ability | A null tuning result may reflect the search | Consult documentation, validate against stock, report the search scope |

## Measurement corrections

- **Prefill power excursion.** A B8/4096 prefill trips the software power cap and drops the SM clock from 1965 MHz to about 1400 MHz. The drop persists into a 20-step decode window and hits full allocations hardest, so it hid a ~20% SM penalty (`pilot-1.5b*.jsonl`, kept as invalid for curve claims). Trials now settle 0.3 s after the prefill barrier, use four untimed ticks instead of the planned two (asynchronous scheduling has steps in flight), and are excluded when the window-end clock is below 1950 MHz or a throttle reason is active. This changes the preregistered trial after seeing pilot data. Long sustained decode is measured separately, where throttling is part of the result.
- **Isolated projection timing.** Host-launched screens overstated kernels under ~10 us by the launch cost (`screen_eager/`). Selection uses CUDA-graph replay screens only.
- **FlashInfer `cake` attention** ran at ~230 ms per step in this decoder at the four counts tried (`lock_attempt1/`). The cause was not isolated; it is excluded, not judged.
- **Custom `frag` projection kernel** (weights pre-packed in tensor-core fragment order) passed correctness checks but lost to retuned cuBLASLt on nearly every shape and count.
- **cuBLASLt search** covers algorithms returned by the heuristic for several SM-count targets, not every configuration the library supports.
- **Tuned token divergence (open).** At 7B B8/4096, tuned variants agree with native stock on about 91-92% of greedy tokens (stock reduced counts: 100%). Equivalence claims for affected cells wait for the preregistered logits check (`scripts/p2_logits.sh`, queued).
