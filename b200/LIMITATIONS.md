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
- **1.5B B1/1024: 88 and 72 SMs are void, and the other counts rest on a noisy baseline.** The tuned full-GPU baseline ranges 1.29-2.11 ms within a start while stock is steady at 1.496, so paired medians understate the slowdown (72 SMs: +0.7% by medians, +6 to +8% by fastest trials). Host-side delay is the suspected cause, not proven. `analysis/p2_floor.py` voids any pass whose fastest-trial ratio exceeds 5% in any start. This guard was added after seeing the data and can only remove passes.
- **1.5B B8 baseline shift.** T(148) is about 3% slower in starts 2-3 than in starts 0-1, which flatters reduced counts there. Starts 0-1 are the conservative reading.
- **Logits check: preregistered limit exceeded.** At 7B B8, 12 of 28 tuned cells exceed the 0.5 maximum difference, including tuned kernels on the full GPU. Every token divergence is at a stock top-2 gap of at most 0.125. The limit is not relaxed. An FP32-GEMM control (`scripts/p2_logits_ref.py`) was added afterwards to tell rounding noise from lost accuracy.
- **Double-registration crash.** The first P3, P4 and P7 launches crashed on import with no data; logs are kept in `failed_import/` and `*-failed-import/`.
- **P3 GEMM segfault.** `p3_trace.py --gemm` crashed (exit 139) after the 7B B8 breakdown was fully written. The likely cause is a green context freed while its stream was in use; not proven. `p3_gemm.py` replaces it.
- **P3 breakdown is one instrumented trial per variant.** 7B B8 T148 shows about 586 us/step of GPU idle gap, unlike every other variant (34-44 us). Compare kernel busy time there, not span.
- **P4 attempt 1 (hang).** The first case stalled at the first helper trial until its 900 s limit; the second was stopped. Loading all measurement kernels before starting the helper removed the hang, consistent with lazy loading needing a context-wide wait. Logs: `failed_hang/`.
- **P4 attempt 2 (invalid).** Every helper level slowed decode from 3.4 to 120-770 ms, while the helper moved only 0.03 TB/s. All helper threads polled a stop flag in host memory. With one polling thread and a device-side flag, the victim's FMA rate stays within about 2% of idle. Data: `failed_host_polling/`, not used.
- **P4 helper side effects.** Launch time for tiny eager kernels still rises from 4-6 to as much as 17 us under some helpers (`p4_selftest.py`), cause not isolated. The compute-only helper is therefore the control.
- **P4 attempt 3 (superseded).** Helper and bandwidth probe read the same 8 GiB buffer, so the probe could hit lines the helper had cached. At 72 SMs the heaviest load read 6.44 TB/s, above the next lighter load (5.83), while decode was slower. This overstates delivered bandwidth and inflates E_BW. Data: `superseded_shared_buffer/`. The helper now has its own buffer with disjoint chunks per block, and readings fall monotonically.
- **P4 scope.** E_BW comes from one engine start per case and from contention, not from a clean bandwidth cut: loaded latency and L2 pressure change too. At 96 SMs the L2-resident helper lowers the streaming probe as much as `hbm_low` (6.67 TB/s) but slows decode far less at B8 (+2% against +7%), so the probe alone does not fully describe the interference.
