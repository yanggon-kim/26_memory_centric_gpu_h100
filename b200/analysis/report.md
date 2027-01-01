# B200 decode with fewer SMs: report

**Status: final.** Two kernel rounds were measured. The second followed the batch-32 failure in the first and an external code review, so it is follow-up work, not part of the preregistered plan.

Qwen2.5 Instruct in BF16 on one NVIDIA B200 (148 SMs), vLLM 0.36.0 with full-decode CUDA graphs. SM limits use CUDA Green Contexts. "Tuned" means the matmul algorithm per projection and the attention kernel were selected separately for each SM count, including the full GPU. Slowdown is T(s)/T(148) − 1, tuned against tuned. A count passes when the upper end of its 95% paired bootstrap interval is at most 5%.

## Answer

With kernels chosen for the smaller SM count, **about half of the B200's SMs can be switched off** for 14B and 32B at batch 8 while 4K-prompt decode stays within 5% of the tuned full GPU (72 of 148 SMs). 7B needs 80 SMs at batch 8 and 32, and 88 at batch 1 and 64. At batch 32, 72 SMs passed in the first three starts but is borderline over nine. Stock kernels never pass at 88 SMs or fewer in the re-measured cases. Prefill does not keep up: a 4K prompt takes 57% longer at 72 SMs.

| Model | Batch | Smallest passing SMs tested | Slowdown there % [95% CI] | Next lower count tested % | First round: smallest passing SMs | Stock kernels at the passing count, vs stock full GPU % | Data |
|---|--:|--:|--:|--:|--:|--:|---|
| 14B | 8 | **72 (49%)** | +3.66 [3.29, 3.77], six starts | 64: +6.15, fail | 88 | +14.4 | [p8](p8_14B_b8.md), [pooled](p8_pooled.md) |
| 32B | 8 | **72 (49%)** | +4.02 [3.78, 4.11], six starts | 64: +5.89, fail | 88 | +9.4 | [p8](p8_32B_b8.md), [pooled](p8_pooled.md) |
| 1.5B | 8 | **72 (49%)** | +3.22 [1.12, 3.34] | 56: +10.4, fail | 72 | +26.0 | [p2](p2_tuned.md) |
| 7B | 8 | 80 (54%) | +2.30 [2.22, 2.79] | 72: +5.12, fail | 88 | +11.5 | [p8](p8_7B_b8.md) |
| 7B | 32 | 80 (54%) | +3.36 [3.06, 4.04], six starts | 72: +4.81 [4.58, 5.52], borderline over nine starts; 64: +6.54, fail | none | +12.4 | [p8](p8_7B_b32.md), [pooled](p8_pooled.md) |
| 7B | 64 | 88 (59%) | +3.48 [3.15, 3.55] | 80: +5.39, fail | 88 | +10.6 | [p8](p8_7B_b64.md) |
| 7B | 1 | 88 (59%) | +4.47 [4.00, 4.74] | 72: +8.7, fail | 88 | +5.4 | [p2](p2_tuned.md) |
| 32B | 1 | 88 (59%) | +3.00 [2.90, 3.26] | 72: +8.3, fail | 88 | +4.7 | [p6](p6_32B_b1.md) |
| 1.5B | 1 | 112 (76%) | +3.92 [2.99, 4.76] | 96: +5.3, inconclusive | 112 | +9.79 | [p2](p2_tuned.md) |

Batch-1 cases and 1.5B were not re-measured: the new attention kernel is slower in isolation at 7B batch 1 and 1.5B batch 8. 32B batch 1 was not screened. Their 80-SM point is untested.

![Step time by SM count](figures/step_time_by_sms.png)

## What changed in the second round

- **Attention.** The library kernel appears to fit one block per SM, so 128 blocks (7B, batch 32) need two passes below 128 SMs. The new kernel (`scripts/gqa_lib.cu`, started from the external reviewer's design) needs half the resources per block and no separate reduction. In isolation it is 16%, 11% and 8% faster at 112, 88 and 72 SMs at batch 32, and equal on the full GPU. It loses at 7B batch 1 and 8, where the library kernel stays. [Kernel screens](p8_kernels.md).
- **Matmuls.** A wider cuBLASLt search moved most choices by under 1%, and a few by 2 to 5% at reduced counts.
- **Rejected.** Splitting attention further, which both the reviewer and we expected to fix batch 32, made it slower. Splitting inside the new kernel is correct but does not beat the library at 7B batch 8.
- **Baseline.** The full GPU was offered every new kernel. It selected the new attention kernel for 7B B32, B64 and 32B B8, and kept the library kernel for 7B B8 and 14B B8. Against a full GPU that keeps the library attention kernel, no verdict at 80 or 72 SMs changes: the two full-GPU versions differ by 0.2 to 0.4%. [Baselines](p8_base.md).

## The five motivation questions

**1. Does decode use little arithmetic per byte?** Yes for these shapes, by logical bytes. A dense projection does B FLOP per weight byte, so 1 to 64 here, against a measured machine balance of 210 FLOP/B at 148 SMs and 124 at 72. Physical HBM traffic is unavailable (counters denied). [Roofline](p3_roofline.md).

**2. How much compute headroom is usable?** 41 to 51% of SMs for 7B to 32B (51% only for 14B and 32B at batch 8), depending on model and batch, within 5%. It depends on the kernels: the first round found 0% for 7B at batch 32.

**3. Can software recover the loss?** Mostly, and it has to be done per SM count. Reusing the full-GPU kernels at 72 SMs costs 13 to 22% in the five re-measured cases; reselecting them costs 4 to 7%. Tuning also speeds up the full GPU by 3 to 9% there, so part of any gain over stock has nothing to do with SM count.

**4. What breaks first?** Request parallelism is the best-supported explanation at batch 8. Streaming reads hold about 7.3 TB/s from 148 to 72 SMs with 8 blocks per SM, but lose 41% with 2 blocks per SM. In the 7B B8 trace at 72 SMs, attention delivers 2.60 TB/s with the full-GPU setting and 3.65 when retuned. This does not isolate a hardware unit, and other causes remain open. [Request patterns](p5_requests.md). At batch 32 the first-round loss was attention: 386 of the 414 us per step added at 112 SMs, in one instrumented trial. [Trace](p6_trace.md). A kernel with a smaller footprint removed most of it, which supports a block-occupancy cause; occupancy itself was not measured.

**5. Would more bandwidth help?** Probably, conditionally. When a helper on other SMs took bandwidth away, a 1% bandwidth loss cost 0.6 to 0.8% step time at 7B B8 and 0.7 to 0.9% at 7B B1; a compute-only helper cost almost nothing. Going above installed bandwidth is extrapolation: about 7% more delivered bandwidth would offset the 96-SM loss and about 11% the 72-SM loss at 7B B8. One engine start per case. [Sensitivity](p4_bandwidth.md).

## Strongest counterexamples

- **The result is a property of the kernels.** With the best kernels available in the first round, 7B at batch 32 lost 9 to 10% at every count from 112 to 72 SMs.
- **7B misses 5% at 72 SMs** at batch 8 (+5.1%), batch 64 (+7.0%) and batch 1 (+8.7%), and is borderline at batch 32.
- **Results shift by about 0.7 points between sessions.** Later starts with the same kernels read higher at 7B batch 32 and 64. Passes within that distance of 5% are borderline: that includes 7B B32 at 96 SMs (+4.7%). [All starts](p8_pooled.md).
- **Prefill** on stock kernels: a 4K prompt takes 25% longer at 96 SMs and 57% longer at 72. In mixed serving at 80% load with 1K prompts and 128-token answers, median time per output token rises from 6.8 ms to 11.3 at 96 SMs and 12.6 at 72 (medians of three passes). [Serving](p6_serving.md).
- **Long contexts**, 7B with kernels tuned at 4K: at batch 8, 88 SMs fails at 16K (+6.2%) and 32K (+7.7%) while 96 SMs passes (+3.2%, +2.5%). At batch 1, 88 SMs still passes (+3.7%, +3.2%). Not re-measured with the new kernels: in isolation the new attention kernel only ties the library at 16K and batch 8. [Batch 8](p6_longctx_b8.md), [batch 1](p6_longctx_b1.md).
- **Energy**: at 7B B8, tuned decode uses 0.354 J/token on 148 SMs and 0.360 on 72. Savings of 1.5 to 7% come from tuning, not from using fewer SMs; unused SMs stay powered. [Energy](p7_energy.md).

## Accuracy

Greedy tokens change only at near ties (FP32 top-2 gap at most 0.25), for stock and tuned alike. 1.5B B8 passes the preregistered logits check. 7B, 14B B8 and 32B B8 exceed its 0.5 limit on some logits, and so does stock against an FP32 reference. Typical (RMS) tuned error is close to stock, up to about 45% higher in the worst case. Isolated maxima reach 7.0 for tuned 14B and 6.4 for tuned 32B, against 3.9 and 2.1 for stock; their cause is unknown. Task quality was not tested. [7B, 1.5B](p2_accuracy.md), [14B, 32B, 7B B32](p6_accuracy.md). **Second round:** typical error stays close to stock for 7B (0.038 to 0.044 against 0.039 to 0.041) and 14B (up to 0.062 against 0.056). 32B B8 is higher at some counts, up to 0.045 against 0.031, with isolated maxima up to 5.6. Every first token difference is at a top-2 gap of at most 0.25. The 0.5 limit is still exceeded in every case, by stock too. [Second round](p8_accuracy.md).

## What remains unknown

- Physical HBM traffic, cache hit rates and stall reasons (counters denied).
- Whether better kernels exist. The search covers cuBLASLt heuristic candidates, a custom fragment-order kernel and vLLM's CuTe skinny GEMM. The second round adds explicit cuBLASLt configurations and one custom attention kernel, which uses the older `mma.sync` instructions. [External review](../external_review/README.md).
- Counts between 112 and 148, and 80 SMs for batch 1 and 1.5B, were not measured with tuned kernels.
- Mixed prompt lengths in the full decoder. The new attention kernel is correct on uneven lengths and faster there in isolation at 72 SMs (7B, batch 28: 28 against 37 us per layer), but step time was measured with equal lengths only.
- Serving and energy with the second-round kernels; both sections use first-round or stock kernels.
- Die area, stack count, package feasibility, or energy of a chip built with fewer SMs. This experiment turns SMs off; it does not remove them.

## Reproduce

Commands assume the repository root and `. b200/scripts/env.sh`.

| Result | Raw data | Regenerate |
|---|---|---|
| Tuned decode | `runs/*-p2/confirm-*` | `python b200/analysis/tuned.py b200/runs/*-p2/confirm-*.jsonl` |
| Larger models and batches | `runs/*-p6/confirm-*` | `bash b200/analysis/p6_all.sh` |
| Second kernel round | `runs/*-p8/` | `bash b200/analysis/p8_all.sh`, `python b200/analysis/logits_ref.py p8` |
| Roofline, request patterns | `runs/*-p3/` | `python b200/analysis/roofline.py` |
| Serving, prefill | `runs/*-p6/serving-*` | `python b200/analysis/serving.py` |
| Figures | tables above | `/workspace/envs/plot/bin/python b200/analysis/plots.py` |

Excluded trials, failed runs and corrections are in [LIMITATIONS.md](../LIMITATIONS.md).
