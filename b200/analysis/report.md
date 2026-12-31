# B200 decode with fewer SMs: report

**Status: first pass (P0 to P7) complete.** A second kernel round (P8), prompted by the batch-32 trace and an external code review, is being measured; its results will replace the affected rows. First-pass numbers stay in the linked tables.

Qwen2.5 Instruct in BF16 on one NVIDIA B200 (148 SMs), vLLM 0.36.0 with full-decode CUDA graphs. SM limits use CUDA Green Contexts. "Tuned" means the matmul algorithm per projection and the attention SM-count setting were selected separately for each SM count, including the full GPU. Slowdown is T(s)/T(148) − 1, tuned against tuned. A count passes when the upper end of its 95% paired bootstrap interval is at most 5%.

## Answer

At batch 1 and 8 with 4K prompts, tuned decode on 7B, 14B and 32B stays within 5% on **88 of 148 SMs (59%)**. 72 SMs (49%) fails for all of them. This is not general: 7B at batch 32 fails at every reduced count tested, and prefill slows far more than decode (57% at 72 SMs for a 4K prompt).

| Model | Batch | Smallest passing SMs tested | Slowdown there % [95% CI] | At 72 SMs % | Stock kernels at the passing count, vs stock full GPU % | Data |
|---|--:|--:|--:|--:|--:|---|
| 1.5B | 1 | 112 (76%) | +3.92 [2.99, 4.76] | +9.6 | +9.79 | [p2](p2_tuned.md) |
| 1.5B | 8 | **72 (49%)** | +3.22 [1.12, 3.34] | +3.2 | +26.0 | [p2](p2_tuned.md) |
| 7B | 1 | 88 (59%) | +4.47 [4.00, 4.74] | +8.7 | +5.4 | [p2](p2_tuned.md) |
| 7B | 8 | 88 (59%) | +3.85 [3.28, 4.19] | +6.5 | +11.4 | [p2](p2_tuned.md) |
| 14B | 8 | 88 (59%) | +4.54 [4.15, 4.82] | +6.1 | +12.7 | [p6](p6_14B_b8.md) |
| 32B | 1 | 88 (59%) | +3.00 [2.90, 3.26] | +8.3 | +4.7 | [p6](p6_32B_b1.md) |
| 32B | 8 | 88 (59%) | +3.49 [3.09, 3.54] | +6.0 | +7.8 | [p6](p6_32B_b8.md) |
| 7B | 64 | 88 (59%), borderline | +4.76 [4.63, 4.99] | +12.7 | +10.4 | [p6](p6_7B_b64.md) |
| 7B | 32 | **none** | at 112: +9.69 [9.31, 9.80] | +10.3 | none | [p6](p6_7B_b32.md) |

![Step time by SM count](figures/step_time_by_sms.png)

## The five motivation questions

**1. Does decode use little arithmetic per byte?** Yes for these shapes, by logical bytes. A dense projection does B FLOP per weight byte, so 1 to 64 here, against a measured machine balance of 210 FLOP/B at 148 SMs and 124 at 72. Physical HBM traffic is unavailable (counters denied). [Roofline](p3_roofline.md).

**2. How much compute headroom is usable?** About 40% of SMs for 7B to 32B at batch 1 and 8, within 5%. Not 50%, except 1.5B at batch 8. See the table above and the counterexample below.

**3. Can software recover the loss?** In most cases, partly. Reusing the full-GPU kernels at 88 SMs costs 13 to 17% for 14B B8, 32B B1 and 32B B8; reselecting them for 88 SMs costs 3 to 5%. The exceptions are batch 1 on 7B and 1.5B, where the full-GPU choice is already about right down to 88 SMs, and 7B B32, where retuning recovers only 1 to 4 points. Tuning also speeds up the full GPU by 3 to 16%, so part of any gain over stock has nothing to do with SM count.

**4. What breaks first?** Request parallelism is the best-supported explanation at batch 8. Streaming reads hold about 7.3 TB/s from 148 to 72 SMs with 8 blocks per SM, but lose 41% with 2 blocks per SM. In the 7B B8 trace at 72 SMs, attention delivers 2.60 TB/s with the full-GPU setting and 3.65 when retuned. This does not isolate a hardware unit, and other causes remain open. [Request patterns](p5_requests.md). At batch 32 the cause is attention: it accounts for 386 of the 414 us per step added at 112 SMs, in one instrumented trial. It launches 128 blocks, which fit one wave on 148 SMs but probably not on fewer. [Trace](p6_trace.md).

**5. Would more bandwidth help?** Probably, conditionally. When a helper on other SMs took bandwidth away, a 1% bandwidth loss cost 0.6 to 0.8% step time at 7B B8 and 0.7 to 0.9% at 7B B1; a compute-only helper cost almost nothing. Going above installed bandwidth is extrapolation: about 7% more delivered bandwidth would offset the 96-SM loss and about 11% the 72-SM loss at 7B B8. One engine start per case. [Sensitivity](p4_bandwidth.md).

## Strongest counterexamples

- **7B at batch 32** loses 9 to 10% at every count from 112 to 72 SMs, in three starts with no excluded trials.
- **Prefill** on stock kernels: a 4K prompt takes 25% longer at 96 SMs and 57% longer at 72. In mixed serving at 80% load with 1K prompts and 128-token answers, median time per output token rises from 6.7 to 11.2 and 12.6 ms (medians of three passes). [Serving](p6_serving.md).
- **Long contexts**, 7B with kernels tuned at 4K: at batch 8, 88 SMs fails at 16K (+6.2%) and 32K (+7.7%) while 96 SMs passes (+3.2%, +2.5%). At batch 1, 88 SMs still passes (+3.7%, +3.2%). [Batch 8](p6_longctx_b8.md), [batch 1](p6_longctx_b1.md).
- **Energy**: at 7B B8, tuned decode uses 0.354 J/token on 148 SMs and 0.360 on 72. Savings of 1.5 to 7% come from tuning, not from using fewer SMs; unused SMs stay powered. [Energy](p7_energy.md).

## Accuracy

Greedy tokens change only at near ties (FP32 top-2 gap at most 0.25), for stock and tuned alike. 1.5B B8 passes the preregistered logits check. 7B, 14B B8 and 32B B8 exceed its 0.5 limit on some logits, and so does stock against an FP32 reference. Typical (RMS) tuned error is close to stock, up to about 45% higher in the worst case. Isolated maxima reach 7.0 for tuned 14B and 6.4 for tuned 32B, against 3.9 and 2.1 for stock; their cause is unknown. Task quality was not tested. [7B, 1.5B](p2_accuracy.md), [14B, 32B, 7B B32](p6_accuracy.md).

## What remains unknown

- Physical HBM traffic, cache hit rates and stall reasons (counters denied).
- Whether better kernels exist. The search covers cuBLASLt heuristic candidates, a custom fragment-order kernel and vLLM's CuTe skinny GEMM. An external text-only review and a wider search are in [external_review](../external_review/README.md) and P8.
- Clean boundaries: counts between 72 and 88, and between 112 and 148, were not measured with tuned kernels.
- Die area, stack count, package feasibility, or energy of a chip built with fewer SMs. This experiment turns SMs off; it does not remove them.

## Reproduce

Commands assume the repository root and `. b200/scripts/env.sh`.

| Result | Raw data | Regenerate |
|---|---|---|
| Tuned decode | `runs/*-p2/confirm-*` | `python b200/analysis/tuned.py b200/runs/*-p2/confirm-*.jsonl` |
| Larger models and batches | `runs/*-p6/confirm-*` | `bash b200/analysis/p6_all.sh` |
| Roofline, request patterns | `runs/*-p3/` | `python b200/analysis/roofline.py` |
| Serving, prefill | `runs/*-p6/serving-*` | `python b200/analysis/serving.py` |
| Figures | tables above | `/workspace/envs/plot/bin/python b200/analysis/plots.py` |

Excluded trials, failed runs and corrections are in [LIMITATIONS.md](../LIMITATIONS.md).
