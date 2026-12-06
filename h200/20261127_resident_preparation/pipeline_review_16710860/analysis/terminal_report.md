# R37: qualified 16K eager contention and 32K physical prefill

Job 16710860 completed normally on two allocated H200s after 3276 seconds (1.82 GPU-hours). The parent and all steps ended successfully before first-hour preemption eligibility. Both completed comparisons independently reproduce against strict sealed archive checksums.

## 16K contention

Qwen2.5-32B BF16, batch 1, context 16384, full 64-token outputs; conditioned eager decoder on actual 80 SMs, disjoint owned competitor on 52 SMs. Three acquisitions each contain three treatments with three warmups and ten timed trials. Full dynamic/StaticCache reference, source, ownership, placement/selected-tick overlap, thermal and unchanged 5% clock gates pass.

| Treatment | Acquisition 0 ms/tick | Acquisition 1 | Acquisition 2 | Paired geometric latency ratio | 95% CI |
|---|---:|---:|---:|---:|---|
| idle | 22.913821 | 22.842352 | 22.869256 | 1 | reference |
| memory100 | 37.348289 | 37.160300 | 36.926923 | 1.623806 | 1.603899–1.643961 |
| arithmetic50 | 23.153349 | 23.064442 | 24.304933 | 1.027354 | 0.955093–1.105083 |

The streaming-memory treatment increases latency in this measured cohort. The arithmetic50 estimate has a 95% interval spanning unity; these three acquisitions do not establish a positive arithmetic slowdown at that confidence level. Intervals use three paired log acquisition-mean ratios (Student t, df=2), not thirty independent samples.

Limitations: this is an eager 80/52-SM cohort. Nominal 50% arithmetic duty is distinct from measured actual activity and physical HBM dose. Selected ticks 4–6 are traced in matched pilots; every clean tick is not traced. No optimized restriction, physical bandwidth, serving goodput, primary energy, above-stock-bandwidth or architecture benefit follows. The earlier 4K cohort has a different UUID/source and is retained separately.

## 32K physical prefill

The complete 32704-token input prefill plus first selected token is measured under `resident_prefill_selected_v1`. Whole and chunk256 each have three independent NCU application-range captures. Paired full64 smoke, dynamic/StaticCache references, exact prefix coverage, 63-step decode barrier, selected-only commands, replay outputs, counters, source, ownership, thermal and archive gates independently pass.

| Condition | Median DRAM read GB | Median DRAM write GB | Median DRAM total GB | Median L2 GB |
|---|---:|---:|---:|---:|
| whole | 2613.765823232 | 540.948677376 | 3154.715393792 | 23138.185980096 |
| chunk256 | 9176.936947200 | 750.353723904 | 9927.360486400 | 26546.914432640 |

Paired chunk256/whole DRAM-read ratios: 3.514042977, 3.510989928, 3.422735003.

Limitations: these are physical byte totals under the declared history protocol. Raw process SM clocks include startup/replay and remain unfiltered. Profiled duration is retained separately; ordinary TTFT, clean latency, achieved bandwidth, sustainable goodput and primary energy remain unqualified. Removing the unselected condition changes execution history relative to legacy 32K partial captures. No pooling or old/new runtime improvement ratio is claimed. The final chunk capture emitted an NCU slow-launch warning but completed within its bound and passed all replay/counter gates; its raw warning is preserved in the observer evidence.

## Reproduction and remaining scope

Readers have already run; outputs are exclusive. Use a fresh observer output name to repeat:

```bash
/usr/bin/python3 -B h200/20261127_resident_preparation/pipeline_review_16710860/clean_reader.py --root h200/20261206_job16710860_paired_pipeline_competition/c16384 --output <fresh-output.json>
/usr/bin/python3 -B h200/20261127_resident_preparation/pipeline_review_16710860/pilot_prefill_reader.py --kind prefill_traffic --root h200/20261206_job16710860_paired_pipeline_prefill_traffic/c32704 --output <fresh-output.json>
```

Reuse these controls and the separately qualified 4K contention, 8K/16K physical prefill and eager SM curves. Next prioritize producer/connector timing breakdown and full-versus-restricted decode workers on two allocated GPUs, with bounded implementation/clock pilots where required. Track decoder step latency and end-to-end goodput separately. Four/eight-GPU rows remain deferred. The overall campaign is unfinished.
