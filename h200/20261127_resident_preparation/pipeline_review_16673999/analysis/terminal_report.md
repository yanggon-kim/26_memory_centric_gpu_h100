# R35 terminal scientific review

The 16K whole/chunk-256 physical-prefill comparison is independently verified on GPU-5ab89b6c-e4a6-4d35-9f7c-bd249ef49cb3. All six selected-range captures, full64 dynamic/StaticCache HF references, replay-prefix coverage, source/process provenance, thermal records and archive members/checksums passed. The range covers the complete16384-input prefill plus first selected token. Precision is BF16; seed20261013.

| Condition | DRAM read GB | DRAM write GB | DRAM total GB | L2 GB |
|---|---:|---:|---:|---:|
| whole | 1307.408118784 | 270.997144320 | 1578.408799744 | 10097.129211840 |
| chunk256 | 4430.839344128 | 364.146663936 | 4794.999725568 | 12338.198180480 |

Entries are medians of three independent captures per condition. Paired chunk/whole DRAM-read ratios are 3.389025309, 3.394322901, 3.365311072. These quantify physical traffic for this cohort only; earlier8K results use a different UUID/source scope and are not pooled.

Process-wide SM clock ranges345–1980MHz include startup and instrumented replay. Raw clocks are retained. This qualifies physical totals, not clean TTFT, achieved bandwidth, ordinary latency, serving goodput or primary energy. NCU durations remain instrumented. Other chunk budgets,32K and detailed attribution remain unfinished.

The separate4K eager80/52SM contention pilot passed all three placement/overlap and clock checks. Clean acquisition0 retained10trials per idle/memory100/arithmetic100 arm; arithmetic clock1770–1980MHz violates the original5%envelope. The intended3x3x10 contrast is incomplete and unqualified; no ratio is reported. No favorable retry, normalization or cross-job pooling. A distinct supported arithmetic50 configuration is only a future candidate and requires a new bounded pilot.

Job16673999 completed0:0 from00:54:22 to01:40:21UTC on2026-12-06,2759seconds, two H200s:1.532777778GPU-hours. Not preempted.32Kprefill was deferred by the declared5400second admission bound, preserving the complete16K comparison.

Evidence: results/c16384_prefill.json, results/c16384_physical_summary.json, results/c4096_pilot.json, results/c4096_clean.json. Original sealed run roots were read only throughout review. Source preservation: sibling source_epoch_preservation_14424_16673999/results/preservation.json.

Reproduction commands are in terminal_review_commands.txt. After the three readers: `/usr/bin/python3 -B h200/20261127_resident_preparation/pipeline_review_16673999/summarize_prefill.py`. Reader and summary outputs are exclusive; retain previous attempts.
