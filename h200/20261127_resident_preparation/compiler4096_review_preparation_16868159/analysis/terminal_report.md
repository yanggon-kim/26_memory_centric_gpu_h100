# R44: H200 8K whole versus chunk4096 physical prefill

All six arms independently reproduced after terminal parent/step accounting, full64 dynamic/unchanged StaticCache HF correctness, own-reference shutdown, source/process/closed-monitor/thermal checks and strict archive verification.

GPU: `GPU-90510df2-57d7-8d2a-2e07-fc0c5dc97cf5`. Source: `eba571c5f24509eb989148c5be79250556a2d5100a33560155a6880a6e8abf6e`.

The selected interval is complete input prefill plus the first selected token. The table reports decimal GB of physical bytes, with one row per fresh acquisition.

| Acquisition | Condition | DRAM read GB | DRAM write GB | DRAM total GB | L2 GB |
|---|---|---:|---:|---:|---:|
| 0 | whole | 672.738661 | 135.498455 | 808.237116 | 4689.405802 |
| 0 | chunk4096 | 731.179198 | 135.499517 | 866.678716 | 4523.406652 |
| 1 | whole | 674.359925 | 135.498569 | 809.858494 | 4697.425369 |
| 1 | chunk4096 | 732.656045 | 135.501470 | 868.157515 | 4522.814601 |
| 2 | whole | 674.184315 | 135.497319 | 809.681634 | 4701.261027 |
| 2 | chunk4096 | 734.943106 | 135.502384 | 870.445490 | 4525.159929 |

| Acquisition | chunk/whole DRAM read | write | total | L2 |
|---|---:|---:|---:|---:|
| 0 | 1.086869598 | 1.000007844 | 1.072307493 | 0.964601240 |
| 1 | 1.086446596 | 1.000021408 | 1.071986676 | 0.962828410 |
| 2 | 1.090121929 | 1.000037377 | 1.075046602 | 0.962541731 |

Median physical DRAM total: whole 809.681634 GB; chunk4096 868.157515 GB. Paired total-byte ratios span 1.071986676–1.075046602.

These are physical-traffic results. They do not establish clean TTFT, achieved bandwidth, causal producer cost, semantic kernel attribution, goodput or primary energy. All raw clock variation is retained. Earlier chunk256/chunk1024/source cohorts remain separate.

The other allocated GPU failed its compiler-origin diagnostic before trials because a PosixPath in the actual configuration ledger was not JSON serializable. Its partial exports and stale starting/running metadata are retained under their failed-run label. The independent failed-case audit is in `h200/20261127_resident_preparation/compiler_partial_review_16891958/results/compiler_failure_review.json`. A bounded serialization repair is CPU-prepared but requires a new source cohort and GPU qualification.

Evidence: `results/physical8K4096_review.json`, `results/physical_summary.json` and the strict archive receipts linked by the independent review.
