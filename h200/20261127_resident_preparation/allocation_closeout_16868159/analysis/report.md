# R43: complete H200 whole versus chunk-1024 physical prefill traffic

Both contexts passed independent review of three fresh paired acquisitions on their own allocated H200. All twelve captures, full64 dynamic/unchanged StaticCache correctness, exact source/process provenance, own stopped-startup barriers, closed monitors, thermal guards and strict archive checks passed. Job16868159 and all steps completed successfully.

| Context | Whole median DRAM GB | Chunk1024 median DRAM GB | Paired chunk/whole DRAM ratios |
|---|---:|---:|---|
| 16384 | 1576.430067 | 2079.272400 | 1.320979, 1.316255, 1.319557 |
| 32704 | 3195.092038 | 4215.297623 | 1.315050, 1.319304, 1.331089 |

GB uses decimal bytes. Totals cover the selected complete input-prefill plus first selected token range, with selected-condition-only replay history. Application replay passes are not independent acquisitions. Raw per-acquisition reads, writes and L2 bytes are in results/physical_summary.json.

The paired DRAM totals characterize these captured whole/chunk1024 executions. They do not qualify clean TTFT, achieved bandwidth, producer penalty, serving goodput or primary energy. The two contexts use distinct devices and are not pooled with each other, R41/R42 partials, chunk256 results or older replay histories. Source, clocks and all scope restrictions remain in the independent reviews.

Reproduction (exclusive outputs): `/usr/bin/python3 -B h200/20261127_resident_preparation/physical_review_16868159/summarize.py`.

Allocation: 2263s, 1.257222222 allocated GPU-hours, counted once. All parent/step records completed0:0. Source, review and watcher unit archives remain to be sealed.

Six archives strictly verified: parent and both cases, exact source epoch, independent scientific review and terminal watcher. Both16K/32K physical contrasts passed. No cleanTTFT/BW/producer/serving/energy inference. Full campaign remains active. Next: safe ff-only pull, bounded compiler-attribution preparation, and an independent eligible chunk4096 case before another sequential two-H200 reservation.
