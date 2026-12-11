# R46: H200 32K whole versus chunk4096 physical prefill

All six arms independently reproduced after terminal parent/step accounting, full64 dynamic/unchanged StaticCache HF correctness, own-reference shutdown, source/process/closed-monitor/thermal checks and strict archive verification.

GPU: `GPU-286cf717-0a0b-40c8-1501-96f62fb6a5c4`. Source: `576bc1e7fc78ba6a93f61abc36f10ccd830ac19e78405cb91f5872030c346af6`.

The selected interval is complete input prefill plus the first selected token. The table reports decimal GB of physical bytes, with one row per fresh acquisition.

| Acquisition | Condition | DRAM read GB | DRAM write GB | DRAM total GB | L2 GB |
|---|---|---:|---:|---:|---:|
| 0 | whole | 2588.986056 | 540.945727 | 3129.931784 | 23039.570085 |
| 0 | chunk4096 | 2931.708989 | 540.956102 | 3472.665092 | 21900.337312 |
| 1 | whole | 2578.614544 | 541.010330 | 3119.624875 | 23038.286994 |
| 1 | chunk4096 | 2927.326639 | 541.014830 | 3468.341468 | 21905.527974 |
| 2 | whole | 2586.621711 | 540.945175 | 3127.566885 | 23037.570654 |
| 2 | chunk4096 | 2926.923142 | 540.950732 | 3467.873874 | 21899.714190 |

| Acquisition | chunk/whole DRAM read | write | total | L2 |
|---|---:|---:|---:|---:|
| 0 | 1.132377280 | 1.000019179 | 1.109501846 | 0.950553210 |
| 1 | 1.135232346 | 1.000008316 | 1.111781579 | 0.950831456 |
| 2 | 1.131562118 | 1.000010274 | 1.108808861 | 0.950608661 |

Median physical DRAM total: whole 3127.566885 GB; chunk4096 3468.341468 GB. Paired total-byte ratios span 1.108808861–1.111781579.

These are physical-traffic results. They do not establish clean TTFT, achieved bandwidth, causal producer cost, semantic kernel attribution, goodput or primary energy. All raw clock variation is retained. Earlier chunk256/chunk1024/source cohorts remain separate.

The other GPU was stopped deliberately by its thermal guard after observing86C, thermal_active=true and clock-event bit32. The native actor exited withSIGTERM(-15) after one full64 warmup and no accepted trials. This does not prove intrinsic compiler failure. Recovered343 text artifacts and3 mappings remain partial diagnostics. Evidence: `h200/20261127_resident_preparation/compiler_thermal_review_16951498/results/review.json` and the separately sealed thermal recovery root. No unchanged retry on the blocked device; retain the verified eager curve and continue eligible traffic/serving.

Evidence: `results/physical32K4096_review.json`, `results/physical_summary.json` and the strict archive receipts linked by the independent review.
