# R45: H200 16K whole versus chunk4096 physical prefill

All six arms independently reproduced after terminal parent/step accounting, full64 dynamic/unchanged StaticCache HF correctness, own-reference shutdown, source/process/closed-monitor/thermal checks and strict archive verification.

GPU: `GPU-08d345dc-08ac-061a-6911-a5b4a1a612c9`. Source: `707cc6c7d6c8269ff656121063e408646cdf1884d93dbd2958a60df569ce9a4e`.

The selected interval is complete input prefill plus the first selected token. The table reports decimal GB of physical bytes, with one row per fresh acquisition.

| Acquisition | Condition | DRAM read GB | DRAM write GB | DRAM total GB | L2 GB |
|---|---|---:|---:|---:|---:|
| 0 | whole | 1303.588354 | 270.996248 | 1574.584601 | 10092.993613 |
| 0 | chunk4096 | 1463.251163 | 270.996806 | 1734.247970 | 9636.102961 |
| 1 | whole | 1297.946138 | 270.995491 | 1568.941629 | 10075.925382 |
| 1 | chunk4096 | 1465.290493 | 270.994451 | 1736.284945 | 9637.565605 |
| 2 | whole | 1299.120698 | 270.994929 | 1570.115627 | 10071.206065 |
| 2 | chunk4096 | 1471.084838 | 270.996833 | 1742.081671 | 9639.561125 |

| Acquisition | chunk/whole DRAM read | write | total | L2 |
|---|---:|---:|---:|---:|
| 0 | 1.122479469 | 1.000002062 | 1.101400311 | 0.954731899 |
| 1 | 1.128930123 | 0.999996164 | 1.106660001 | 0.956494341 |
| 2 | 1.132369641 | 1.000007024 | 1.109524446 | 0.957140690 |

Median physical DRAM total: whole 1570.115627 GB; chunk4096 1736.284945 GB. Paired total-byte ratios span 1.101400311–1.109524446.

These are physical-traffic results. They do not establish clean TTFT, achieved bandwidth, causal producer cost, semantic kernel attribution, goodput or primary energy. All raw clock variation is retained. Earlier chunk256/chunk1024/source cohorts remain separate.

The other allocated GPU failed its compiler-origin diagnostic before trials because the native process exited with SIGSEGV (-11). Its cause is unresolved; an AOT serialization warning preceded the crash. Recovered partial exports and stale metadata retain their failed-run label. The independent failed-case audit is in `h200/20261127_resident_preparation/compiler_partial_review_16915213/results/compiler_failure_review.json`. A distinct cache-serialization diagnostic is proposed; it requires versioned source and GPU qualification.

Evidence: `results/physical16K4096_review.json`, `results/physical_summary.json` and the strict archive receipts linked by the independent review.
