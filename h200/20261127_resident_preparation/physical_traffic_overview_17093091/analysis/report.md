# Retained H200 physical prefill traffic

Each ratio compares three fresh chunked/whole pairs within its own device/source/history cohort. The ten cohorts are shown together for visibility; they are not pooled or a matched cross-budget/context sweep.

| Context | Budget | Cohort | Pair 0 | Pair 1 | Pair 2 |
|---:|---:|---|---:|---:|---:|
| 1024 | 256 | R50 | 2.296155 | 2.295931 | 2.295868 |
| 8192 | 256 | R33 | 2.925243 | 2.921833 | 2.920313 |
| 8192 | 1024 | R40 | 1.266516 | 1.276634 | 1.266277 |
| 8192 | 4096 | R44 | 1.072307 | 1.071987 | 1.075047 |
| 16384 | 256 | R35 | 3.037896 | 3.041802 | 3.020234 |
| 16384 | 1024 | R43 | 1.320979 | 1.316255 | 1.319557 |
| 16384 | 4096 | R45 | 1.101400 | 1.106660 | 1.109524 |
| 32704 | 256 | R37 | 3.149064 | 3.146832 | 3.080982 |
| 32704 | 1024 | R43 | 1.315050 | 1.319304 | 1.331089 |
| 32704 | 4096 | R46 | 1.109502 | 1.111782 | 1.108809 |

![Physical DRAM ratios](physical_traffic_overview.png)

R50 adds the accepted1Kwhole/chunk256contrast (paired DRAM ratios2.296155/2.295931/2.295868). The interval is complete prefill plus first selected token, not clean TTFT. Raw selected app-range totals do not establish achieved bandwidth, semantic timing, goodput or energy. Application replay passes are not independent acquisitions. Different devices/source/history prevent attributing cross-cohort differences solely to context or budget. Unfilled1Kcells have no accepted distinct comparison here; no values are synthesized.

GPU UUIDs, exact numerical epochs, hashes and strict archive proofs are in results/overview.json. The previous nine-cohort overview and all source captures remain immutable. This is a CPU-only summary update, not new GPU evidence or a coverage increment. Qualified scientific subcase coverage remains approximately35%; clean timing, attribution and serving work remain unfinished.

The PNG was visually inspected: all ten accepted contrasts, both unfilled1Kcells, cohort labels and the scope caveat are readable. A fresh353numerical/5private hash check confirms queued job17093091source unchanged. See results/verification.json.
