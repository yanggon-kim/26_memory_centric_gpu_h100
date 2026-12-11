# Retained H200 physical prefill traffic

Each ratio compares three fresh chunked/whole pairs within its own device/source/history cohort. Different cohorts are displayed together for visibility; they are not pooled or treated as a matched budget/context sweep.

| Context | Budget | Cohort | Pair 0 | Pair 1 | Pair 2 |
|---:|---:|---|---:|---:|---:|
| 8192 | 256 | R33 | 2.925243 | 2.921833 | 2.920313 |
| 8192 | 1024 | R40 | 1.266516 | 1.276634 | 1.266277 |
| 8192 | 4096 | R44 | 1.072307 | 1.071987 | 1.075047 |
| 16384 | 256 | R35 | 3.037896 | 3.041802 | 3.020234 |
| 16384 | 1024 | R43 | 1.320979 | 1.316255 | 1.319557 |
| 16384 | 4096 | R45 | 1.101400 | 1.106660 | 1.109524 |
| 32704 | 256 | R37 | 3.149064 | 3.146832 | 3.080982 |
| 32704 | 1024 | R43 | 1.315050 | 1.319304 | 1.331089 |

![Physical DRAM ratios](physical_traffic_overview.png)

The interval is complete prefill plus first selected token. Raw profiler traffic totals support these ratios; they do not establish clean TTFT, achieved bandwidth, semantic timing, goodput or energy. Application replay passes are not independent acquisitions. GPU UUIDs, source identities, source hashes and strictly verified archives are retained in results/overview.json. The32K/chunk4096 cell is pending job16951498 and has no plotted value.
