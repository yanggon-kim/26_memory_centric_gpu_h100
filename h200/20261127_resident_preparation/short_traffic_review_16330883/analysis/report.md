# R18 optimized full-device B1/C4096 traffic review

Three independent acquisitions reproduced from raw evidence. Full-64 DynamicCache and unchanged StaticCache reference, actual full-graph 132-SM placement, source and sampled isolation gates passed. All three clean clock gates failed. Qualified clean latency and achieved bandwidth remain NA.

| Acquisition | DRAM read B/selected token | DRAM write B/selected token | L2 requested B/selected token | Clean clock pass |
|---|---:|---:|---:|---|
| 0 | 65081613994.666664 | 50226261.333333336 | 100327181888.0 | false |
| 1 | 65081769301.333336 | 50456234.666666664 | 100330300608.0 | false |
| 2 | 65081937749.333336 | 50302720.0 | 100329013962.66667 | false |

Counters cover three selected ticks 4/5/6 with denominator three. Counter duration is instrumented. The unprofiled aggregate covers 63 decode ticks, so it cannot supply a matched three-tick bandwidth denominator. L2 totals are requested traffic, not hit rate. No per-layer traffic, occupancy, optimized restriction, energy or serving conclusion follows.

Attempted: fresh native NCU permission control, actual graph placement, strict dual HF reference, controlled memory_settle_v3 history, and three paired clean/counter acquisitions. All failures retained; no favorable trial selection or clock setting changes.

Resume: implement and validate a matched unprofiled three-tick event window and intrusion control, then qualify source/placement/output/isolation/clocks for each comparison. Restricted traffic needs its own verified path.

Reproduction command (reads original shared evidence; observer output only):
```sh
/usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -B h200/20261127_resident_preparation/verify_short_traffic_observer.py --root h200/20261129_job16330883_priority/gpu1 --acquisitions 3
```

Raw original and independent copied inputs are bound by SHA-256 in results/evidence_copy_receipt.json. The source parent remains active; this observer unit is separately checkpointed and archived.
