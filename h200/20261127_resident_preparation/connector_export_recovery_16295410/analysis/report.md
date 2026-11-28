# R14 connector export recovery

The original controller stopped before SQLite export. Its reports and archive remain immutable. CPU recovery and original GPU functional/isolation proof are reviewed separately from clean performance.

- Limitation R14_export_missing_role_environment: Original export omitted role_environment/H200_SESSION_CONFIG; supervisor used expired historical2026-10-16default cutoff and returned pending/exit1 before process spawn. Evidence: Original producer/logs/export_supervisor.log empty; no connector_nsys_export process/log; original export_trace passed no env; supervisor defaultcutoff/early return retained in source snapshots. Tried: Parent completed normally; raw profiles archived; future exporter repaired to pass current role environment;5CPU supervision tests passed. Resume: Recover original archived reports on CPU into preparation; verify actual source/functional/actor-completion/launch coverage. Preserve original failure and archive. No GPU recapture or clean-performance inference..

## CPU recovery outcome

Both original actors passed the full12request functional/source/monitor gates and synchronized completion verification. Independent CPU exports recovered both original reports; all23selected archived inputs were verified against archive members and rehashed after export. Original controller failure remains preserved.

| Role | Launch-correlated kernels | API-linked kernels | Unmatched kernels | All selected kernel union ms |
|---|---:|---:|---:|---:|
| producer | 914 | 128 | 786 | 2221.453864 |
| consumer | 57710 | 128 | 57582 | 1344.246748 |

| Role | Observed API scope | Kernel records | Kernel union ms | Explicit request IDs |
|---|---|---:|---:|---:|
| producer | P2pNcclConnector.save_kv_layer | 64 | 15.022916 | 0 |
| producer | P2pNcclEngine.send | 64 | 57.921785 | 1 |
| consumer | P2pNcclEngine.recv | 64 | 142.667366 | 0 |
| consumer | P2pNcclConnector.start_load_kv | 64 | 10.187833 | 0 |

All kernels in each actor report are launch-correlated within the selected metadata request, with no ambiguous/missing API association, foreign owner or outside-window launch. This is structural coverage. API-associated unions overlap and must not be added to infer compute or wire time. Unassigned request ownership stays unassigned. Matched intrusion calibration, semantic layer attribution, independent repeated profiles, physical DRAM/link counters, clean decoder-event latency, deployed goodput and primary energy remain unresolved. The clock-rejected clean producer cohort is not upgraded.

Recovery command: `/usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -B h200/20261127_resident_preparation/recover_completed_connector_16295410.py`. Existing immutable output means a future rerun needs a newly versioned output root.

- Limitation R14_API_attribution_scope: Recovered source/functional/isolation/launch structure passes, but786producer and57582consumer kernels have no connector API label; semantic layer compute and clean producer penalty remain unresolved. Evidence: results/recovery.json; full explicit/unassigned API mappings, source/monitor/completion proofs, original reports and CPU SQLite exports retained. Tried: Recovered both actual raw profiles on CPU with180second per-export bound, verified23archived inputs, strict12request contract and actual completion protocol; retained every unmatched kernel and overlapping interval. Resume: Use independently versioned semantic attribution and matched instrumentation calibration before quantitative producer-cost claims. Continue eligible long-context/traffic/serving measurements; no reclassification of unmatched kernels as compute, no sum of overlapping API times, no upgrade of clock-rejected clean cohort..
