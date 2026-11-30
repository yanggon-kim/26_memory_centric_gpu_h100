# Native model KV functional prerequisites

No deployment timing or serving qualification. Preserve known-data component, metadata-only model controls and intrusive payload proof separately. At initial setup, no GPU measurements had been made.

- Limitation R21 scratch quota (2026-11-30T04:51:15.072073+00:00): Scratch EDQUOT on producer runs/model mkdir; parent failure records and continuation mkdir also failed. No KV/performance/serving comparison from this attempt. Evidence: h200-connector-16340724.out; model/producer/logs/native_model_KV_functional.log; sacct FAILED1:0; lfs files996986/1000000, bytes belowquota. Tried: Node-local assets373.22s and runtime check7.71s passed. Canonical limitation writer also failed creating limitations.jsonl. Preserve existing records; inspect inode consumers.. Resume: Restore verified inode headroom, complete terminal metadata and archive, submit one replacement. No gate waived.

## Terminal disposition

Slurm FAILED1:0,2026-11-30T04:31:39Z–04:46:35Z,896seconds on2H200s (0.4977777778GPUh). Full64 eager16K reference and unchanged dynamic/StaticCache correctness passed, independently reviewed in results/terminal_reference_CPU_review.json. Known-data transport and counter permission passed only their declared functional scopes. Producer failed on mkdir before model initialization; no semantic capture or continuation ran. No performance or serving comparison is qualified. Exact retry follows storage recovery using the same pinned node-local assets and a fresh allocated pair/reference.
