# R14 CUDA copy and host-payload reconciliation

Both original GPU actors passed the full functional, source, sampled monitor and synchronized-completion gates. This CPU analysis uses only archived reports and ledgers; no new GPU work ran. All counts below describe one instrumented metadata request per role.

| Role | Exported copy kind | Records | Literal bytes fields | Duration sum ms | Active union ms |
|---|---|---:|---:|---:|---:|
| producer | CUDA_MEMCPY_KIND_HTOD | 72 | 856141 | 0.101248 | 0.101248 |
| producer | CUDA_MEMCPY_KIND_DTOD | 3 | 131112 | 0.002528 | 0.002528 |
| producer | CUDA_MEMCPY_KIND_DTOH | 1 | 8 | 0.002336 | 0.002336 |
| consumer | CUDA_MEMCPY_KIND_DTOH | 113 | 3355443704 | 62.045270 | 62.045270 |
| consumer | CUDA_MEMCPY_KIND_HTOD | 618 | 3356231647 | 61.208831 | 61.208831 |
| consumer | CUDA_MEMCPY_KIND_DTOD | 189 | 4032 | 0.143264 | 0.143264 |

A missing copy table means unavailable, not measured zero. `bytes` is the literal exported activity field and is never multiplied by `copyCount`. These are not physical HBM/NVLink counters or calibrated bandwidth.

| Role | Recorded store payload bytes | Recorded load payload bytes | Unresolved launches | Outside launches | Non-single copyCount |
|---|---:|---:|---:|---:|---:|
| producer | 0 | 0 | 0 | 0 | 0 |
| consumer | 3355443200 | 3355443200 | 0 | 0 | 0 |

| Role | Observed API scope / exported kind | Records | Literal bytes fields |
|---|---|---:|---:|
| producer | unmatched / CUDA_MEMCPY_KIND_HTOD | 8 | 331853 |
| producer | unmatched / CUDA_MEMCPY_KIND_DTOD | 3 | 131112 |
| producer | P2pNcclConnector.save_kv_layer / CUDA_MEMCPY_KIND_HTOD | 64 | 524288 |
| producer | unmatched / CUDA_MEMCPY_KIND_DTOH | 1 | 8 |
| consumer | TensorMemoryPool.store_tensor / CUDA_MEMCPY_KIND_DTOH | 50 | 3355443200 |
| consumer | unmatched / CUDA_MEMCPY_KIND_HTOD | 504 | 264159 |
| consumer | unmatched / CUDA_MEMCPY_KIND_DTOD | 189 | 4032 |
| consumer | P2pNcclConnector.start_load_kv / CUDA_MEMCPY_KIND_HTOD | 64 | 524288 |
| consumer | TensorMemoryPool.load_tensor / CUDA_MEMCPY_KIND_HTOD | 50 | 3355443200 |
| consumer | unmatched / CUDA_MEMCPY_KIND_DTOH | 63 | 504 |

Numeric agreement between scoped copy totals and recorded host payloads is a reconciliation. Unassigned event ownership remains unassigned. The functional route serializes handoff and is instrumented; this is not a loaded serving or clean producer-penalty measurement. Durations overlap and cannot be summed as an end-to-end breakdown.

Source archive, SQLite, ledger, helper and reproducer hashes are in `results/summary.json`. Complete copy rows and unresolved events are retained in the per-role JSON files.

Reproduction command: `/usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -B h200/20261127_resident_preparation/reconcile_connector_copies_16295410.py`. Immutable output means another run needs a newly versioned output root.

- Limitation R14_copy_payload_scope: Literal CUDA activity bytes and host-spill payloads can be reconciled, but do not measure physical HBM/link traffic or clean transfer bandwidth. Evidence: results/summary.json and complete per-role copy records; archived source members reverified before/after CPU analysis. Tried: Process-scoped CUDA API correlation and same-thread NVTX association; all unmatched/unresolved/outside records and copyCount retained; no byte multiplier or GPU execution. Resume: Acquire matched physical counters and independent instrumentation calibration in a separately admitted case before bandwidth, wire-time or deployment claims. Keep current queued job and its frozen numerical sources unchanged..
