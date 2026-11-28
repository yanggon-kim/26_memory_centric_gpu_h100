# Rejected-isolation CUDA copy diagnostics

The original consumer remains rejected for its final unavailable ancestry sample. All numbers below are diagnostic observations from one instrumented metadata request, not a qualified traffic or performance comparison. No new GPU work ran.

## Literal exported copy records

| Role | Exported kind | Copy records | Sum of literal bytes fields | Duration sum (ms) | Active union (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| producer | CUDA_MEMCPY_KIND_HTOD | 72 | 856141 | 0.102304 | 0.102304 |
| producer | CUDA_MEMCPY_KIND_DTOD | 3 | 131112 | 0.002528 | 0.002528 |
| producer | CUDA_MEMCPY_KIND_DTOH | 1 | 8 | 0.002400 | 0.002400 |
| consumer | CUDA_MEMCPY_KIND_DTOH | 113 | 3355443704 | 61.227703 | 61.227703 |
| consumer | CUDA_MEMCPY_KIND_HTOD | 618 | 3356231647 | 61.160253 | 61.160253 |
| consumer | CUDA_MEMCPY_KIND_DTOD | 189 | 4032 | 0.138560 | 0.138560 |

These are the exported CUDA activity bytes fields. They are not physical DRAM/HBM/link bytes or calibrated bandwidth. copyCount is retained without multiplying bytes; its semantics are not qualified. A missing copy table is unavailable rather than measured zero.

## Host-pool API payloads and launch scopes

| Role | Selected-request store payload (bytes) | Selected-request load payload (bytes) | Unresolved launches | Outside-window launches | Non-single copyCount records |
| --- | ---: | ---: | ---: | ---: | ---: |
| producer | 0 | 0 | 0 | 0 | 0 |
| consumer | 3355443200 | 3355443200 | 0 | 0 | 0 |

| Role | Innermost observed API scope / exported copy kind | Records | Literal bytes fields |
| --- | --- | ---: | ---: |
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

Numeric agreement of scoped copy totals with recorded host payload counts is a reconciliation only. Per-event request ownership can remain unassigned in the NVTX sidecar. NCCL device kernels, unmatched copies, metadata/bookkeeping, overlapping intervals and missing event kinds must remain separate; no wire-time or producer-penalty attribution follows from summing API names.

## Evidence and reproduction

- Original capture archive SHA256: 01c62d3f9b9cd93c92b4af9469359d739813d90df2ad35dabb6e1196b0873590
- Source SQLite exports and request ledgers are pinned by the already archived rejected-isolation recovery. Current bytes are rehashed before parsing.
- Source/reproducer hashes, complete copy rows, unresolved records and exact request IDs are in results/summary.json and per-role JSON files.
- Reproducer: /usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -B h200/20261127_resident_preparation/recover_rejected_connector_copies.py /storage/scratch1/6/jkim4112/gpullm/02_mem_centric/26_memory_centric_gpu_h100/h200/20261127_resident_preparation/connector_recovery_16291556 /storage/scratch1/6/jkim4112/gpullm/02_mem_centric/26_memory_centric_gpu_h100/h200/20261127_resident_preparation/connector_copy_recovery_16291556_fresh
- Resume: obtain a fresh complete current-pair capture that passes the original strict source/functional/isolation/coverage gates, calibrate instrumentation, and acquire physical counters before bandwidth/traffic or clean timing conclusions.

## Harness scope

The consumer has50 host-store copies and50 host-load copies, each set totaling3.125GiB, matching the selected request ledger. The frozen functional harness explicitly waits for all native send completions before publishing the first token and admitting the consumer (`scripts/h200_native_model_pilot.py`, functional_synchronization). This serialized functional route does not establish deployed connector behavior or explain a clean producer penalty. The original isolation rejection remains binding.

- Limitation rejected_connector_copy_scope: Recovered CUDA copy rows reconcile3.125GiB host store and restore within a serialized functional route; original final consumer isolation sample remains rejected. No deployed-serving, physical HBM/link byte, bandwidth, clean timing or producer-penalty conclusion follows.. Evidence: results/summary.json; per-role copy rows; original archived R12monitor and frozen functional_synchronization ledger. Tried: Rehashed input exports and selected ledgers; process-scoped API association; literal per-record bytes without copyCount multiplication; unmatched activity retained.. Resume: Fresh accepted capture with source/functional/isolation gates and instrumentation calibration; acquire physical counters for physical traffic claims..
