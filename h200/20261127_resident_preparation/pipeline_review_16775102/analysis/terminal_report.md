# R40 H200 results: 8K physical prefill comparison and rejected model pilot

Three independent whole/chunk-1024 pairs passed strict full64 dual-HF, source/process, output/replay, serialization and archive review. The selected range covers the complete 8192-token cold input prefill plus its first selected token. This is physical DRAM/L2 traffic on one H200, not clean TTFT, achieved bandwidth, serving goodput or energy.

GPU: `GPU-5fdf3697-20d4-8564-a920-317ecda4e1a9`. Source identity: `579b11069f7b6fe2b13b932bca11c4abad49d1e8da76b0683dcb7ef14103e770`. History: `resident_prefill_budget_selected_v1`. No pooling with historical whole/chunk-256 cohorts.

| Condition | Median DRAM read GB | Median DRAM write GB | Median DRAM total GB | Median L2 GB |
|---|---:|---:|---:|---:|
| whole | 674.190526 | 135.497902 | 809.688338 | 4683.668634 |
| chunk1024 | 890.151904 | 135.382474 | 1025.534166 | 4559.155305 |

GB means decimal 10^9 bytes. Exact bytes and all three paired ratios: `results/physical_summary.json`.

Chunk/whole paired DRAM-total ratios: 1.266516, 1.276634, 1.266277. Chunking at1024 increased selected-range DRAM traffic in this cohort. This does not establish a clean latency or serving penalty.

The stock16K model priming pilot initialized with `InprocClient`, then failed at `model_prefill_condition.py:44` because it required internal and external request IDs to be identical. Zero conditioning requests or target trials completed. Pinned vLLM source normally randomizes internal IDs and preserves external IDs in outputs; the actual return value was not logged. This is a helper failure, not a clock rejection. R39 timeout causality remains unresolved. Evidence: `results/model_failure_audit.json`, `results/request_id_source_inspection.json`, and the preserved raw log.

Bounded attempt: fresh full64 controls and model-before-NCU serialization; no automatic retry. Resume after publication with a versioned internal/external mapping repair that retains exact prompt/output/token/drain checks; continue producer/connector attribution and eligible full-GPU traffic. No clean timing, sustainable goodput or primary J/token claim.

Review: `results/physical_review.json`; serialization/log audit: `results/startup_audit.json`; model failure audit: `results/model_failure_audit.json`; terminal accounting and strict archives: `../allocation_closeout_16775102/results/partial_terminal_check.json`. Run roots are sealed and unchanged. Every333 canonical and28 private source file was preserved before repair.
