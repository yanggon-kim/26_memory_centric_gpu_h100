# prefill_traffic

Fresh owned UUID/source; see parent admission and per-case results. No qualification is inferred from exit status.

## P4a_prefill8K_a0_whole

physical_capture_passed_pending_external_review. Physical selected-range DRAM/L2 totals only; native output/prefix/replay and supervisor checks required. Clock variability and profiler/event intrusion prevent clean timing or causal bandwidth inference. Cold means no KV/prefix reuse, not cold weights. Evidence: results/P4a_prefill8K_a0_whole.json.

## P4a_prefill8K_a0_chunk256

physical_capture_passed_pending_external_review. Physical selected-range DRAM/L2 totals only; native output/prefix/replay and supervisor checks required. Clock variability and profiler/event intrusion prevent clean timing or causal bandwidth inference. Cold means no KV/prefix reuse, not cold weights. Evidence: results/P4a_prefill8K_a0_chunk256.json.

## P4a_prefill8K_a1_whole

physical_capture_passed_pending_external_review. Physical selected-range DRAM/L2 totals only; native output/prefix/replay and supervisor checks required. Clock variability and profiler/event intrusion prevent clean timing or causal bandwidth inference. Cold means no KV/prefix reuse, not cold weights. Evidence: results/P4a_prefill8K_a1_whole.json.

## P4a_prefill8K_a1_chunk256

physical_capture_passed_pending_external_review. Physical selected-range DRAM/L2 totals only; native output/prefix/replay and supervisor checks required. Clock variability and profiler/event intrusion prevent clean timing or causal bandwidth inference. Cold means no KV/prefix reuse, not cold weights. Evidence: results/P4a_prefill8K_a1_chunk256.json.

## P4a_prefill8K_a2_whole

physical_capture_passed_pending_external_review. Physical selected-range DRAM/L2 totals only; native output/prefix/replay and supervisor checks required. Clock variability and profiler/event intrusion prevent clean timing or causal bandwidth inference. Cold means no KV/prefix reuse, not cold weights. Evidence: results/P4a_prefill8K_a2_whole.json.

## P4a_prefill8K_a2_chunk256

physical_capture_passed_pending_external_review. Physical selected-range DRAM/L2 totals only; native output/prefix/replay and supervisor checks required. Clock variability and profiler/event intrusion prevent clean timing or causal bandwidth inference. Cold means no KV/prefix reuse, not cold weights. Evidence: results/P4a_prefill8K_a2_chunk256.json.

## Terminal closeout limitation

Job16616778 was FAILED1:0 at13:11:45UTC after2365s, before first-hour preemption eligibility13:32:20UTC; this was not policy preemption. Both original children exited0 and both thermal guards passed. All6 independent8K whole/chunk256 NCU captures completed, but their280633433-byte source root exceeded the archive helper default268435456-byte limit. Competition archive already passed; no original competition input may be edited. Project storage has more than208GB free; a bounded512MiB source allowance will cover recovery with strict member and transfer checksums unchanged. Evidence: `h200-contention-prefill-16616778.out`, `h200/20261127_resident_preparation/allocation_observer_16616778/results/terminal_accounting.psv`, and `.../results/archive_failure_and_clean_interruption.json`.

The parent archive exception ended the allocation and Slurm aborted the separately launched clean step with143. Five of six arms (50timed trials) were captured/pushed with passing clocks; acquisition2 memory100 was interrupted. This is not a complete3×2×10 comparison, so no final latency ratio or quantitative comparison is qualified. The separate follow-up had passed its own idle/child-exit/source/reference/placement/clock admission, but the original parent did not own or wait for that later step. Remedy: recover the completed physical evidence under the inspected archive budget, retain every clean partial, and version an explicit archive budget plus a parent-owned follow-up lifecycle before another GPU allocation. A fresh device/source requires a fresh complete cohort; do not pool partial timing across UUIDs.
