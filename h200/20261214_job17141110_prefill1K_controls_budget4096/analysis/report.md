# Whole/chunk40961Kphysical control

Fresh source/UUID and full64dualHF required. Selected physical counts only; no clean latency/BW/energy.

## P4a_prefill_c1024_a0_whole

physical_capture_passed_pending_external_review. Physical selected-range DRAM/L2 totals only; native output/prefix/replay and supervisor checks required. Clock variability and profiler/event intrusion prevent clean timing or causal bandwidth inference. Cold means no KV/prefix reuse, not cold weights. Selected-condition-only warmup/trial history is a distinct cohort; no pooling with legacy whole-plus-chunk captures. Evidence: results/P4a_prefill_c1024_a0_whole.json.

## P4a_prefill_c1024_a0_chunk4096

physical_capture_passed_pending_external_review. Physical selected-range DRAM/L2 totals only; native output/prefix/replay and supervisor checks required. Clock variability and profiler/event intrusion prevent clean timing or causal bandwidth inference. Cold means no KV/prefix reuse, not cold weights. Selected-condition-only warmup/trial history is a distinct cohort; no pooling with legacy whole-plus-chunk captures. Evidence: results/P4a_prefill_c1024_a0_chunk4096.json.

## P4a_prefill_c1024_a1_whole

physical_capture_passed_pending_external_review. Physical selected-range DRAM/L2 totals only; native output/prefix/replay and supervisor checks required. Clock variability and profiler/event intrusion prevent clean timing or causal bandwidth inference. Cold means no KV/prefix reuse, not cold weights. Selected-condition-only warmup/trial history is a distinct cohort; no pooling with legacy whole-plus-chunk captures. Evidence: results/P4a_prefill_c1024_a1_whole.json.

## P4a_prefill_c1024_a1_chunk4096

physical_capture_passed_pending_external_review. Physical selected-range DRAM/L2 totals only; native output/prefix/replay and supervisor checks required. Clock variability and profiler/event intrusion prevent clean timing or causal bandwidth inference. Cold means no KV/prefix reuse, not cold weights. Selected-condition-only warmup/trial history is a distinct cohort; no pooling with legacy whole-plus-chunk captures. Evidence: results/P4a_prefill_c1024_a1_chunk4096.json.

## P4a_prefill_c1024_a2_whole

failed_counter_or_replay. Physical selected-range DRAM/L2 totals only; native output/prefix/replay and supervisor checks required. Clock variability and profiler/event intrusion prevent clean timing or causal bandwidth inference. Cold means no KV/prefix reuse, not cold weights. Selected-condition-only warmup/trial history is a distinct cohort; no pooling with legacy whole-plus-chunk captures. Evidence: results/P4a_prefill_c1024_a2_whole.json.

- Limitation P4a_prefill_c1024_a2_whole: Physical app-range counter/replay/output gate failed. Evidence: results/P4a_prefill_c1024_a2_whole.json. Tried: Fresh strictHF, original full outputs and every per-pass selected range; no analytical-byte substitution. Resume: Inspect exact failed pass/NCU permission/range evidence before a distinct bounded repair; preserve completed arms.

## Terminal allocation closeout

All four Slurm rows COMPLETED0:0; the allocation was not preempted. Controller-passed physical arms: 4/6. Independent terminal/source/replay/counter/monitor/archive review remains pending. Instrumented/JIT-affected durations do not establish clean TTFT, bandwidth, serving or energy. Acquisition2 whole failed with `nvcc fatal: Host compiler targets unsupported OS` during FlashInfer sampling-extension compilation; no NCU report. Preserve two prior pairs. Exact compiler failure cause is unresolved; require a distinct bounded compiler/cache pilot before recovery, no unchanged retry or crossUUID pooling. Evidence and resume: ../../20261127_resident_preparation/allocation_observer_17141110/analysis/report.md and results/counter_failure_diagnosis.json.
