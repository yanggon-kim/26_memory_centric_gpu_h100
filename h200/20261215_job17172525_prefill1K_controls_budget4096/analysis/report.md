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

physical_capture_passed_pending_external_review. Physical selected-range DRAM/L2 totals only; native output/prefix/replay and supervisor checks required. Clock variability and profiler/event intrusion prevent clean timing or causal bandwidth inference. Cold means no KV/prefix reuse, not cold weights. Selected-condition-only warmup/trial history is a distinct cohort; no pooling with legacy whole-plus-chunk captures. Evidence: results/P4a_prefill_c1024_a2_whole.json.

## P4a_prefill_c1024_a2_chunk4096

physical_capture_passed_pending_external_review. Physical selected-range DRAM/L2 totals only; native output/prefix/replay and supervisor checks required. Clock variability and profiler/event intrusion prevent clean timing or causal bandwidth inference. Cold means no KV/prefix reuse, not cold weights. Selected-condition-only warmup/trial history is a distinct cohort; no pooling with legacy whole-plus-chunk captures. Evidence: results/P4a_prefill_c1024_a2_chunk4096.json.

## Terminal allocation closeout

{"budget": 4096, "context": 1024, "registered_arms": 6, "recorded_arms": [{"acquisition": 0, "condition": "whole", "status": "physical_capture_passed_pending_external_review", "report_sha256": "27072cdff895ced2fa1363c04a08077baa0cd1ba610225b898ef61b46308c042"}, {"acquisition": 0, "condition": "chunk4096", "status": "physical_capture_passed_pending_external_review", "report_sha256": "2295f0402abc97b5e636d487057db72aef0deb15b45f538c368d048839be40be"}, {"acquisition": 1, "condition": "whole", "status": "physical_capture_passed_pending_external_review", "report_sha256": "ee5b5372c79d81d0c0e8caf9965fd627ed1bd50fa709a9137452c933badba283"}, {"acquisition": 1, "condition": "chunk4096", "status": "physical_capture_passed_pending_external_review", "report_sha256": "ca7037f0291da15eccce318635a50f84d47b9b2e3de7ca63e2cb11488fe04cae"}, {"acquisition": 2, "condition": "whole", "status": "physical_capture_passed_pending_external_review", "report_sha256": "8e34f3360a4eb79a1dd66197eda64858f4f3924248d5c7b6e0186ff9fbd31ce3"}, {"acquisition": 2, "condition": "chunk4096", "status": "physical_capture_passed_pending_external_review", "report_sha256": "778e937f3d72fd4b321cdfb28e24cd8b0740410458e66a414aef91e3522ea002"}], "passed_controller_arms": 6, "capture_complete": true, "independent_review_complete": false, "status": "complete_capture_pending_external_review", "ordinary_latency": null, "bandwidth_GB_s": null, "serving_qualified": false, "primary_J_per_token": null, "worker_status": "prefill_physical_complete_pending_external_review", "worker_error": null, "thermal_block": null, "root": "h200/20261215_job17172525_prefill1K_controls_budget4096", "compiler_preflight_status": "isolated_sampling_extension_CPU_compile_passed"}

Controller dispositions only; independent strict terminal/source/reference/replay/counter/monitor/archive review pending. Instrumented durations and CPU preflight do not establish cleanTTFT, bandwidth, serving or energy.
