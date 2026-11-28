# Rejected-isolation connector diagnostics: H200 context16K

The original consumer process is **rejected** for unavailable GPU process ancestry in its final monitor sample. Both actor programs exited0and all12request rows per role passed the literal output/query/layer/payload contract. This recovery does not override the strict isolation or provenance gates. The original strict reader was rerun and still rejects the consumer.

One metadata request (trial3) was profiled. The two NSYSreports were verified against original archive members, exported on the login CPU and parsed read-only. No new GPU work ran. This is not a clean producer penalty, deployment TTFT, decoder latency or goodput comparison.

## Actual GPU launch diagnostics

| Role | Actor kernels | Launch-associated | Connector-scope linked | Unmatched to connector scopes | GPU-active union (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| producer | 914 | 914 | 128 | 786 | 2230.863214 |
| consumer | 57710 | 57710 | 128 | 57582 | 1375.618670 |

Both exports have zero missing/ambiguous launch APIs, zero outside-window launch records and zero foreign exported kernel owners. Paired capture barriers agree. This structural observation does not repair the rejected process-isolation sample. Unmatched kernels remain unclassified; they are not relabeled as transformer-layer compute.

| Role | Innermost observed API scope | Kernels | Kernel-duration sum (ms) | GPU-active union (ms) | Explicit request ownership |
| --- | --- | ---: | ---: | ---: | --- |
| producer | P2pNcclConnector.save_kv_layer | 64 | 15.145408 | 15.145408 | unassigned |
| producer | P2pNcclEngine.send | 64 | 58.372193 | 58.372193 | recorded |
| consumer | P2pNcclEngine.recv | 64 | 140.836091 | 140.836091 | unassigned |
| consumer | P2pNcclConnector.start_load_kv | 64 | 10.194441 | 10.194441 | unassigned |

Method intervals can overlap other methods and compute. Their sums are not additive components of wall time, network wire time or a measured producer penalty. Host API names identify launch scopes, not semantic layer compute or physical link/HBM bytes.

## Conditional alignment and activity figure

![Rejected-isolation conditional activity timeline](../diagnostic_timeline_v2.png)

The figure uses intervals for the offset between each NSYSclock and the common-host monotonic clock. It assumes a constant offset and equal nanosecond rate over the capture. All observed usable start markers constrain the interval; no midpoint, exact alignment or outlier selection is used. The observer records host end before NVTX pop, so NVTXend supplies no upper bound and is not used to tighten the interval.
- producer: 323anchors; conditional offset interval width3297ns.
- consumer: 404anchors; conditional offset interval width2933ns.

The conditional overlap of producer GPU activity and consumer recv-associated activity is bounded by 140.620288–141.019167ms using guaranteed per-kernel cores and possible activity envelopes. It is an unqualified diagnostic intersection, not transfer duration, delivered bandwidth or proof of clean overlap.

The timeline places receive-associated kernels during producer activity, followed by load-associated and unmatched consumer activity. A clean matched stock/native comparison, semantic compute attribution and instrumentation calibration are still required to explain a producer penalty.

## Original rejection and observed cadence

The final consumer monitor row reports the same actor PID as the capture gate, with ancestry unavailable. Its prior row verifies that PID as owned. No sample is deleted, forgiven or reclassified.

| Role | Samples | Median actual gap (s) | Maximum actual gap (s) | Rejected samples |
| --- | ---: | ---: | ---: | ---: |
| producer | 7190 | 0.050586 | 4.904579 | 0 |
| consumer | 7710 | 0.050575 | 4.625580 | 1 |

The rejected row is9.885273s after the last recorded request completion and199.102811s after the selected profiler stop. This motivates an explicit synchronized completion/exit handshake; it does not retroactively qualify this run. Nominal50ms sampling is not a guarantee of50ms coverage.

## Evidence and reproduction

- Original connector archive SHA256: 01c62d3f9b9cd93c92b4af9469359d739813d90df2ad35dabb6e1196b0873590
- All17selectedsource report/ledger/session/gate/span/process/monitor/log/pair inputs are checked against archived member bytes; exact pins and CPU export commands are in ../recovery.json. Stock/HF reference files are separately checked against the archived pair pins and unchanged strict reference rules.
- Source archive and original rejection are retained. SQLite exports and this report are postarchive CPU derivatives under resident_preparation.
- Reproducer: /usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -B h200/20261127_resident_preparation/h200_recover_rejected_connector.py --root h200/20261128_job16291556_native_functional_c16384_connector_capture --output h200/20261127_resident_preparation/connector_recovery_16291556_fresh
- Figure: /usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -B h200/20261127_resident_preparation/plot_rejected_connector_recovery.py h200/20261127_resident_preparation/connector_recovery_16291556_fresh

## Bounded repair to implement

Add a versioned actor completion handshake: after all12functional trials, diagnostics and owned cleanup, synchronize completed GPU work, publish a pinned ready marker and remain alive. The monitor must take a final strict ancestry sample before acknowledging exit. Every foreign/unavailable sample within the declared GPU measurement window must continue to reject the case; no cached-PID or exit0exemption is proposed. Record and validate the explicit window and preserve legacy monitoring by default. This repair is not yet implemented or GPU-tested.

Clean producer ratios, decoder step latency, end-to-end serving goodput, semantic layer attribution, calibrated energy and physical link/HBM traffic remain unresolved.

- Limitation original_isolation_rejected: The original final consumer monitor sample is unavailable; all diagnostic timings remain unqualified. Evidence: ../recovery.json; original consumer process record and full monitor retained; original strict reader still rejects. Tried: Archived-input verification, literal full12trial checks and read-only CPU export; no gate changed. Resume: Implement/test versioned synchronized actor completion handshake and acquire a new owned-pair case with unchanged strict data/source/isolation gates.

- Limitation actual_monitor_cadence: Actual NVML monitor gaps exceed nominal50ms; gaps and final rejection remain visible. Evidence: {"producer": {"samples": 7190, "nominal_period_s": 0.05, "actual_median_gap_s": 0.05058585, "actual_max_gap_s": 4.904579413, "samples_with_rejection": 0}, "consumer": {"samples": 7710, "nominal_period_s": 0.05, "actual_median_gap_s": 0.050575213, "actual_max_gap_s": 4.62558018, "samples_with_rejection": 1, "rejection_after_last_trial_s": 9.885272645, "rejection_after_selected_profiler_stop_s": 199.102810658}}. Tried: Retain all raw samples and actual gaps; do not imply fixed50ms coverage. Resume: Measure actual cadence in any new window; no primary energy/short-interference guarantee from nominal settings.

The recovery.json field CPU_export_elapsed_s includes export plus read-only diagnostic parsing; it is not GPU time or a pure export benchmark.
