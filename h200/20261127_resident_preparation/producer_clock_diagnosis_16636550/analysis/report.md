# Retained producer clock diagnosis while R34 waits

Read-only reanalysis of terminalR31 job16530714, using all18 retained stock/producer warmup and timed endpoints from the independently reproduced original review. Exact original run hashes were checked before and after; no sealed input changed. Commands: measurement-python -B review.py. Evidence: results/retained_clock_diagnosis.json.

All18 pre-submit endpoints were1980MHz; conditioning-to-submit gaps were6.351006–25.543031ms. Endpoints after full prefill were1140–1350MHz, with550.296–558.347W power against the recorded560W limit. These observations do not support pre-submit idle downclocking as the demonstrated failure. Near-limit power is consistent with workload-dependent power/frequency behavior, but no event-reason bits were retained in these process samples, so power-cap causation is unproved. No timing ratio, goodput, bandwidth or primary energy qualification follows; the original5%clock rejection remains binding.

Moving pre-submit file I/O alone is not justified as the next GPU repair. Before another producer cohort, version a small workload-matched diagnostic that retains read-only clock-event reasons and full phase endpoints, then test at most a predeclared pilot if supported by that evidence. Do not change power/clocks or filter endpoints. Pending job16636550 and every queued numerical/private source byte remain unchanged. Owner priority for producer/connector timing and full-versus-restricted worker remains after current controls.

## Retained parent event-reason join

The separate, sealed parent thermal-guard logs do contain event-reason bits even though the process clock samples do not. Verified the parent archive and every local archive input before joining integer timestamps to each retained submit-to-final-step-return window. All18 stock/producer windows include the software power-cap flag;157 samples were inside these windows in total, with no hardware power-brake flag. Evidence: results/retained_reason_join.json; command: /storage/scratch1/6/jkim4112/envs/h200_priority_20261125/bin/python -B join_reasons.py. The sampled flags establish observed power limiting during these windows. Sparse samples do not establish a time-weighted duty cycle or counterfactual fixed-clock performance, and cannot isolate a causal connector penalty. The original5%clock gate still rejects the timing comparison.

| Condition | Windows | Samples | Software power-cap samples |
|---|---:|---:|---:|
|stock_before|6|51|46|
|native|6|55|51|
|stock_after|6|51|46|

No new GPU diagnostic is needed merely to establish whether a power-cap event occurred. Future producer work must preserve this measured power/frequency behavior and qualify a distinct workload-matched pilot before expanding clean timing, or retain component traces as explicitly instrumented evidence with unresolved clock comparability. Do not repeat unchanged memory conditioning, normalize the clocks post hoc, filter endpoints, or change power/clock settings.
