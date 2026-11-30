# Two-H200 campaign evidence — 30 November 2026

The campaign remains active. Approximate qualified subcase coverage is 28%; none of the twelve eligible broad families is complete. Closed allocations total 44.3144 GPU-hours across 26 jobs. Queue time, CPU preparation, repeated correctness proofs and rejected timing add no coverage. This is a dated planning estimate, not a measured fraction of GPU utilization or all work.

## NVIDIA SM-count results

These thresholds were derived independently on H200 from the upper 95 percent confidence bound, with three independent acquisitions and ten timed trials per condition. They are the smallest **tested** counts meeting each tolerance against full eager latency. No interpolation or AMD threshold is used.

| Workload | Within 5% | Within 10% | Within 25% | Accepted scope |
|---|---:|---:|---:|---|
| Qwen2.5-32B BF16, batch 1, context 4096 |112 SM|80 SM|40 SM|Conditioned restricted eager fallback|
| Qwen2.5-32B BF16, batch 1, context 16384 |132 SM|80 SM|40 SM|Conditioned restricted eager fallback|

The [4Kreview](../../../20261127_job16233972_priority/gpu0/results/resident_curve_CPU_review.json) and [16Kreview](../../resident16k_review_16372520/results/resident_curve_CPU_review.json) preserve full eager controls, actual decoder placement proofs, exact full 64 outputs with strict dynamic/unchanged StaticCache references, source/UUID/isolation and original clocks. Memory_settle_v3 changes cache history outside timed decode; these results do not establish ordinary-serving or optimized-graph thresholds. Optimized SM restriction and B8/B32 reference/capacity outcomes remain separately blocked with evidence.

## Additional accepted evidence

The [512-output baseline](../../longoutput512_case_16372520/results/longoutput512_CPU_review.json) and [2048-output baseline](../../longoutput_first_review_preparation_16378164/results/R25_2048_external_review.json) qualified as aggregate conditioned eager decode in separate device/source cohorts. They are not per-token tail distributions or a causal output-length comparison. Full 4096 dynamic/unchanged StaticCache correctness passed under the old 187 source, but its complete 3×10 timing cohort remains unfinished; no cross-source correctness or timing substitution is allowed.

The [32K physical capture review](../../longoutput_first_review_preparation_16378164/results/R25_32k_traffic_external_review.json) verifies three independent optimized full-device DRAM/L2 captures. Physical byte totals remain separate from useful/logical bytes and clean timing: no clean bandwidth, energy or cross-context causal ratio follows. The [native supply review](../../native_supply_review_16378164/results/external_review.json) verifies ten132/80/40 SMcurves plus full-end controls, 1,200 timed trials. Native useful-payload rates are not physical HBM or model throughput.

The [R26 metadata review](../../../20261130_job16382256_metadata_first/results/metadata_external_review.json) verifies real distinct-two-request/full 64 native transfer with payload hashing disabled, separately bound to an intrusive full KV proof. This is correctness only. Producer penalty, decoder GPU step latency, loaded end-to-end goodput and capacity are not qualified by that proof.

## Current work and unresolved comparisons

As of the 17:29 UTC scheduler check, job 16386463 is pending for Resources with two H200s requested, 2h30 maximum/2h minimum. Its source and launcher stay unchanged while queued. It will acquire fresh paired C128 controls, then independent 4K/32K exact-window pilots, actual profiler coverage and complete 3×10 intrusion comparisons if time/thermal/clock/output gates admit them. The prior 49-minute R26 allocation ended deliberately after a consumer reported 91°C with software thermal slowdown. Its 4K clock failure remains separately recorded; no causal attribution is made from the later thermal snapshot. Both rejected nodes are excluded from the next job.

Remaining eligible work includes matched traffic/service/intrusion, memory-service perturbation, producer/connector attribution, live full/restricted worker and capacity comparisons, tuned held-out serving/SLOs, long-output 4096/tails/injection/prefix/mixed-step cases, deployment and calibration. CPU-tested producer-conditioning and retained-source binding candidates are preparation only and have no GPU qualification. Four/eight-GPU and optional TP rows remain deferred.

Use the [live manifest](../../results/campaign_progress.json), [queue monitor](../../queue_watch_16386463/results/latest.json), [runbook](../../../../docs/h200_priority_experiments_20261125.md) and [limitations register](../../../../docs/h200_measurement_limitations_20261125.md) before any action. The monitor queries every 5 minutes and stops on RUNNING or confirmed terminal state. Exact current query: `timeout 25s squeue -h -j 16386463 -o '%i|%T|%l|%Q|%M|%R'`. Do not duplicate a queued/running campaign job. Every scientific comparison retains its own declared source/UUID/settings and qualification gates.
