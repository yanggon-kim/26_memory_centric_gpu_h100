# Two-H200 campaign evidence through R29 — 2 December 2026

The campaign remains active at **approximately 29% qualified scientific subcase coverage**. This is a rough planning estimate, not GPU utilization, wall-time progress or a measured fraction of the full specification. None of the12 eligible broad families is fully complete. There are29 closed allocations, totaling49.750556 allocated GPU-hours. Queue waiting, CPU preparation, repeated correctness proofs, partial captures and rejected timing add no qualified coverage.

## Independently derived NVIDIA SM thresholds

These are the smallest **tested** H200 counts whose upper 95% confidence bound meets each tolerance against full eager latency. Both curves use three independent acquisitions, nine conditions and ten timed trials per condition, with actual decoder placement proof and strict full-output/reference/source/clock/isolation gates. AMD results did not set these thresholds; no interpolation is claimed.

| Qwen2.5-32B BF16 workload | Within5% | Within10% | Within25% | Accepted scope |
|---|---:|---:|---:|---|
| Batch 1, context 4096 |112 SM|80 SM|40 SM|Conditioned restricted eager fallback|
| Batch 1, context 16384 |132 SM|80 SM|40 SM|Conditioned restricted eager fallback|

Evidence: [4K review](../../../20261127_job16233972_priority/gpu0/results/resident_curve_CPU_review.json), [16K review](../../resident16k_review_16372520/results/resident_curve_CPU_review.json). Fixed memory_settle_v3 changes cache history outside timed decode. These are not optimized-graph or ordinary-serving thresholds. Optimized SM restriction remains blocked after its bounded investigation; B8/B32 correctness/capacity blocks remain explicit. An SM cut removes a resource bundle and releases no physical die area on this device.

## Qualified long-output aggregate baselines

| Generated outputs | Aggregate ms/tick | Hierarchical 95% CI | Cohort |
|---:|---:|---|---|
|512|20.697890|20.616831–20.724272|R23, 3×10|
|2048|20.877789|20.846175–20.919178|R25, 3×10|
|4096|20.848011|20.806122–20.933975|R29, 3×10|

Evidence: [512](../../longoutput512_case_16372520/results/longoutput512_CPU_review.json), [2048](../../longoutput_first_review_preparation_16378164/results/R25_2048_external_review.json), [4096 independent report](../../longoutput4096_review_16473859/analysis/report.md). All use conditioned full GPU eager, batch 1 and initial context 4096, which grows through generation. Initial prefill, first selected token and conditioning are outside the aggregate decode window. The 4096 case contains122,850 timed decode ticks and qualifies47.966207 tokens/s (95% CI 47.769237–48.062778), with fresh full 4096-token dynamic/unchanged StaticCache agreement and constant pooled 1980/3201 MHz.

The rows have **different physical UUIDs/source epochs**. They are separate accepted baselines, not a causal output-length ratio or pooled trend. Per-token tails, prompt injection, mixed-step fractions, low-P:D arrival/drain serving, optimized/ordinary latency, physical bandwidth and primary energy remain unqualified.

## Physical traffic and hardware service

Three independent optimized full GPU DRAM/L2 captures are retained at [8K](../../traffic8k_review_preparation_16374593/results/external_review.json), [16K](../../traffic16k_review_preparation_16374593/results/external_review.json) and32K. The [32K review](../../longoutput_first_review_preparation_16378164/results/R25_32k_traffic_external_review.json) verifies physical selected-token traffic in its own scope. Clean timing/intrusion/clock joins remain unresolved, so no clean GB/s, calibrated J/token or causal context ratio follows from those totals.

The [native supply review](../../native_supply_review_16378164/results/external_review.json) qualifies ten standalone132/80/40 SMcurves with1,200 timed trials and placement/end-reference guards. Useful native payload rate is distinct from physical HBM traffic, model throughput or freed area. Legacy J6 contention contrasts remain accepted only for their original bridge model/shape; they do not qualify current 32B contention.

## Producer, connector and serving evidence

Real-model KV transfer and distinct two-request/full-64-token output correctness have qualified functional proofs, including the [metadata-only control](../../../20261130_job16382256_metadata_first/results/metadata_external_review.json), separately bound to intrusive payload evidence. Three scheduling policies across18 development traces also have functional evidence. These are useful prerequisites and are not loaded goodput or capacity measurements.

Ordinary producer penalty and clean traffic/event timing comparisons remain rejected by original clocks/drift or other recorded gates. The R29 optimized 32K pilot was rejected at1740–1980 MHz. [Timed NVML bit decoding](../../clock_rejection_review_16473859/analysis/report.md) records software-power-cap indications during each rejected trial, without proving the cause of each clock excursion or qualifying the timing. The earlier hot-node thermal stop is a separate observation. No clock/power/system changes, selective sample removal or unchanged favourable-clock retry were made.

## Current submitted comparison

Job **16495807** requests two H200s, 3 hours maximum/2½ hours minimum. At the 17:47 UTC scheduler snapshot it was **PENDING (Priority)** with no allocated UUIDs. Its queued 315-file numerical source and launcher stay unchanged. The source epoch is7c6d4251ec345b574e4d65ce286ba81a6ace3453575191047a82a1951596660e.

The plan stages verified local assets, acquires fresh 16K graph/full-64-token dynamic/unchanged StaticCache and paired realKVfunctional controls, then runs one bounded stock/native-real-transfer/stock pilot with a distinct producer-only prequeue conditioning treatment. Only complete correctness, original clocks/drift and measured complete cohort budget admit fresh 3×10 quantitative expansion. A conditioned host ratio cannot establish an ordinary producer penalty, clean decoder GPU step latency or end-to-end serving goodput. The source passed 62 compatibility tests and the private controller 17 CPU checks; these do not add measurement coverage.

## Remaining eligible measurement work

| Family | Remaining or limited scope |
|---|---|
|P0/P1|Optimized restriction blocked; eager curves retained. Wider-batch reference/capacity blocks and unresolved transitions remain explicit.|
|P2a|Matched clean traffic/service/intrusion, restricted/retuned cases and latency/BW joins.|
|P2b|Current 32B disjoint placement/overlap with measured arithmetic/streaming competitor dose; short/long/mixed cases.|
|P3a|Quantitative colocated policies, boundary tuning and independently held-out offered-load/SLO/goodput/tail/energy comparisons.|
|P3b|Producer/connector attribution; full-versus-qualified-restricted live consumer; light and near-capacity rates, seats, real transfers and step latency separate from goodput.|
|P4a|Clean whole/chunk long-prefill ratios, prefix revisits and kernel/traffic attribution across eligible shapes.|
|P4b|Tails, 8K injection, pure/prefill/mixed fractions, prefix/cache controls, low-P:D arrival/drain and matchedBW/intensity.|
|P4c|Held-out prefill-heavy/cached/bursty/mixed-tenant serving, budgets, overload and a second pinned dense model.|
|P5a|KV capacity/seat sweep and equal-two-GPU tuned replicas versus 1P1D with real transfer.|
|P5c|Remaining retention/resource/spill/event/overlap/prefill-energy/model-calibration questions after reuse audit.|

The full [priority runbook](../../../../docs/h200_priority_experiments_20261125.md) and [expanded follow-up](../../../../docs/h200_amd_long_context_followup.md) retain the exact matrix and acceptance gates. Four/eight-GPU worker ratios and optional TP remain deferred unless matching devices are explicitly allocated. Continue highest-priority eligible work after the current comparison, preserving blocked cases and all failed attempts.

## Resume and accounting

[Current manifest](../../results/campaign_progress.json), [five-minute scheduler snapshot](../../results/live_scheduler_16495807.json), [submission receipt](../../conditioned_producer_preparation_16473859/results/submission.json), [limitations](../../../../docs/h200_measurement_limitations_20261125.md). The single watcher observes pending, running and terminal states; do not duplicate the queued job. Exact current query: `timeout 25s squeue -h -j 16495807 -o '%i|%T|%l|%Q|%M|%R'`.

R29 Slurm COMPLETED 0:0, 15:20:38–17:20:23 UTC, 7,185 seconds = 3.991667 allocated GPU-hours. Its five original archives, every member and transfer checksums were independently verified, then its observer review/closeout sealed separately. [Closeout](../../allocation_closeout_16473859/analysis/report.md). Machine-readable input hashes and exact per-row values for this overview are in `../results/input_records.json`. This overview reconciles accepted evidence; it introduces no new measurement or coverage increment.
