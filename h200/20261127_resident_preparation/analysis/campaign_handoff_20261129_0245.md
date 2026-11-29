# H200 campaign handoff — 2026-11-29 02:45 UTC

Branch: `codex/h200-phase01`. Overall qualified scientific coverage remains approximately20% (planning estimate, not runtime forecast). Goal remains active for every eligible two-H200 family; four/eight-device and optionalTP comparisons remain deferred.

The qualified NVIDIA SM-count curve remains the separately conditioned eager B1/C4096 study in `h200/20261127_job16233972_priority`: smallest tested SM grants demonstrated within5%,10%,25% of stock latency are112,80,40 by upper95% confidence bounds. The fixed one-second private256MiB post-prefill workload changes cache history and TTFT. This is neither optimized restriction nor ordinary unconditioned decode.

New R15 qualified evidence: optimized full-device graph B1/C4096,64generated outputs/63puredecode steps,3independent acquisitions of10timed requests after3warmups each. Median decode wall time is19.289430430425064ms/tick,95%CI[19.241055935650827,19.324390280489176]. Full defaultDynamic and unchangedStaticCache HF outputs, graph placement, source/isolation and pooledclock gates independently reproduced. This uses the same declared conditioning scope; no HBM bandwidth, serving goodput, energy or cross-device speedup claim. Evidence: `../results/full_context_c4096_verification_16305398.json` and `../../20261128_job16305398_priority_repair2/gpu1/results/full_graph_b1_c4096.json`.

R15 job16305398 was PREEMPTED at02:39:03UTC after3864seconds on2H200s (2.146667allocated GPU-hours). Closed campaign total throughR15 is22.436111GPU-hours. It completed seven16K eager placement proofs and both fullHF routes. First16K acquisition contains9conditions×10timed trials with individual clock gates passed; second acquisition was interrupted and third neverstarted. GPU1second16KfullGPU acquisition also interrupted. No16Kthreshold is qualified. All original/repair/bootstrap roots and final step log have verified archives; see `../results/allocation_closeout_16305398.json` for six receipts and hashes. Main numerical archive SHA256: `fb45eb9aa39bf2cc9e6aa1ecce7b779cc9f8a217824a2f5e3a06102f1fd0924d`.

The first terminal archive attempt rejected a publisher-inventory change during overlap. Every original member was checked, the changed file identified, and a second archive completed after the publisher exited. Failed manifest and limitation remain preserved. Do not rerun a root publisher or otherwise mutate this archived numerical root; publish future observer evidence under preparation.

Replacement job16312781 is PENDING for2H200s/16CPUs/392GiB with2h maximum/minimum and the known hot node excluded. Source and batch pins are in `../results/resident_submission_16312781.json` (source publication3ae5202016d7d3cd6b3db48f2329c5e247c5507e). Source is frozen while queued. It runs a fresh conditioned16KSMcohort and independent16K/32KfullGPU shapes. The new guarded reuse option rehashes the completed4K certificate and all its original inputs, skips duplicate work, and retains its originalUUID/source scope. Seven related CPU tests and the actual retained certificate check passed. FutureGPU orchestration of this reuse path remains unverified. The current-source HF software proof fromR15 replaces the now-ineligibleR1certificate; no old-pair physical handoff transfers.

Remaining: complete16KSMcurve; width32/refinements and unresolved width8exact-output gate; physical traffic joins at full/cut grants, service perturbations and retuning; clean producer/connector attribution, full-versus-restricted workers where eligible, tuned serving/longoutputs/KVcapacity/heldout calibration. Optimized restriction remains blocked after bounded repair; continue eager under its label and eligible fullGPUtraffic/serving. R14producer3x10cohort remains clock-rejected. R14actual connector NSYS/hostspill structural evidence is retained, without clean serving/timing attribution claims.

Exact next command, no earlier than approximately02:50UTC:

```bash
timeout 25s squeue -h -j 16312781 -o '%i|%T|%l|%Q|%M|%R'
```

If allocated, inspect actual UUIDs, topology, deadlines and mandatory bootstrap contracts before numerical work. If absent/error, confirm same-parent state via sacct before any replacement. Never overlap reservations or pool interrupted UUID/source cohorts. Keep scheduler polls approximately300seconds apart. Publish each completed comparison and preserve preemption partials.
