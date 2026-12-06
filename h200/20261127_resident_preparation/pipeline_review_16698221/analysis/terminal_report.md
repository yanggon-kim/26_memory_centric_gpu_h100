# R36: qualified 4K eager contention; interrupted 32K prefill

Job16698221 was PREEMPTED after3717seconds on two H200s (2.065allocated GPU-hours). The complete conditioned eager B1/C4096 comparison independently passes strict full64 dynamic/StaticHF, source, ownership, actual80/52SM disjoint placement, selected-tick GPU-overlap and unchanged5%clock gates. All nine clean arms contain3warmups and10timed trials; acquisitions are independent processes.

| Treatment | Acquisition0 ms/tick | Acquisition1 | Acquisition2 | Paired geometric latency ratio | 95% CI |
|---|---:|---:|---:|---:|---|
| idle | 21.809159 | 21.878245 | 22.008088 | 1 | reference |
| memory100 | 36.910333 | 36.097619 | 36.647210 | 1.669083 | 1.616544–1.723329 |
| arithmetic50 | 23.943459 | 24.330155 | 24.625111 | 1.109580 | 1.083184–1.136620 |

Intervals use three paired log acquisition-mean ratios (Student t,df2); timed trials are not independent acquisitions. The fixed decoder slows under the owned streaming competitor and, more modestly, nominal50%arithmetic duty. The nominal duty is not a measured physical HBM dose. These results do not establish above-stock bandwidth, optimized restriction, clean physical GB/s, serving goodput, energy or architecture benefit. Overlap is verified in same-source/UUID selected-ticks4–6 NSYS pilots; every clean tick is not independently traced.

## Interrupted physical prefill

Strict full64 smoke/reference and prefix/replay checks passed. Four retained physical captures (acquisitions0/1, whole and chunk256) independently reproduce. Acquisition2 was interrupted by Slurm. The required3acquisitions/arm are incomplete: no complete32K contrast, ordinary TTFT, latency, achieved bandwidth, goodput or primary energy is qualified. Raw captures and incomplete process evidence are archived. Do not pool different UUID/source cohorts or present the two-acquisition subset as a complete contrast.

## Remaining work and reproduction

16K contention was deferred because4093seconds remained against its declared5400second protected bound. Reuse this qualified4K result and accepted8K/16Kprefill evidence. Next: complete eligible16K contention and32Kprefill in identified cohorts, then producer/connector timing and full-versus-restricted live workers. Decoder step latency and end-to-end goodput remain separate;4/8GPU cases are deferred.

Commands:

```bash
/usr/bin/python3 -B h200/20261127_resident_preparation/pipeline_review_16698221/clean_reader.py --root h200/20261206_job16698221_paired_pipeline_competition/c4096 --output <fresh-review-output-under-review-results>
/usr/bin/python3 -B h200/20261127_resident_preparation/pipeline_review_16698221/prefill_preempted_reader.py
```

Reader outputs are exclusive; the recorded commands have already run. Input archives and source preservation must remain unchanged. Terminal recovery and all three run-archive checksum proofs are in allocation_closeout_16698221.
