# H200 campaign handoff — 2026-11-28 23:45 UTC

Overall progress is approximately **20% of qualified scientific coverage**, a rough planning estimate. Job **16305398** is pending for two H200s and two hours, with reason `Priority`. No GPU UUIDs or allocation deadline have been assigned. The new 16K-context SM curve is **0% captured**.

Parent job 16295410 completed normally after 3,572 seconds; it was not preempted. Closed allocations total 20.289444 GPU-hours.

The qualified conditioned B1/C4096 eager curve remains valid in its original scope. The smallest tested SM counts satisfying the upper 95% latency bounds of 5%, 10% and 25% are 112, 80 and 40. Optimized SM restriction and the B8 exact-reference gate remain blocked. These NVIDIA thresholds were derived independently of AMD.

R14's producer comparison is **100% captured**: three independent acquisitions, 12 role captures and 10 timed requests per role. Source, physical-pair, output and drift gates passed; the original clock gate failed. The qualified producer ratio remains NA. Its numerical archive SHA256 is `3895df2114c5e2b494f80882c59351405ffd9ffe43e25c9f4985dc724755713c`.

R14's connector capture passed all 12 requests per role and the actual synchronized actor-completion proof. The original controller failed before SQLite export because the export supervisor did not receive the role environment and selected an expired historical cutoff. That failure is preserved. CPU recovery verified 23 archived inputs and exported both original profiler reports. Independent launch structure passed: 914 producer and 57,710 consumer kernels, with 128 API-linked kernels per role. The 786 producer and 57,582 consumer kernels without connector labels remain explicitly unmatched. API association does not establish semantic layer compute or clean performance.

The CPU recovery archive SHA256 is `682042b55259cc7d7fe6b3996cfd3216910477dba10c4c3497eb9863a161cd4f`. See [the recovered capture report](../connector_export_recovery_16295410/analysis/report.md). Clean producer penalty, calibrated decoder-step latency, physical HBM/link traffic joins, serving goodput and all-board energy remain unresolved.

The next job targets a separately labeled **conditioned B1/C16384 eager SM curve**. It requires its own full controls, actual decoder-kernel placement, fresh default-dynamic and unchanged StaticCache exact references, and three acquisitions of ten timed trials. The spare device runs independent full-GPU context cases. The fixed one-second private 256 MiB conditioning workload changes cache history and untimed TTFT; results must retain that label.

Canonical sources and batches are frozen while job 16305398 is pending or running. Submission sources were pinned at `96aaa232894fa9ed04a6f36474a46c9e09f123f2`. Later metadata commits do not change the numerical source. The submission receipt pins all 242 Python sources and both relevant batch scripts.

The following submission has already completed; do not repeat it while the job is live:

```bash
sbatch --parsable batch/h200_priority_resident_followup_20261127.sbatch --resident-batch 1 --resident-context 16384 --resident-conditioned
# returned 16305398
```

The exact next command is:

```bash
timeout 25s squeue -h -j 16305398 -o '%i|%T|%l|%Q|%M|%R'
```

The next poll is not before 23:50:40 UTC, then approximately five minutes apart. The live scheduler and campaign manifest supersede this snapshot. Four- and eight-GPU rows and optional TP remain deferred.
