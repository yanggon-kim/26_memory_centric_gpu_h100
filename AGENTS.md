# Research contract

## Current H200 rental assignment — 2026-11-25

Read [the priority experiment runbook](docs/h200_priority_experiments_20261125.md) first for the new rental. Its queue and explicitly listed multi-GPU comparisons govern this assignment. Maintain [the limitations register](docs/h200_measurement_limitations_20261125.md) and checkpoint results throughout execution.

For the expanded P3–P5 scope and priority order after the current controls, read the [H200 follow-up to the AMD long-context campaign](docs/h200_amd_long_context_followup.md).

While a campaign Slurm job is nonterminal, its parent coordinator owns every file in its run roots. Observers must write progress snapshots only under `h200/20261127_resident_preparation`, including live case manifests; never update an active run's `case_manifest.json`, `STATUS.json` or report. Verify terminal parent state with Slurm before finalizing a run's metadata, and finish those writes before starting its archive. Do not modify archive inputs while archive or checkpoint processes are running. This prevents recurrence of the [job16290522 archive race](h200/20261127_resident_preparation/results/archive_observer_race_16290522.json); retain strict archive checksum verification.

Observer Git reads must use `git --no-optional-locks ...` (especially `status`), so optional index refreshes cannot collide with the parent publisher. Never remove an index lock to force publication. The checkpoint publisher retries only explicit `git add` index-lock collisions for at most60seconds; unrelated errors remain failures. See the [job16294405 closeout](h200/20261127_resident_preparation/results/allocation_closeout_16294405.json).

## Earlier H200 assignment — updated 2026-10-16

For `codex/h200-phase01`, read `docs/h200_shoreline_jobs.md` FIRST, then `docs/shoreline_aware_research_plan_2.0.md` and `docs/shoreline_hopper_measurements.md`. The new direction is joint compute/SRAM/delivered-HBM-bandwidth allocation under area, placeable PHY shoreline and package constraints. Fixed bandwidth is one branch. At a safe case boundary, publish actual local H200 progress, reuse qualified work and prioritize jobs J0–J11; do not automatically finish the old exhaustive portfolio before characterization. New quantitative comparisons need three independent acquisitions/ten timed trials, exact outputs and strict source/clock/isolation gates. H200 seed20261013 and actual queried60MiBL2 remain distinct from H100/RTX. Check the actual allocation/deadline; no new Slurm job/MIG/system change is authorized. Missing adapters require versioned implementation and bounded pilots. The H200 assignment supersedes architecture scope, ordering and new-experiment repetition counts in older text below; stronger correctness/energy gates remain binding. No new measurements are claimed by this documentation update.

The governing research scope is now `docs/shoreline_aware_research_plan_2.0.md`. The preserved original `docs/primary_specification.md`, including its methodological Sections0/14, is background rather than the new architecture scope. This repository contains partial H100 Phase 0–2 evidence. Start with `docs/RENTAL_RESUME.md`, then `STATUS.json`, `results/case_manifest.json` and `docs/opportunity_report.md`. Resume unfinished gates; do not call the prior study complete or repeat expensive completed captures by default. Historical RTX evidence is not H100 evidence. A recorded running process belongs to the previous rental and is not evidence of a live process or successful build here.

Read `docs/fixed_bandwidth_collection.md` before Phase 1 profiling and Phase 2 capture. It defines mandatory traffic, residency, register/shared-memory, split and whole-model evidence for the fixed-bandwidth hypothesis. These measurements are pending; logical byte counts and aggregate L2 hit rates cannot substitute for actual HBM traffic.

Start with inventory and the H100 playbook. Use only the explicitly allocated physical GPU UUID. Multiple GPUs may exist; never expose them or introduce tensor parallelism, quantization, a different precision, or shared-GPU contention without explicit scope authorization. Do not alter drivers, power limits, clocks, firmware, or cluster settings. Scripts use startup snapshots and a cooperating lock, not a guarantee against external interference.

Run smoke before baseline and trace micro before a large capture. Keep immutable model revisions, BF16 weights/KV, seed 20261013, warmup ≥3, trials ≥3, fixed EOS-ignored greedy outputs. Preserve OOM, correctness failures, unsupported opcodes, empty traces, and partial runs. Reduce scope through a new recorded configuration; never quietly skip a case or weaken correctness to obtain a favorable result.

Always separate prefill, first selected token, timed decode steps, aggregate generated tokens, scheduler wall, GPU-event elapsed, and instrumented execution. Verify every request reaches the one-token prefill barrier before pure decode. Compilation/eager differences are evidence to investigate; the strict StaticCache gate remains intact. Trace kernels are instrumented eager executions and need their own measured eager calibration.

Energy must retain raw counter and sampled-power estimates. Primary J/token stays NA unless the declared window/cadence/agreement checks pass; even agreement is not external absolute calibration. Never rescale one sensor to match another. Classify measured, analytical, simulated and illustrative artifacts distinctly.

Logical tensor/chunk studies use synthetic full-block fills. Do not call them GPU instruction traces, real HBM savings, area-matched SRAM, or proof of architectural benefit. Dense adapters reject MoE. A single-layer repetition does not preserve the full model weight working set.

Before rental termination, verify nonempty NVBit instructions/kernel lists, postprocessing, a real sm_90 trace replay with positive cycles/instructions/kernel statistics, archive transfer checksums, pinned source/config/runtime manifests and free/storage budgets. Exit code zero alone is not replay success. Do not report H100 calibration from the V100 legacy fixture or relabel sm_120 traces as Hopper.

Keep an experiment log, completed/failed case manifest and machine-readable schema. Update STATUS only after actual evidence exists. Do not begin physical architecture modifications before Phase 2 opportunity and calibration gates are met.
