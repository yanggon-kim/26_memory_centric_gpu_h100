# AMD MI300X experiment log (allocation 468885, node k002-003, 2026-10-18)

All times CDT. Result root: `results/amd_20261018_mi300x/` (large raw files stay in `$WORK`/results, see `docs/amd/artifacts.md`).

## Allocation and environment (J0)

- SLURM job 468885, partition `mi3008x`, node `k002-003`, 8× AMD Instinct MI300X (gfx942, 304 CUs, 192 GB HBM3, 750 W cap), started 12:11:55, limit 12 h.
- Host: ROCm 7.2.0 default, amdgpu 6.16.13; HF route uses the `pytorch/2.10.0` module (torch 2.10.0+rocm7.1, Python 3.12, transformers 4.57.6, numpy 2.4.3 vs lock 2.2.6).
- vLLM route: AMD container `rocm/vllm:rocm7.14.1_cdna_ubuntu24.04_py3.14_pytorch_2.11_vllm_0.23.0` (SHA256 017554e0…632e), vLLM 0.23.1.dev1+g9ddef7117, torch 2.11.0+rocm7.14.1, transformers 5.16.1, run via apptainer.
- GPU identity: amdsmi `hip_uuid` differs between amdsmi versions (host 26.1 returns the ASIC serial; the container returns torch's HIP UUID), and torch's ROCm `uuid` is not the amdsmi UUID. The package now uses `GPU-<ASIC serial>` and verifies the HIP device by PCI bus.
- GPUs used: 0 `GPU-e5d1f2010c8b902a` (M1), 1 `GPU-ff01d97deccdb374` (HF smoke, profiling, counters), 2 `GPU-a72ad0fc3c4efc83` (M4/M7 service), 3 `GPU-870c8c5c21427604` (M6), 4 `GPU-3bb38eeb949c256a` (M8 energy), 5 `GPU-05c7e838addcf74b` (profiling, counters), 6 `GPU-77e3d22110fc21c1` (rocprof-compute), 7 `GPU-3c9417ac76059843` (M5 pressure, then M6 for larger models).
- Concurrency disclosure: lanes ran simultaneously on different GPUs of the same node (shared host CPU, PCIe root complexes and node power). No foreign users were on the node. ROCr opens a small context (~27 KB VRAM, no GFX time) on every GPU for any HIP process, so the foreign-use check rejects only ≥64 MiB VRAM or GFX activity and records the rest.

## Tool findings

| Finding | Evidence | Consequence |
|---|---|---|
| Counter access is permitted | `rocprofv3 --pmc` works on compute nodes | Hardware traffic gates are reachable on AMD (they were blocked on H100) |
| Counters validated on a known-traffic copy | 1 GiB copy: FETCH_SIZE 1,048,588 KB, WRITE_SIZE 1,048,576 KB; TCC_EA0_RDREQ_DRAM×128 B and WRREQ_DRAM×64 B ≈ 1.07 GB each | FETCH/WRITE_SIZE are trusted for L2→memory bytes |
| No Infinity Cache (MALL) or data-fabric counters exposed | `rocprofv3-avail` list | Measured bytes are L2→memory-side traffic, an upper bound on HBM bytes; MALL effects come from timing controls |
| FETCH_SIZE + WRITE_SIZE in one pass exceeds the counter budget | "Request exceeds the capabilities of the hardware", then rocprofv3 hangs in its signal handler | One derived counter per pass; hard-kill timeouts and a watchdog |
| Per-dispatch counters crash/hang on real LLM workloads | vLLM eager: "AQL packet is malformed" / illegal address right after runtime Triton loads; HF: crash at lazily loaded `attn_fwd`; simple HIP microbenchmarks always fine | Exclude `^(_\|triton)` kernels from collection, up to 4 attempts per group, all attempts kept; rocprof-compute filtered with `-k Cijk` and eager attention |
| `HSA_CU_MASK` device index is the physical (pre-HIP-masking) index | Mask `0:` had no effect on GPU 2; `2:` worked | Lanes use the physical index |
| `HSA_CU_MASK` ignores comma lists; ranges work | every-8th list gave full FMA rate | Only contiguous ranges used |
| CU indices interleave across XCDs | per-stream exact bitmask: 38 contiguous CUs → 15.9 TFLOP/s; every-8th (all on one XCD) → full rate, i.e. an XCD left with an empty mask ignores it | Contiguous k (multiple of 8) masks trim every XCD equally; masks leaving an XCD empty are invalid |
| ROCm 7.1 `amd-smi` refuses `/dev/dri` access; mixed 7.1/7.2 amdsmi libraries break the CLI | rocprof-compute "No GPU detected" | rocprof-compute uses a clean-environment ROCm 7.2 `amd-smi` shim |
| Shared Triton cache across concurrent container processes | "hip_utils.so could not be loaded", unspecified launch failure (qwen14b cu232 a0) | From ~13:35, per-process Triton/vLLM/inductor caches; earlier completed runs passed exact-output validation |
| MI300X clocks are power-managed | GFX clock rises when CUs are masked (≈1650 → ≈1950 MHz for 7B B1); memory clock ramps 900→1300 MHz at trial start | Contract clock envelope (≤5%) often fails; reported as declared, with a separately labelled interior-sample diagnostic |

## Timeline

- 12:12 job start; J0 inventory, identity, counter, CU-mask, container checks.
- 12:39 vLLM graph smoke (bridge B1/C128): exact outputs, 2.18 ms/step.
- 12:40 M1 lane (GPU 0); 12:43 HF StaticCache gate passed (GPU 1).
- 12:46 rocprofv3 trace of vLLM eager works, with per-step and per-layer markers.
- 12:47 service sweep (GPU 2); 12:48 profiling lanes (GPU 1, 5), CU-mask lane (GPU 3), energy lane (GPU 4).
- 12:50 M5 pressure (GPU 7), complete at 13:05 (15 acquisitions).
- 12:53–13:30 counter-collection crash investigation (see tool findings); lanes restarted with exclusion and retries.
- 13:06 M6 extension lane on GPU 7 (Mistral, 14B, 32B).

## Additional tool and runtime findings (13:35–15:45)

| Finding | Evidence | Consequence |
|---|---|---|
| Energy lane first pass failed silently | `amd_nvml` lacked `nvmlDeviceGetTemperature`; vLLM printed the traceback but exited 0 | Shim fixed (hotspot temperature); lane restarted 13:3x; lanes judge success by `run.json` status |
| Watchdog kills left lock-holding orphans | next attempts failed instantly with `BlockingIOError` on the GPU lock | Counter lane rewritten: per-attempt process group, in-lane hang detection, lock wait |
| rocprof-compute 3.3 CSV path broken | `Agent_Id` str/int merge error; analysis fails under pandas 3.0.6 | `--format-rocprof-output rocpd` and pandas 2.2.3 in the tool venv |
| rocprof-compute full profile crashes LLM kernels | illegal address / launch failure in the first pass even with `-k Cijk`; service benchmarks profile fine (but also failed intermittently later) | Only curated single-pass sets on the HF workload; several sets/roofline still failed and are recorded |
| Sporadic `unspecified launch failure` | about 1 in 20 vLLM runs across GPUs, with or without CU masks or profilers (e.g. TP2 32B full a0, 7B B4 cu232); zero ECC errors | Bounded retries; all failed runs kept under `*_failed_*`; possibly related to every HIP process opening queues on all 8 GPUs while 8 lanes run |
| Prefill timing added | `controlled_vllm_experiments.py` now records `prefill_wall_ms` (first `engine.step`) | Present in M6/M8-prefill/TP runs after 13:32, absent from earlier M1 runs |

## Timeline (continued)

- 13:41 M1 complete (17 conditions × 3 acquisitions, 10 trials each).
- 13:44 counter lanes with Triton exclusion and retries; 15:19 all counter lanes complete (44 groups).
- 13:56 M6 lane GPU 3 complete; 14:34 GPU 7 extension complete; 15:21 batch-size × CU sweep (GPU 2) complete.
- 14:25 M8 energy first pass complete (fixed sensor); 14:47 representative text complete.
- 14:45 TP2 pilot OK; TP2 lane (GPUs 4,7) from 14:50; TP4 lane (GPUs 1,2,3,5) from 15:22.
- 15:20 MI325X comparison job 468949 started on `mi3258x` (separate node, self-contained).
- 15:22 prefill-vs-CU lane complete.

## Close-out (15:45–18:57)

- 16:00 TP4 qwen14b hung 30 min after one rank's Inductor/Triton cache race ("Cubin file saved by TritonBundler not found"); TP lanes switched to persistent per-case compile caches with rank-failure detection and retries.
- 17:05 Owner requested more bandwidth-at-fixed-compute measurements: added the same-GPU competitor (J6), TP at about 160 total CUs, and a compute-matched MI325X job (469084, queued for 2026-10-19 04:29).
- 17:07 Two stale TP8 waiters started duplicate lanes while GPU 0 was busy; both were killed within a minute and one clean TP8 lane ran 17:08–17:36.
- 17:37 J6 first pass failed (the runner requires a fresh output directory, which the lane had pre-created); fixed and rerun 17:49–18:31.
- 18:23–18:55 gap fills: all M6 cells at 3 acquisitions, all counter groups complete, energy at 3 acquisitions (Mistral B8 at 2).
- 18:56 node monitor stopped; allocation 468885 cancelled at 6 h 45 min elapsed with all planned work done.
- Clock gate: 2 of 17 M1 conditions pass the contract's ≤5% envelope, and the post-hoc interior-sample diagnostic gives the same 2 of 17; MI300X power management varies clocks by more than 5%.
- 2026-10-18 19:46–20:41: MI325X compute-matched job 469084 completed on k002-001 (no failed runs). 264 CUs gave 997 TFLOP/s BF16 (target 1071), and HBM stream fell 9–11% versus the same GPU at 304 CUs, so the pairing did not isolate bandwidth. Published 2026-10-19.

## 2026-10-26 — MI325X job 470176 attempt 3 and resume job 481072

- Attempt 3 (Oct 25 17:57 – Oct 26 05:57, k002-001) completed all of phase 1; every lane ended rc=0 by 21:20
  (`$WORK/results_amd/amd_20261025_mi325x_full_job470176`, which supersedes the partial attempts of Oct 20 and Oct 23).
- Phases 2–4 never started: the phase-1 `wait` also waited on the background node monitor, which never exits,
  so the job idled ~8.6 h until TIMEOUT. Fixed in `scripts/amd/mi325x_full.sbatch` (`wait_lanes` skips the
  monitor), and added `PHASES` to select phases.
- Resubmitted phases 2–4 only as job 481072 (`PHASES="2 3 4"`); dry run checked. Allocation used: 286.38 / 450.

## 2026-10-26 — compute/bandwidth follow-up (cubw_v1): E0 and submissions

- Owner authorized running the whole follow-up (docs/amd/compute_bandwidth_followup_20261026.md) without further
  intervention: E0, MI300X pilot and production on mi3008x, and a separate MI325X cohort job after 481072.
- E0 delivered: `scripts/amd/cubw/` (commits b428ec06, 2da9ae35) and
  [cubw_e0_reconciliation_20261026.md](cubw_e0_reconciliation_20261026.md). CPU fixtures 17/17 pass;
  svc_bench_v3 smoke-tested on an MI210 devel node; dry runs enumerate 216 (pilot) and 763 (MI325X auto) steps.
- Submitted from frozen release `$WORK/cubw_release/2da9ae35…`:
  - 481167 `cubw-mi300x-pilot` (mi3008x, 1:45:00) — plan `$WORK/cubw_plans/mi300x_pilot_20261026_144349_2da9ae35.json`.
  - 481168 `cubw-mi325x-auto` (mi3258x, 3:45:00, `afterany:481072`, user hold until the MI300X pilot validates
    the tools) — plan `$WORK/cubw_plans/mi325x_auto_20261026_144357_2da9ae35.json`.
- MI300X production is submitted only after the pilot is reviewed (gates, boundary level, cost).

## 2026-10-28 — MI300X pilot 481167, v1.1 repair, resubmissions; MI325X 481072 complete

- 481167 ran 08:34–09:06 on k002-002 (after ~42 h in the queue). Review:
  [cubw_pilot_review_20261028.md](cubw_pilot_review_20261028.md). Placement passed on all 8 GPUs; the v1
  lifecycle and outputs gates failed on tool/reader defects; leak and clock gates failed on measurements;
  graph-mode rocprofv3 counters crashed/hung. Nothing was released under v1 rules.
- v1.1 (commit 79d8b597): per-GPU residual check, tag-based orphan sweep, outputs gate excludes profiled runs,
  native co-runner leak references (`leak_ok_v11`), graph-mode counters dropped. 23/23 CPU fixture checks;
  MI210 devel smoke (job 483497) of co-runner and sweep.
- 481168 (v1 release, held) cancelled unrun. Submitted from release 79d8b597:
  483498 `cubw-mi300x-auto` (mi3008x, 2:45:00, minimal re-pilot → gates → production, boundary 200) and
  483499 `cubw-mi325x-auto` (mi3258x, 3:15:00, `afterany:481072`). Dry runs: 691 and 759 steps.
- 481072 (MI325X phases 2–4) ran 07:20–09:17 on k002-001: phase 2 (J6 competitor, TP2, TP4), phase 3 (TP8),
  phase 4 (152-CU-matched TP). 180/180 run.json `complete` (TP 108, J6 72). With 470176 phase 1, the old
  MI325X campaign now has all four phases on disk; not yet published.

## 2026-10-28 — MI325X full campaign (470176 phase 1 + 481072 phases 2–4) published

- Summarizers rerun on both roots (unchanged scripts). The TP summary reads the phase-1 M1/M6 baselines through a
  view directory (`$WORK/results_amd/view_mi325x_full_470176_481072`).
- Compact evidence: `results_published/amd_20261025_mi325x_full_job470176/` and
  `results_published/amd_20261028_mi325x_full_job481072/`; raw manifests are indexed in [artifacts.md](artifacts.md).
- Report: [mi325x_full_campaign_results_20261028.md](mi325x_full_campaign_results_20261028.md).
  - Clock gate passes for M1 1/16 and M6 6/56, so the results are observational.
  - Energy has 2/3 acquisitions per case (a0 hit an amdsmi file error at start), and rocprof-compute completed 5/13 sets.
  - All other families are complete at 3 acquisitions.

## 2026-10-30 — MI300X auto 483498 done; v1.2 reader repair; production 487341 submitted

- 483498 ran 06:26–06:39 on k002-003 (after ~45 h in the queue). Review:
  [cubw_auto_review_20261030.md](cubw_auto_review_20261030.md).
  - Pilot stage: 18/18 decoder runs complete with one digest. Placement and lifecycle pass.
  - The v1.1 gate counted the 146 not-yet-attempted production steps as incomplete runs (reader defect), so
    nothing was released. Only the ungated E4 ×3 ran in production (339/339 rc=0).
  - leak_ok_v11 fails on measurement: relative 0.77–0.82 < 0.85. E3 stays unreleased on MI300X.
- v1.2 (commit c7cf8aa9):
  - outputs gate ignores unattempted steps.
  - `plan.py --e4-done-in`.
  - 25/25 fixtures pass.
  - Re-gate of 483498: release_e2 and release_e5e8 true.
- Submitted 487341 `cubw-mi300x-production` (mi3008x, 1:45:00, release c7cf8aa9, gates = v1.2 re-gate):
  - Content: E2 Qwen32B ×5 / Qwen14B ×3 blocks, E5 ktrace, E8, boundary 200. No E4; E3 not released.
- 483499 (MI325X auto, release 79d8b597) is kept in the queue. After it ends: re-gate with v1.2, then MI325X
  production.

## 2026-10-31 — MI325X auto 483499 done; production 489594 submitted

- 483499 ran 03:57–04:13 on k002-001. Review: [cubw_mi325x_auto_review_20261031.md](cubw_mi325x_auto_review_20261031.md).
- The pilot was clean: 21/21 decoder runs complete with one digest.
- The same v1.1 gate defect blocked production; only E4 ×3 ran.
- v1.2 re-gate:
  - release_e2, release_e5e8 and **release_e3_minimal** are true;
  - leak_ok_v11 passes on MI325X (0.87–0.97);
  - the clock gate fails.
- Submitted 489594 `cubw-mi325x-production` (mi3258x, 2:30:00, release 99bcd1ad):
  - content: E2 Qwen32B ×5 / Qwen14B ×3, E3-minimal, E5 ktrace, E8, boundary 200;
  - no E4.
- MI300X production 487341 is still pending.

## 2026-10-31 — MI300X production 487341 done

- Ran 18:24–18:56 on k002-003. Review: [cubw_mi300x_production_review_20261031.md](cubw_mi300x_production_review_20261031.md).
- 126/126 released steps rc=0 on the first attempt; E3 not run (not released); outputs 25/25 with one digest.
- Clock gate fails (gfx ×1.56), so every result is observational.
- Qwen32B R(200) = 1.012 [1.010, 1.014] and Qwen14B R(200) = 1.027 [1.024, 1.030].
- E8: decode at n=200 is +17% for B8 and +42% for prefill.
- Energy: 13.8 J/token at 752 W for both n=304 and n=200.
- MI325X production 489594 is still pending.

## 2026-11-01 — MI325X production 489594 done; follow-up results report

- 489594 ran 10:37–11:28 on k002-001. Review:
  [cubw_mi325x_production_review_20261101.md](cubw_mi325x_production_review_20261101.md).
  - 167/167 released steps rc=0 on the first attempt (E2, E3-minimal, E5, E8); outputs 66/66 with one digest.
  - The clock gate fails (gfx ×1.28), so all results are observational.
- Versioned results report: [compute_bandwidth_followup_results_20261101.md](compute_bandwidth_followup_results_20261101.md).
- No cubw jobs are queued.
- Outstanding:
  - durable off-cluster raw archive;
  - E6 and E7 model fit (not run);
  - fixed-clock qualification (unavailable);
  - the n=200 vs 232 anomaly.

## 2026-11-01 — v1.3 extension: CPU work and two GPU jobs

- Plan, pre-registration and CPU results: [cubw_extension_plan_20261101.md](cubw_extension_plan_20261101.md).
- E6 kernel identification (CPU): wvSplitK takes ~84% of decode kernel time on both SKUs; it uses full LDS
  (one workgroup per CU) and is sized for 304 CUs under any mask.
- Leak test v2 (per-CU probe) passed the MI210 smoke test (devel job 492951); its rule is pre-registered in the
  plan.
- E7: the r1 unconstrained fit was rejected. The r2 constrained fit selects the 4 GiB streaming-read control
  (s = 0.50 on MI300X, 0.92 on MI325X); the blind fine-level predictions were committed before the jobs ran.
- Submitted from release de2baecb:
  - 492956 `cubw-mi300x-auto` (mi3008x, 2:45:00);
  - 492957 `cubw-mi325x-auto` (mi3258x, 2:30:00; node k002-001 down since 11:48).
- Checksum readback: all data files match; only logs appended after hashing differ.

## 2026-11-02 — MI325X extension 492957 done

- Review: [cubw_mi325x_extension_review_20261102.md](cubw_mi325x_extension_review_20261102.md).
- 235 steps ran. All E2-fine, e6_decode, timeline and shape steps completed.
- 8 counter acquisitions failed and were preserved: 4/4 eager pmc and 4/16 shape pmc. The CP firmware (177) is
  below the rocprofv3 minimum (186).
- leak_ok_v2 passed at 232 and 152.
- **E2-fine:** R(n) is non-monotone (272 1.116 … 184 1.008, 152 1.141). wvSplitK traces reproduce the curve.
- **e6_decode:** the kernel sized for n is slower at every level, with bit-identical outputs. Counters show
  fewer HBM reads in flight for the same bytes.
- **E7 r2:** 2/4 blind points missed, so the model is not validated on MI325X.
- **Reader v1.4:** the e6_decode disposition label is fixed.
- 492956 (MI300X) is still pending.

## 2026-11-02 — MI350X access; cubw v1.4 port; smoke and campaign submitted

- Access to `mi3501x`/`mi3508x` was granted. Toy job 496003 confirmed MI350X (gfx950, 256 CUs, 288 GiB): vector
  add correct at about 6.45 TB/s.
- cubw v1.4: per-cohort hardware table, MI350X levels at MI300X per-XCD fractions, bench v4.1 (`--lds`), and
  gfx950 binaries. Plans for the earlier cohorts are unchanged and their re-analysis is identical.
- Plan and rationale: [mi350x_campaign_plan_20261102.md](mi350x_campaign_plan_20261102.md).

## 2026-11-02 — MI350X smokes; campaign released

- Review: [mi350x_smoke_review_20261102.md](mi350x_smoke_review_20261102.md).
- Two port bugs were found by the smokes and fixed: the preflight FETCH_SIZE check and the gfx942-only guard.
- Smoke 496073 completed all 29 steps. Placement is exact, decode works, and its output digest matches MI325X.
- wvSplitK on gfx950 runs 256 workgroups × 160 KiB LDS (one per CU).
- Leak test v2 is insensitive on MI350X (positive control: 0 of 8 CUs), so E3 will not be released there.
- 496074 (MI350X campaign, release e7116c1f) was held while the smoke ran, then released.

## 2026-11-03 — MI350X campaign 496074 complete

- Review: [mi350x_campaign_review_20261103.md](mi350x_campaign_review_20261103.md). Run time 1 h 09 min (about
  12.9 units). 686/686 steps that ran had rc = 0. E3-minimal was not released (leak v2 insensitive on gfx950).
- **E2:** R(n) is a step, 1.16–1.25 from 232 down to 128 and 1.86 at 80. It is larger than MI300X and MI325X at
  every matched per-XCD fraction (clock-confounded).
- **E6:** the default `wvSplitK` plateau (about 1.2×) matches R(n). The kernel sized for n gives R = 0.989 at
  192 CUs, but is worse at 208/184/168/152. Counters: same bytes; time tracks HBM reads in flight.
- **E8:** at 168 CUs, the guardrail workloads are 14–21% slower and use about 9% more J/token.
- `e6_counters.py` now takes its levels from the data (it had the MI325X levels hard-coded).

## 2026-11-03 — MI300X extension 492956 complete; results v2

- Report: [compute_bandwidth_followup_results_20261103.md](compute_bandwidth_followup_results_20261103.md).
- Ran 1 h 13 min on k002-002. leak_ok_v2 passed, so E3-minimal ran. Two eager FETCH_SIZE steps timed out.
- **E2-fine:** R(n) is non-monotone, as on MI325X (272 1.068 … 184 1.010, 152 1.085). The resized kernel is
  slower at every level.
- **E3:** memory-100% vs arithmetic-100% competitor is 1.18× at 232 and 1.21× at 152. The 152-CU decoder alone
  is 15% faster than the 232-CU decoder next to a memory-100% competitor.
- **E7 r2 blind check:** 1/4 points within tolerance, so the model is not validated on MI300X.

## 2026-11-03 — MI350X follow-up prepared (cubw v1.5); bandwidth per CU; cohort index

- Owner: "yes, submit them" (gfx950 leak probe; wvSplitK sizing study).
- Pre-registration: [mi350x_followup_plan_20261103.md](mi350x_followup_plan_20261103.md), committed before any data.
- **Leak v2 on gfx950:** probe completion counts are fixed per launch (506,264–506,282 per CU alone). In the
  positive control, the co-runner, not the probe, lost the shared CUs. v3 instead measures per-CU workgroup
  residency (`svc_bench_v5 cuprobe_t`).
- **wvSplitK sizing:** host-side rounds/waves do not explain it. The levels where the sized kernel is fast
  (256/192/128) are the only ones where every shader engine has the same CU count (hypothesis H_SE). The test is
  a dispatch probe (`svc_bench_v5 dispatch`) plus decode with the balanced size (`e6_balanced`).
- The **B_CU (HBM bandwidth per CU) concept** is marked in the v2 results report (key-concept box), the MI350X
  review and the shoreline report.
- **Cohort index:** `scripts/amd/cohort_index.py` writes `results_published/COHORTS.md`, `cohorts.json` and a
  `cohort.json` in every published folder.
- Reader v1.5 reproduces every 496074 table (only additive keys); 0 test failures.
- Binary: `$WORK/bin/svc_bench_gfx950_v5` (sha256 1d2a5b7d…).

## 2026-11-03 — MI350X follow-up smoke 497081; 8-GPU job 497082 released

- Review: [mi350x_followup_smoke_review_20261103.md](mi350x_followup_smoke_review_20261103.md). 58/58 steps
  completed in 21.5 min.
- **Leak v3:** insensitive (0 of 8 shared CUs flagged by every positive control), so E3 stays blocked. Against a
  full-LDS intruder the probe wins the CU and the intruder starves.
- **Dispatch (P1 holds on one GPU):** at unbalanced levels, 8 CUs get 2 serialized workgroups and the kernel
  takes 1.5–2× as long. A balanced grid gives one workgroup per CU.
- **Pilot decode:** 208 CUs with the kernel sized for 192 gives 12.60 ms vs 12.48 ms at 256 (default kernel at
  208: 15.15 ms).
- 497082 was released unchanged.

## 2026-11-03 — MI350X follow-up 497082 (8 GPUs): H_SE supported, leak v3 insensitive

- Review: [mi350x_followup_review_20261103.md](mi350x_followup_review_20261103.md). 48 min; 269/269 steps with
  a return code had rc = 0. Tables: `results_published/amd_20261103_mi350x_cubw_v1_5_followup_job497082/`.
- **Leak v3:** insensitive on L0 and L1 (0 of 8 shared CUs flagged by each positive control). E3 did not run.
- **H_SE (pre-registered P1–P3): all pass.**
  - Unbalanced masks serialize 2 workgroups on some CUs.
  - Sizing `wvSplitK` to balanced(n) gives decode R 1.004 (232→224), 1.009 (208→192), 1.07 (184/168→160) and
    1.17 (152→128). The stock kernel gives 1.18–1.23.
  - Observational and clock-confounded.

## 2026-11-04 — v1.6 follow-ups pre-registered and submitted (leak v4 on MI350X; H_SE on MI300X)

- Pre-registration: [followups_v16_plan_20261104.md](followups_v16_plan_20261104.md), committed before any data.
- **A, MI350X:** leak test v4 with the `svc_bench_v6` start-delay probe (full-LDS, 200 µs gaps).
  - The decoder itself on 0..n+7 is a required positive control.
  - If it passes on all 8 GPUs, E3-minimal runs.
- **B, MI300X:** H_SE on gfx942.
  - Dispatch probe, balanced-size decode and shapes at 10 levels.
  - Key prediction: the stock full-device kernel itself serializes (SEs 9,10,10,9), so sizing for 288 is faster at
    304.
- Two one-GPU smokes run first. Each 8-GPU job is held until its smoke is reviewed.

## 2026-11-04 — MI350X leak v4 smoke 499331: sensitive and passing; 499332 released

- Review: [mi350x_leak4_smoke_review_20261104.md](mi350x_leak4_smoke_review_20261104.md).
- Required positives (full-LDS probe and the decoder on 0..n+7) flag 8/8 shared CUs at 192 and 128.
- Natives and the decoder at n flag 0 (largest excess ≤ 0.0025).
- The 8-GPU job 499332 was released.

## 2026-11-04 — MI300X shader-engine smoke 499333; 499334 released

- Review: [mi300x_se_smoke_review_20261104.md](mi300x_se_smoke_review_20261104.md). 52/52 steps had rc = 0.
- **Full device:** the dispatcher matches 9,10,10,9, with one workgroup per CU. The full-device part of the
  prediction looks likely to fail.
- **Reduced unbalanced masks:** these serialize, as on MI350X. At 272, decode with the kernel sized for 256 runs
  at 1.003 of 304 (stock 272: 1.060).

## 2026-11-04 — MI350X leak v4 + E3-minimal 499332: leak_ok_v4 passes 16/16; E3 runs on MI350X

- Review: [mi350x_leak4_review_20261104.md](mi350x_leak4_review_20261104.md). 153/153 steps with a return code
  had rc = 0; outputs 105/105, 1 digest.
- Leak v4: positives sensitive on all 8 GPUs at 192 and 128; natives and the decoder at n flag 0 (largest decoder
  excess 0.002). Not pre-registered: positives also delay ~17 unshared probe CUs on this node (25–36 flagged vs 8
  in the smoke); no flag or verdict changes.
- E3-minimal (8 blocks): memory 100% / arithmetic 100% = 1.25 (192), 1.23 (128). Expected direction met.
  Arithmetic 100% costs ~2%, memory 100% ~25–27%. Observational, clock-confounded.

## 2026-11-05 — MI300X shader-engine study 499334: H_SE refuted on MI300X (pre-registered); balanced sizing recovers decode to 128 CUs

- Review: [mi300x_se_review_20261105.md](mi300x_se_review_20261105.md). 337/337 steps with a return code had
  rc = 0; outputs 98/98, 1 digest.
- Port bug: lane L1's dispatch probe crashed (cell-name collision with L0). Fixed in plan.py v1.6.1 (`tag`);
  P1m judged on L0 only; the verdict does not depend on L1.
- P1m fail (the full device does not serialize; reduced unbalanced masks do, 4/4). P2m fail (304 only: 3/5).
  P3m (a) pass at all 4 levels, (b) fail (0.9984, upper CI 1.00002). Verdict: refuted on MI300X.
- Not pre-registered as a whole: balanced-sized decode R 0.993–0.998 at every level 288…128. This revises 492956
  ("resizing slower at every level" — all unbalanced sizes). B_CU at which decode stays free: ~42 GB/s per CU on
  both MI300X and MI350X.

## 2026-11-05 — Experiment handbook

- Owner asked for full write-ups that another agent can follow. New: [handbook/README.md](handbook/README.md)
  (overview, glossary, pipeline, index of all 28 experiments, current conclusions, open items) and chapters
  01–05. [handbook/05_minor_checks.md](handbook/05_minor_checks.md) writes up the checks that were only in this
  log (470176 attempts 1–2, 483497, 492951, 496003, 496056/496059/496060), reconstructed from the raw `$WORK` files.
- `scripts/amd/cubw/judge_se_mi300x.py` added; it reproduces 499334's `hse_judgment.json` byte for byte.

## 2026-11-05 — Goal follow-up G1–G8 (goal_v1): plan, code and submissions

- Owner order: execute G1–G8 on all three cohorts, no budget cap, mixed serving in G2. Controlled clocks are not
  authorized, so they are marked unavailable and not attempted.
- Pre-registered plan: [goal_followup_execution_plan_20261105.md](goal_followup_execution_plan_20261105.md) (commits
  1dbd43ac, fab0ea00). Frozen G8 predictions: `docs/amd/goal/g8_frozen_model.json`.
- New code: `scripts/amd/goal/` (serve_mix, counter_audit, isa_meta, plan_goal, analyze_goal, g8_model, goal.sbatch,
  submit_goal.sh, test_goal; 0 failures), plus `cubw.py` step kind `serve`.
- The CU-count override reaches only the skinny GEMMs (wvSplitK for n ≤ 5 tokens; wvSplitKrc for 10–128 on gfx950).
  Prefill and B8 decode use hipBLASLt, so G2 traces the kernel route per case.
- Cost-rate correction: plan.py rates were about 8× the real charge multipliers; goal_v1 uses 1.0, 1.2 and 1.4.
- Submitted from release fab0ea00: smokes 502423 (mi3001x) and 502424 (mi3501x). The 8-GPU jobs 502425 (MI300X),
  502426 (MI325X) and 502427 (MI350X) are **held** until the smoke review.

## 2026-11-05 — goal_v1 smokes reviewed; productions released

- Smokes 502423 (MI300X, 56 min) and 502424 (MI350X, 42 min): 54/54 steps rc 0, no failed acquisitions. Review:
  [goal_smoke_review_20261105.md](goal_smoke_review_20261105.md); published under
  `results_published/amd_20261105_{mi300x,mi350x}_goal_v1_smoke_job50242{3,4}/`.
- Bugs: analyzer crash (natives), G7 per-tick 6× overstatement, ISA unbundle (fatbin section), counter ordering.
  Fixed in `2d81405a`; ISA re-run on devel CPU for gfx942/gfx950 (392 kernels each).
- Tuned-decoder leak v4 is sensitive and clean on both architectures (smoke).
- Owner's additive OC0–OC7 assignment (`11a639d2`) says to preserve the queued releases, so the held productions
  were released **unchanged on fab0ea00** (502427 at 14:54, 502425/502426 at 14:55). Counter coverage gaps go to OC.
- Pilot observation: FETCH_SIZE = 1.00× useful read bytes on gfx942 (pre-MALL), 0.50× on gfx950 streaming loads;
  decoder FETCH_SIZE per tick ≈ compulsory bytes on both.

## 2026-11-05 — OC-v0 (overlap/service calibration): plan and pilots

- Owner's additive OC0–OC7 assignment (`11a639d2`). Pre-registered plan:
  [overlap_calibration_execution_plan_20261105.md](overlap_calibration_execution_plan_20261105.md) (d6dced90), written
  before any OC data; OC6 dev/held-out sets and acceptance, and the OC4 decision rule, are fixed there.
- Disassembly: vLLM bf16 wvSplitK issues `v_mfma_f32_4x4x4_16b_bf16` + `global_load_dwordx4` + `ds_read_b128` on both
  gfx942 and gfx950. svc_bench v7 adds route-matched `mfma4`/`mfma4_lds` and known-schedule controls `split`/`fused`.
- Container rocprofv3 1.3.2 ships the thread-trace decoder (host ROCm 7.2 does not); a copy is in
  `$WORK/lib/rocprof-trace-decoder` for the host-side ATT probe.
- Pilots on separate single-GPU allocations (G1–G8 untouched): 502623 (mi3001x, MI300X), 502625 (mi3501x, MI350X),
  release d6dced90, 45 steps each, 4 h limit.

## 2026-11-05 — OC-v0 pilots reviewed; development jobs

- Pilots 502623 (MI300X) / 502625 (MI350X): 45/45 steps rc 0 each. Review: `docs/amd/oc_pilot_review_20261105.md`;
  published `results_published/amd_20261105_{mi300x_oc_v0_pilot_job502623,mi350x_oc_v0_pilot_job502625}/`.
- OC4 candidate A unavailable (SQ_ACTIVE_INST_* are instruction counts); candidate B (ATT per-CU timelines,
  `scripts/amd/oc/oc_att.py`) passes (ii)–(iv) on both cohorts, split check degenerate in the pilot.
- Amendments: SQ_INSTS_VALU expectation from ISA (v_pk_fma_f32); reader re-parses template-kernel CSVs.
- Development plan (`plan_oc.py --kind dev`) submitted after this commit.

## 2026-11-05 — OC6 development (502805 / 502806) and freeze

- 44/44 steps rc 0 each. Review and freeze: `docs/amd/oc_dev_review_20261105.md`; frozen
  `docs/amd/oc/oc6_frozen_{mi300x,mi350x}.json` (committed before the held-out job).
- Issued MFMA = 4·m·⌈k/1024⌉ exactly (grid/mask independent). Pre-registered M1 fails in development (η > 1, 19/40 and
  25/40 in-sample); η not identifiable from timings (C/M 0.04–0.07, collinear). ATT: X/A_C = 0.94–1.00 on every
  development shape (compute hidden under outstanding loads per CU). Amended M6 = sqrt(O² + (κM)²) frozen alongside.

## 2026-11-05 — OC6 held-out (502898 / 502899): not accepted

- 68/68 steps rc 0 each. Judged with the committed frozen files (sha256 fd6486c9…, 9c9381c5…).
- MI300X: M1 40/60 (−1.3 %), M6 53/60 (−1.6 %); MI350X: M1 18/60 (+12.7 %), M6 39/60 (+5.1 %). Neither accepted.
- Issued-MFMA form exact on 48 held-out points per cohort. Results: `docs/amd/overlap_calibration_results_20261105.md`.

## 2026-11-05 — G1–G8 MI350X main (502427) analysed

- 710/710 steps executed (96 competitor_only steps journal without t_end), 0 failures; 2 h 37 min on mi3508x.
  In-job goal analysis crashed on the release snapshot (fab0ea00 `natives` bug); re-run post hoc with the fixed
  reader on a devel node → `results_published/amd_20261105_mi350x_goal_v1_auto_job502427/`.
- G1 (observational, clock-confounded; controlled clocks not authorized): R at matched grid 0.99–1.00 down to
  mask 192; 1.055 (160), 1.155 (128), 1.392 (96); stock grid at reduced mask +17–19 %.
- G8 partial judge: the one measured held-out point (MI350X n = 96) has |R_pred − R_obs| = 0.066 > 0.05 per-point
  limit → REJECT already fixed by the per-point rule; MI300X/MI325X points pending (jobs 502425/502426 queued).

## 2026-11-07 — G1–G8 MI300X (502425) and MI325X (502426) analysed; final G8 judge

- MI300X: 593/594 steps rc 0 (one G7 eager FETCH_SIZE step at full mask timed out, no retry per plan); 3 h 53 min.
  MI325X: 590/590; 3 h 12 min. In-job goal analysis crashed on both (same fab0ea00 reader bug); re-run post hoc on
  devel → `results_published/amd_20261107_mi300x_goal_v1_auto_job502425/`, `amd_20261106_mi325x_goal_v1_auto_job502426/`.
- G1 sized grid: R ≤ 1.005 down to 128 CUs on both gfx942 cohorts; 1.009 (MI300X) / 1.034 (MI325X) at 96.
  Isolation leak_v4 fails on both → G5 not released there.
- G8 final (`docs/amd/goal/g8_judge_final.json`): REJECT, MAE 0.035, max error 0.133 (MI325X 96).
- `model_inputs.json` added to all three goal folders (`scripts/amd/goal/model_inputs.py`).
- Results: `docs/amd/goal_followup_results_20261107.md`.

## 2026-11-07 — OC transfer check, OC5/OC7 synthesis (no new GPU steps)

- Qwen2.5-7B graph trace vs frozen models (`scripts/amd/oc/oc_transfer.py`): per-step projection error M1 +9.8 % /
  M6 +8.7 % (MI300X), +5.2 % / −3.1 % (MI350X); shape-level errors up to +31 %.
- OC delivery files per cohort in the held-out folders (`scripts/amd/oc/oc_deliver.py`).
- OC5 mechanism table and dispositions: `docs/amd/overlap_calibration_results_20261107.md`.

## 2026-11-07 — G5 extension on gfx942: pre-registration, smoke 507394, storm fix

- Plan `docs/amd/goal_g5x_plan_20261107.md` (commit 9af6d272): leak test v5 = leak v4 suite plus launch-storm
  negative controls (svc_bench_v8 `storm`, `storm_small`) on the decoder mask; G5 runs on placement, leak v5 sets the
  disposition only.
- Smoke 507394 (mi3001x, 20/20, 19.5 min, pilot): storm_lds crashed (per-CU buffer not allocated in `storm` mode);
  fixed and rebuilt before the mains were released (§5 amendment, commit 3bf9cd7e). Smoke leak v5 at 256 OK.

## 2026-11-09 — G5 extension mains MI300X (507396) and MI325X (507397) analysed

- 360/360 steps each, 1 h 04 min each; in-job `analyze_g5x.py report` ran cleanly.
- Leak v5 available and sensitive on both (storms 139–176 k kernels/s vs decoder 39–44 k/s). OK 8/8 at n = 128;
  6/8 at n = 256 on each cohort (fail MI300X L2/L4, MI325X L5/L6) → leak_ok_v5 false → G5 **observational:
  isolation not established**. The uniform ≈ 0.25 probe step at n = 256 also appears with storms and with low-rate
  natives on other GPUs, so it is not specific to launch rate.
- G5 (8 blocks): mem100 1.19 / 1.22 / 1.26 (MI300X n 256/192/128), 1.16 / 1.18 / 1.21 (MI325X); arith100 1.03–1.06;
  inactive 1.00; mem100/arith100 1.10–1.20, CIs far from 1.
- Published: `results_published/amd_20261108_mi300x_goal_g5x_g5x_job507396/`,
  `amd_20261109_mi325x_goal_g5x_g5x_job507397/`, smoke `amd_20261107_mi300x_goal_g5x_g5x_smoke_job507394/`.
  Results: addendum in `docs/amd/goal_followup_results_20261107.md`.

## 2026-11-09 — G5 on gfx942 with leak test v6: pre-registration and smoke 511190

- Diagnosis from 507396: probe 256–303 has 1,2,2,1 CUs per shader engine on every XCD; rotating shader-engine dispatch
  gives 2 or 0 probe workgroups on some CUs, and a co-runner shifts the phase (the ≈ 0.25 step).
- Plan `docs/amd/goal_g5y_plan_20261109.md` (commit 83a01dbc): CU map (`scripts/amd/goal/cumap.py`), two
  shader-engine-balanced probe lists per level, leak v6 rule with a validity check; G5 rerun on placement.
- Smoke 511190 (mi3001x, 51/51, 44.5 min, pilot): map_ok, k = 1/3/5 at 256/192/128, both lists proven, probe alone
  valid (0.000 / 0.000) everywhere, no start failures → mains 511191/511192 released unchanged.

## 2026-11-15 — G5 leak v6 mains MI300X (511191) and MI325X (511192) analysed

- 528/528 steps each, first attempt, rc 0; 1 h 20 min / 1 h 19 min.
- Leak v6 valid, sensitive and OK on 48/48 GPU × level × list per cohort: decoder T8 ≤ 0.005, natives ≤ 0.005,
  positives 0.39–0.72 → leak_ok_v6 true → G5 **isolated (leak v6)** on both cohorts.
- G5 (8 blocks): mem100 1.19 / 1.22 / 1.26 (MI300X n 256/192/128), 1.14 / 1.16 / 1.19 (MI325X); arith100 1.06 (MI300X),
  1.02–1.03 (MI325X); inactive 1.00; mem100/arith100 1.11–1.19. MI300X repeats 507396 within 0.005.
- Published: `results_published/amd_20261110_mi300x_goal_g5y_g5y_job511191/`,
  `amd_20261111_mi325x_goal_g5y_g5y_job511192/`, smoke `amd_20261109_mi300x_goal_g5y_g5y_smoke_job511190/`.
  Results: addendum 2026-11-15 in `docs/amd/goal_followup_results_20261107.md`.

## 2026-11-18 — Chunked-prefill campaign: harness, dev allocation 529777, stage 1 (529791)

- Owner execution prompt (handoff `docs/amd/chunked_prefill_campaign_20261118.md`, commit 1d8d7b5c). Design and
  pre-registration `docs/amd/cp_campaign_design_20261118.md`; harness `scripts/amd/cp/`.
- Dev allocation 529777 (MI300X, 22 min): validated policy scheduler, step replay, prefix replay, open-loop serving,
  colocated servers, runner + competitor + rocprofv3. Fixes: stock 512-token graph limit; P2pNccl KV path needed both
  GPUs visible, NCCL_CUMEM_ENABLE=0 (kernel 5.14) and VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1 (30/30 requests through
  the real KV transfer).
- Stage 1 529791 (mi3008x, 1 h 18 min): 122/122 steps, first attempts, no composition mismatch. Experiment 1 headroom
  (5 % rule) 0–16 tokens everywhere; prefill tokens cost almost linearly from the first token. SLO pilot values and the
  rate-grid amendment: design section 11. Published `results_published/amd_20261118_mi300x_cp_s1/`.
- Queued: s2 529873 (MI300X, experiment 2 development + experiment 3 serving), x1 529874 (MI350X), x1 529875 (MI325X).
- 2026-11-18 14:24 (s2 529873, node k002-002): all eight running engines failed within 18 s with "unspecified launch
  failure" (one step per lane, different configurations, including stock ones that passed in stage 1). `amd-smi metric
  --ecc` afterwards: GPU 3 73 deferred and 1 correctable, GPU 2 2 deferred ECC errors; kernel log shows SOC throttling
  warnings. Classified as a node hardware (RAS) event, not a campaign failure; each step's attempt 1 is preserved and
  attempt 2 was started automatically. Record: `<root>/ras_ecc_after_1424.txt`.
- MI350X x1 529874: every Qwen2.5-32B engine at 128 CUs hung in piecewise graph capture; diagnosed on single-GPU MI350X
  slices (530032, 530036); fallback capture limit 32 (design amendment 13), rerun as x1_cap32 530065.
- 530065 (cap 32) also hung, this time on a 64-token iteration run eagerly. Qwen2.5-32B at 128 CUs on MI350X is
  blocked (design amendment 13, updated). The MI350X reproduction was rerun at 192 CUs as x1_low192 530192 and
  completed. Published: `amd_20261118_mi350x_cp_x1{,_cap32,_low192}`.

## 2026-11-18 — Chunked-prefill campaign: s2, MI325X x1, s3 and follow-ups

- s2 529873 (6 h 3 min): 95/95 steps. The 8 steps hit by the RAS event completed on attempt 2. MI325X x1 529875
  (42 min): 17/17 steps. Published: `amd_20261118_mi300x_cp_s2`, `amd_20261118_mi325x_cp_x1`. Tuned selection:
  `scripts/amd/cp/params/mi300x_s3.json`.
- s3 530467 (5 h 18 min, node k002-002): 33/33 steps.
  - `e5_q32_balanced_colo_tuned` attempt 1 failed: two servers raced on the Inductor/Triton cache ("Cubin file saved by
    TritonBundler not found"). Attempt 2 completed.
  - Every disaggregated prefill worker on balanced (≥ 2 rps) and pheavy (≥ 1.5 rps) died on vLLM 0.23
    P2pNcclConnector `assert new_block_ids is not None`: a continuation chunk of a chunked prompt needed no new block.
    All later requests in those traces failed (counted as incomplete).
  - Fix: `cp_sched._p2p_none_blocks`, unit-tested against the real class on devel.
  - Rerun of the four affected cases plus exploratory 128-seat decode cases: plan s3d (530958).
  - Disaggregated decode-heavy traffic was capped by the common `max_num_seqs` = 64 on the single decode worker.
- s3 left out the pre-registered held-out stock reference (mixed, B = 2048, full). It was added as plan s3r (530904).

### 2026-11-19 — cp s3r and s3d complete; campaign report final

- s3r (job 530904, mi3008x, 46:52): 18/18 steps, 108 traces complete. Held-out stock reference (mixed B = 2048, full):
  dheavy 3.0, balanced 0.75, pheavy < 0.375 rps (Poisson, all seeds). Published `results_published/amd_20261118_mi300x_cp_s3r`.
- s3d (job 530958, mi3008x, 24:07): 7/7 steps, 42 traces complete, no connector crash with `--p2p-none-blocks-fix`.
  balanced disagg full/r128 ≥ 4 rps; pheavy disagg full/r128 1.12 rps; exploratory 128 seats: dheavy disagg full ≥ 8,
  r128 6.0, colocated-stock ≥ 8. Published `results_published/amd_20261118_mi300x_cp_s3d`.
- Report `docs/amd/cp_campaign_results_20261118.md` completed (experiment 5, win/lose/uncertain, area-model inputs,
  deviations 10–13).

### 2026-11-19 — cp s4 smoke passed; s4 released

- Smoke s4_smoke (job 531379, 4 min): four-GPU P2pNccl disagg works. 2P2D balanced at 2 rps: 40/40, routes over all
  four workers. 3P1D pheavy at 1.5 rps with 128t decode and 8 GiB decode KV (32,768 tokens, confirmed in the server log):
  40/40, no errors, 0 preemptions. Published `results_published/amd_20261119_mi300x_cp_s4_smoke`.
- Full s4 (job 531381, 70 steps, pre-registered in design section 14) released from hold.

### 2026-11-19 — cp s4 and s4r complete

- s4 (job 531381, 4:25:13): 70/70 steps, 420 traces. Published `results_published/amd_20261119_mi300x_cp_s4`.
  e6: pheavy 3P1D 4.5/4.5 vs colo4_tuned 3.75/3.0 rps (pre-registered win); dheavy and balanced tie at the top of the
  grid. e5s: seed-201 rankings confirmed on seeds 202/203. e7: KV-limited below 16 GiB (full) or 32 GiB (128t, dheavy);
  128t needs ≈ 11–50% more decode KV at equal rate.
- e6 balanced 3P1D: the decode worker aborted with HSA_STATUS_ERROR_OUT_OF_RESOURCES at the top rate in both seeds.
  The second attempt s4r (job 531813, decode gpu_memory_utilization 0.80) sustained 6 rps on both seeds and aborted
  again at 8. Both attempts are used; the row is reported as a lower bound (results deviation 14).

### 2026-11-20 — cp s5 decode-only CU sweep (e8)

- Pre-registered in design section 15 (commit ee580682) before submission. Job 534996, mi3008x, 2:22:09, 40/40 steps,
  320 traces. Published `results_published/amd_20261120_mi300x_cp_s5`; results in report section 7.
- Knees (pre-registered definition): dheavy 224 CUs, balanced 192, dheavy with 16 GiB KV 224. With 256 seats and
  unconstrained KV, the sustainable rate holds to 96 CUs (dheavy, ≥ 12 rps) and 128 (balanced); per-token ITL rises
  ≤ 1.21× to 224 CUs, 1.3–1.8× at 128–192 and 2–3× below. H1 and H2 rejected for dheavy and confirmed for balanced;
  H3 rejected on its criterion, though rate under 16 GiB falls with every CU step below 256.
- Deviation 15: decode-worker HSA out-of-resources abort in 10 of 16 balanced runs at ≤ 192 CUs, all above the
  sustainable rate; no second attempt.

### 2026-11-24 → 2026-11-26 — long-context / long-output chunked-prefill campaign (L1–L5)

- Design `docs/amd/lc_campaign_design_20261124.md`, amendments 1–4, each committed before the data it governs.
  Report `docs/amd/lc_campaign_results_20261124.md` (final).
- Jobs:
  - smoke 547179 (harness bug, kept) and 547207 (mi3001x, 0:30);
  - lc1 547842 (5:47; L1, L2, L3A, L4, pilot);
  - lc2 548920 (6:33; development serving, L3B, L4 re-runs, counter audit);
  - lc3 555664 (8:31; held-out, bursty, 7B replication; 63/71);
  - lc3fx 558807 (1:15; 8/8 re-runs after the cp_sched preemption fix, amendment 4).
  All on mi3008x except the second smoke. Allocation after the campaign: 400.2 / 900.
- Failures kept:
  - lc1 PMC attempt-1 errors and the FETCH_SIZE illegal access (both re-run in lc2);
  - the counter-audit launcher bug;
  - 8 lc2 attempt-1 `hipErrorLaunchFailure`;
  - 8 lc3 steps aborted with `hidden waiting queue received requests` (vLLM preemption under the separate policy).
- Headline results:
  - Chunking wins held-out lo2048 (0.75 vs 0.5 rps). It loses lctx and lprompt under the p95 SLO (0.2 vs 0.3,
    0.0375 vs 0.15).
  - Under a 1 s worst-gap cap, only mix2048 is feasible on lctx and no policy on lprompt.
  - Decode attention runs at ≈ 3 TB/s of KV on both 32B and 7B.
  - No post-MALL byte counter exists (11 tested).

### 2026-11-26 → 2026-11-27 — lc follow-on: disaggregation at long prompts (ld, ldfx)

- Design amendments 5 (section 15) and 6 (section 16) of `docs/amd/lc_campaign_design_20261124.md`, each committed
  before its data. Results: report section 10.
- Jobs:
  - smoke 559804 (0:05, 2/2 steps);
  - ld 560897 (7:26, 16/16 steps exited normally);
  - ldfx 561983 (1:54, 3/3 re-runs at consumer gpu_mem 0.70).
  All on mi3008x. Published `results_published/amd_20261126_mi300x_lc_ld` and `results_published/amd_20261127_mi300x_lc_ldfx`.
- Headline results:
  - Primary SLO: colo4_whole ≥ 1.6 / ≥ 0.8 rps (lctx / lprompt) beats every disaggregated ratio (best ≥ 0.4 / 0.3).
  - Producer prefill is 1.6–2.0× slower than colocated (connector cost). KV hand-off p99 ≤ 0.12 s.
  - Stall SLO: d3p1 wins lprompt (0.3 vs 0.2); lctx d2p2 ties mix2048 (0.4, crash-limited).
  - H1 partly supported, H2 rejected, H3 passes.
- Failures kept:
  - consumer-engine `hipErrorLaunchOutOfResources` in 4 ld steps and again in both lctx d2p2 re-runs (as in s5
    deviation 15);
  - lprompt d3p1 seed 202 receive-buffer overflow spilled to the host pool (no failure).

### 2026-11-27 → 2026-11-30 — lc follow-on: scenarios that may favour disaggregation (ld2a/b/c)

- Design amendments 7–9 (sections 17–19) of `docs/amd/lc_campaign_design_20261124.md`, each committed before its data.
  Phase selections (A → `ld2_kv`, B → `ld2c`) were recorded before the next phase was submitted. Results: report
  section 11.
- Jobs, all on mi3008x:
  - ld2a 562877 (0:37, 6/6);
  - ld2b 563412 (11:04, 11/16, one step failed both attempts at startup) + 565566 (4:25, 4 resumed);
  - ld2bfx 565569 (0:40, 1/1 re-run);
  - ld2c 572794 (5:14, 6/16, died at 100% project quota) + 577700 (7:43, 10 resumed).
- Published: `results_published/amd_20261127_mi300x_lc_ld2a`, `…_ld2b`, `amd_20261128_mi300x_lc_ld2bfx` and
  `…_ld2c`. The ld2c `ld_tables.json` holds phases B and C combined.
- Headline results:
  - HA refuted: 16/4/2/1 RCCL channels and PUT vs PUT_ASYNC leave producer prefill at 1.7–1.9× colocated.
  - lclo 8 GPUs: colocated 3.2 rps (primary) vs best disaggregated d2p6 0.4. Under worst-gap caps ≤ 500 ms, only
    disaggregated deployments are feasible (d2p6 0.4).
  - Bursty lclo: the same pattern (d2p6 0.2, colocated infeasible at ≤ 500 ms).
  - Half-CU decode (152 CUs) matches full-CU d2p6 under every SLO except itl50 (−1 step).
  - mixdoc: d4p4 1.5 rps vs colocated ≤ 1.0 under every cap ≤ 1 s (clean, not crash-limited), with chat worst gap
    63–76 ms vs 3.7–18.8 s and −21–25% J/token. Uncapped, colo8_whole wins 6.0 vs 1.5.
  - Hypotheses: HB1 supported at caps ≤ 500 ms; HB2 and HB4 uncertain (crash-limited); HB3 refuted (confounded); HC1
    supported (stall); HC2 supported; HC3 supported except primary (genuine loss).
- Failures kept:
  - Consumer `HSA_STATUS_ERROR_OUT_OF_RESOURCES` abort in all 18 disaggregated ld2b/ld2c steps and in 3 of 5 ld2a
    disaggregated settings. Same dispatch signature throughout; cause unknown.
  - ld2b colo8_mix8192_s202 compile-cache startup race (both attempts), re-run under amendment 8.
  - ld2c bursty d2p6_s201 lost to quota exhaustion. Preserved as `lost_job572794_quota` and re-run.
  - Our auto compile caches (165 GB) were removed, and the wrapper now cleans up after itself.
  - The engine-death detector's shutdown false positive was fixed; ld decisions are unchanged.
