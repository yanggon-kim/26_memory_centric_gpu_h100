# H200 campaign handoff snapshot

Updated 2026-11-28T18:44:56.469108+00:00. Scheduler observation: 2026-11-28T18:43:03.314207+00:00. Branch `codex/h200-phase01`. This remains an active campaign.

Progress: **approximately20%**, a rough planning estimate of qualified scientific coverage. CPU preparation and rejected/partial captures do not increase it. All12eligible one/two-GPU families remain in scope; four-GPU and optionalTP rows remain deferred.

## Current job and next command

Job **16295410** was **PENDING (Priority)** at the recorded scheduler observation. It requests twoH200s for twohours. It has no allocated UUIDs or allocation deadline yet. Do not submit an overlapping replacement. The submitted source is frozen at `f4e7c4169fa6d8d65a2a870a9c73bb816c963bd0` plus the immutable submitted source pins; subsequent preparation-only metadata commits do not change the numerical scripts.

```bash
timeout 25s squeue -h -j 16295410 -o '%i|%T|%l|%Q|%M|%R'
```

Poll cadence: approximately300seconds. Consult the live scheduler and [campaign index](../results/campaign_progress.json) before launching anything. Filesystem status is not proof of a live process.

The selected pipeline is fresh current-pair inventory, known transport/counter controls, stock/default dynamic/unchanged StaticCache and12real-modelKV functional requests, followed by the full3independent acquisitions ×3warmups/10timed producer comparison. Runtime-only bounds from archived rejected/partial historical observations give336/512/332seconds per phase and3900seconds admission. No historical performance samples enter its estimator. After the full cohort is closed/reviewed/archived, an independent repaired connector capture may run only if1860seconds protected time remains. Preserve all failures and original clock/source/isolation gates.

## Published qualified result

The complete **conditioned eager B1/C4096** curve retains all27conditions, all7actual decoder-placement proofs, strict dualHF agreement and original pooled clock/source/isolation/drift gates. Smallest tested counts within the upper95% confidence-bound latency tolerances are **112SMs at5%,80SMs at10%,40SMs at25%**. NVIDIA thresholds were derived independently; no interpolation or AMD boundary is adopted. The80/96SM nonmonotonicity is retained.

A1second private256MiB read/write operation after prefill and outside timed decode changes cache history. This is conditioned eager evidence. Optimized restriction remains blocked after its bounded Green-context/graph repair. Canonical curve SHA256 `59a787d8ec1660a16ba7c83a0c08cf1359eb7793a2062569621f9bcdfe0d63ed`; do not regenerate it through a generic reader that drops conditioning metadata. [Original qualified review](../../20261127_job16233972_priority/gpu0/results/resident_curve_CPU_review.json).

## Latest closed allocations and evidence

Job16294405 FAILED after1791seconds, not preempted. Its fresh16K stock/strict dualHF/12paired functional requests passed, and its1592-file archive was fully verified. Final archive-receipt publication encountered a transient Git index-lock collision before the producer cohort began. Original archive SHA256 `40a097c29709607a0845a16e6a1cc2422b608eeb23797e3ae2894d7bb5c82e93`. Later closeout/limitations explicitly postdate this archive. No raw evidence was discarded. [Closeout](../results/allocation_closeout_16294405.json).

The publisher now retries only explicit `git add` index-lock collisions for at most60seconds, without deleting locks or retrying uncertain commit/push outcomes. SixCPUtests passed, including real competing-lock release, persistent-lock rejection and unrelated failure. Observers use `git --no-optional-locks`. Fresh allocation validation remains pending.

R12job16291556 produced full NSYS reports and12instrumented functional requests per actor, but the last consumer monitor sample lost live ancestry after GPU work finished. Its original isolation rejection remains binding. Read-only recovered diagnostics preserve914producer and57710consumer launch-associated kernels. Fiftyhost-store and fiftyhost-load CUDAcopy rows each total3.125GiB, matching the selected request ledger. These are literal exported activity bytes in a serialized functional route, not physicalHBM/link bytes or deployed-serving timing. [Recovery report](../connector_recovery_16291556/analysis/report.md); [copy reconciliation](../connector_copy_recovery_16291556/analysis/report.md). The prospective synchronized actor-completion boundary passed102CPUtests but has not yet passed a fresh GPUcapture.

R9job16281263 retained one complete native timing acquisition and partial stock-after before its original165second timeout. Clock gates rejected the stock/producer timing. No qualified producer ratio, physical traffic attribution, loaded end-to-end goodput or primaryJ/token is available from it. [Original partial host timeline](../../20261128_job16281263_native_functional_c16384_producer_quant/analysis/partial_a0_host_handoff_timeline.md).

Closed allocations throughR13total **18.305000allocatedGPUhours**. PendingR14contributes zero until it starts.

## Remaining scope

P0/P1a retain the qualified eager fallback and blocked optimized restriction. P1b retains exact B8default/diagnostic reference failures; B32 and other shapes remain unfinished. P2a needs qualified same-workload physical traffic across the transition; P2b needs disjoint-SM pressure doses/overlap. P3a retains functional policy pilots but needs tuning/held-out offered-load judgments. P3b/P5a need the complete producer comparison, accepted connector attribution, live full/restricted-worker outcomes where eligible, KV/seat and equal-two-GPU deployment measurements. P4a retains a complete clock-rejected1Kprefill cohort and needs longer/prefix/kernel/traffic attribution. P4b/P4c need full long-output/injection/cache/serving measurements. P5c has a verified retained J0–J11audit but new32Bmultishape calibration and frozen held-out predictions remain pending. Portable exact-input/reference/scoring adapters are CPUpreparation; no full portable serving references or newGPUresults are implied.

After the current job closes, publish each complete or rejected comparison and verified archive; select the next eligible priority using actual remaining devices/time. Keep decoder step latency separate from end-to-end goodput, physical counters separate from logical payloads, and all-board energy qualified only by its original gates. [Limitations register](../../../docs/h200_measurement_limitations_20261125.md).
