# Exact selected-step window adapter preparation

No new GPU measurements. Job16378164 and its submitted CPU orchestration, batch file and canonical numerical source remain unchanged. All candidate code stays in this preparation directory.

Prepared a future versioned --window-endpoints route for shoreline_decode.py, requiring --ordinary-control, timing mode and64outputs. It records windows4–6,31–33and60–62 with exact UTC brackets, monotonic elapsed wall time, separate CUDA-event elapsed, cumulative output/ID ledgers and bracketed before/after hardware queries. It retains the original CUDA event/NVTX/engine-call marker order. Existing legacy ledger work before the4–6end marker remains in scope. Hardware endpoint queries lie outside the selected wall/event brackets but can perturb neighboring execution. Added ledger/event/API costs are retained. The helper adds no explicit CUDA synchronization and performs no per-step file publication. It resolves events only after the original trial's synchronization and refuses pending events. Failed/partial output and active ticks are saved; engine hooks are restored on all exits.

Eight CPU integration/contract tests passed with fake events/engine and real candidate call flow: three selected windows across64calls, unchanged marker positions, disabled route, bad outputs, underlying engine error, endpoint error, pending-event rejection, and nonsequential/overlapping-window rejection. These are CPU semantics tests, not device placement, intrusion, counter/timing calibration or throughput evidence.

Before promotion at a safe terminal boundary: inspect current outcome/manifest, preserve completed/blocked cohorts, review this diff and freeze the new numerical tree. First run a bounded same-UUID/full-output/actual-stream pilot on the new source. Then collect three independent acquisitions with3warmups/10timed trials for event-only versus endpoint/ledger treatment, preserving original clock and <=5%source/control-drift rules and all failures. Use acquisition-paired confidence intervals to assess added instrumentation; do not subtract sensor cost or claim clean timing simply because records exist. Exact endpoint windows need their own original clock qualification using endpoint and interior monitor samples. Check actual decoder kernels fall inside the declared event/range on the intended stream. Keep host wall, CUDA events and sampled GPU-active time separate.

Only after these gates may fresh physical app-range counts from the same new numerical source, workload, settings, UUID, requested ticks and conditioning be joined to an eligible timing denominator. Existing sealed8K/16K/32Kphysical captures remain reusable within their original raw-count scopes. Do not silently combine old187a4a...counts with a newly promoted timing adapter or use63-tick latency/profilerduration as a3-tick denominator. Primary bandwidth and energy stay NA until their own matched evidence passes. This implementation therefore prepares a remedy for P2a; it does not resolve the measurement limitation yet.

Exact current next command:

```sh
timeout 25s squeue -h -j 16378164 -o '%i|%T|%l|%Q|%M|%R'
```

New adapter GPU command is intentionally not presented as executable until source promotion, a new frozen session, eligible allocation and reviewed config exist. Overall qualified coverage remains approximately26%.

- Limitation P2a_exact_window_GPU_validation_pending: CPU adapter now records selected3tick UTC/wall/event/clock windows, but no actual GPU coverage, intrusion or matched-source physical/timing join has been acquired.. Evidence: candidate/shoreline_exact_window.py; candidate/shoreline_decode.py; logs/CPU_tests.log; results/CPU_preparation.json. Tried: Eight CPU contracts passed, including exact original marker order and failure preservation. Kept queued16378164 source unchanged. No bandwidth/energy promotion.. Resume: After current allocation terminal, promote/freeze reviewed adapter; bounded GPU pilot and3x10matched intrusion/clock controls, then same-source/UUID/workload/tick counter/timing join. Preserve old raw captures under original scopes..
