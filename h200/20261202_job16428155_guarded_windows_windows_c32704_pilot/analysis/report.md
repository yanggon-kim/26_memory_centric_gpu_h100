# Exact-window instrumentation comparison

FullGPU optimized BF16 B1,64outputs,memory_settle_v3. Pilot3warm/3timed is separate from3independent10timed acquisitions. Local wall control omits selected CUDA-event records; ordinary event controls bound endpoint/ledger effects. Original source/output/ownership/clock gates remain. No bandwidth,serving or energy acceptance from this controller alone.

- Limitation exact_window_controller: CalledProcessError(1, ['/tmp/h200_assets_3449576_16428155_rta3p7t9/runtime/bin/python', PosixPath('/storage/scratch1/6/jkim4112/gpullm/02_mem_centric/26_memory_centric_gpu_h100/scripts/checkpoint_h200.py'), '--root', PosixPath('/storage/scratch1/6/jkim4112/gpullm/02_mem_centric/26_memory_centric_gpu_h100/h200/20261202_job16428155_guarded_windows_windows_c32704_pilot'), '--message', 'H200 exact windows: publish bounded control_after3warm3pilot; no quantitative comparison', '--push']). Evidence: results/worker_outcome.json; logs; results/processes. Tried: Canonical frozen producers, strict full64HF, exact flags/geometry/outputs/source and original owned-process/clock rules. Resume: Preserve partials; inspect first failing gate before bounded repair. No automatic clock retry or bandwidth/energy acceptance.

Actual disposition: failed_or_partial. Physical bandwidth and primary energy remainNA.

Thermal qualification: True; final status: failed_or_partial
