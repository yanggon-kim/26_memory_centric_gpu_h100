# R27 allocation closeout

Job16386463 FAILED after12m01s, not preemption. Two H200s used0.400556GPU-hours. Node-local exact assets verified in376.685s. Both synthetic native transport workers exited0, but consumer isolation monitor recorded61samples without a GPU PID; producer had52owned-PID samples of170. Original CPU reader rejected at its nonempty-PID coverage gate. No strict model-reference or4K/32Kwindow comparison started; qualified coverage stays28%.

Evidence: results/closeout.json, results/native_component_CPU_review.json and results/final_slurm_accounting.psv. Both parent/core archives have verified receipts and recomputed destinationSHA256. Archived originals remain unchanged.

Limitation: native transport outputs alone cannot prove monitored ownership, modelKV, decoder correctness or timing. Investigated raw per-role monitor/process/log records; retain the failure. Exact cause of the sampling gap is unresolved. Prepare one bounded explicit completion handshake that keeps the CUDA actor alive until a strict owned-PID sample is acknowledged; validate on CPU and a fresh allocated pair, with unchanged payload/source/isolation gates. Do not rerun this unchanged cohort or relax any clock gate.
