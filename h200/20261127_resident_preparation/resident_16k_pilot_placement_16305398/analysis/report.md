# Actual-kernel placement: conditioned 16K eager pilot

The original Nsight SQLite exports were read in read-only mode. Recomputed windows exactly match the parent placement rows. All captured decoder kernels belong to the expected primary/Green context and no CUDA-graph kernels were present.

| Condition | Available SM grant | Actual kernel Green-context ID | Kernel launches in ticks4–6 |
|---|---:|---:|---:|
| stock | 132 | 0 | 2553 |
| green132 | 132 | 2 | 2553 |
| green40 | 40 | 3 | 2553 |

These are available resource grants, not an occupancy claim. Counts refer to three instrumented decode steps per condition on GPU GPU-65a6b105-6e04-92aa-fa60-593cfe4d76ca. The fixed one-second/private256MiB memory_settle_v3 conditioning changes cache history. The complete default-dynamic and unchanged StaticCache HF gate is evaluated separately and is not certified by this placement-only component. No quantitative3x10 acquisition is certified here. No latency threshold or speedup is inferred from the instrumented pilot. Optimized graph restriction remains separately blocked.

Raw SQLite databases and original process/monitor/source evidence remain parent-owned under the active numerical run. This companion archives only copied closed placement rows and CPU verification metadata; raw-run archival awaits its safe terminal boundary.

Reproduction: import the pinned `shoreline_timeline.read`; locate the unique completed NVTX range named in each row, call `read(database, driver_green_context_id or0, range)`, and require exact equality with the preserved parent windows. Source and database hashes are in `results/verification.json`.
