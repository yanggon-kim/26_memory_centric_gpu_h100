# Job 17123781 live allocation observation

Two H200s allocated on atl1-1-03-020-11-0. Start 2026-12-14 11:59:57 UTC; scheduled end 13:59:57 UTC; first preemption eligibility 12:59:57 UTC. Node-local asset staging is in progress.

Allocated UUIDs: GPU-01022bb8-210e-e83f-758b-0dbbf71848f0 and GPU-65a6b105-6e04-92aa-fa60-593cfe4d76ca. Read-only early inventory reports NV18 between the pair, driver 615.71.09, RmProfilingAdminOnly=0, and 143201 MiB free per board. Initial temperatures were 43/38 C; idle SM clocks were 345 MHz. These are startup observations, not timing or counter qualification.

The job will run whole versus budget1024 and whole versus budget4096 at a 1024-token prompt on separate owned GPUs. Each requires three fresh paired physical captures and the original correctness, source, replay, process and closed-monitor gates. Expected one-step null controls are valid; clean TTFT, achieved bandwidth, serving and energy remain outside these physical-count comparisons.

All observations are written under resident preparation. The active parent retains exclusive ownership of its run roots.

Terminal update: all four Slurm rows COMPLETED0:0,11:59:57–12:12:59UTC,782s, not preempted. Both private cases failed before GPU inventory because a fresh lifecycle record was read too early. Zero scientific captures; see ../allocation_closeout_17123781/analysis/report.md. Runtime/model relocation passed byte verification in383.439341s.
