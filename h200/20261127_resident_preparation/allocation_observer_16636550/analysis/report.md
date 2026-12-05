# R34 allocation observer

Job 16636550 is RUNNING on atl1-1-02-012-16-0 with two allocated H200 UUIDs. See results/allocation_started.json for exact identifiers and UTC deadline. Runtime extraction is verified; model staging was pending at first observation. No new scientific result is qualified. Observer writes stay in this preparation root; active roots remain parent-owned.


## R34 startup checkpoint delay — 2026-12-05T02:39:05.961513+00:00

The parent initial checkpoint delayed launch of both measurement pipelines. Allocated-node process evidence showed checkpoint_h200.py -> git push -> git lfs pre-push -> rev-list --objects, with rev-list in cl_sync_io_wait after 61 seconds (checkpoint elapsed75seconds). Initial commit7682f95c5bc627c790ba148913a6fb93ac186f60 exists; push success was not yet verified. No children record was present at that observation. This consumes interruptible allocation time and provides no GPU scientific qualification. Read-only process/file checks preserved the active publisher and source. Allow the bounded parent publication to finish, then verify children; if it fails, retain terminal evidence and version a bounded repair at a safe boundary. Evidence: h200/20261127_resident_preparation/allocation_observer_16636550/results/startup_publication_delay.json. Active parent report remains parent-owned; observer comparison note is here until terminal reconciliation.


Both tracked pipelines launched after the initial checkpoint completed: competition c4096 and prefill_traffic c16384. See results/pipelines_started.json for child PIDs, UUIDs and frozen source. Startup publication delay cleared; no failure inferred from the earlier wait. Scientific qualification remains pending.


Inventory: allocated pair topology NV18; driver RmProfilingAdminOnly:0. Actual profiler captures still required. Both cases have passed inventory; native80/52 split proof completed, idle real-decoder pilot and16K prefill smoke started. Evidence results/live_cases.json; no quantitative qualification inferred. Initial publication delay cleared when both children launched at02:38:38UTC.


Terminal reconciliation: Slurm16636550 completed0:0 at03:15:18UTC; no policy preemption. Independent review reproduces three accepted contention pilots and16K smoke/full64 reference only. One clean idle arm cannot qualify a contrast; no16K physical NCU capture began. Four source/run archives verified. See allocation_closeout_16636550 and pipeline_review_16636550 for final scope, publication timeout evidence and bounded recovery. Observer Git writes are prohibited while future campaign parents are nonterminal.
