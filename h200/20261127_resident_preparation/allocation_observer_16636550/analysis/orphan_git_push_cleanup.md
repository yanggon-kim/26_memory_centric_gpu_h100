# R34 orphan publication cleanup

{
  "observed_utc": "2026-12-05T03:08:37.647060+00:00",
  "job_id": "16636550",
  "issue": "checkpoint_timeout_left_orphan_Git_push",
  "evidence": {
    "orphan_root_pid": 4176755,
    "verified_parent_pid": 1,
    "terminated_pids": [
      4176755,
      4176756,
      4176757,
      4176854,
      4176856
    ],
    "last_observed_orphan_elapsed_s": 294,
    "concurrent_live_final_checkpoint_pid": 4177081
  },
  "action": "Validated orphan Git push command, repository cwd, PPid1 and Git-only descendants on allocated node; sent SIGTERM only to that subtree. Live case publisher and parent preserved.",
  "remote_outcome": "Uncertain until read-only reconciliation; no retry issued.",
  "conclusion_limit": "Capture failures reflect publication control/storage failures; no complete clean contention or16K physical comparison.",
  "resume": "Version process-tree cleanup and comparison-boundary publication after terminal source boundary; verify all writers and remote before publication or archive recovery."
}
