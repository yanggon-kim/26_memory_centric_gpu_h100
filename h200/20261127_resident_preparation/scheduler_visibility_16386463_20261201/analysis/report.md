# Scheduler visibility for job 16386463

At 2026-12-01 07:22 UTC, squeue failed with a socket timeout; an independent scontrol check failed with the same error. The last successful monitor observation was PENDING at07:16:59UTC. Current state is UNKNOWN, not terminal. Evidence: ../results/observation.json and ../../queue_watch_16386463/results/observations.jsonl.

This limits live allocation/ownership/deadline conclusions and launch/closeout decisions; it changes no measured scientific result. Both read-only commands were tried. Preserve the submitted job and source, retry the same monitor at its next five-minute boundary, and resume only after Slurm confirms the actual state. No cancellation, replacement submission or GPU access is justified by this observation failure.

At07:27:20UTC the next squeue reached its25secondtimeout(exit124). A subsequent independent sacct succeeded and reported PENDING, Unknown start/end, zero elapsed and None assigned. Accounting is reachable; live controller state remains unverified. Evidence: ../results/retry_0727_accounting.json. Preserve the job and continue the same monitor; no terminal inference or replacement submission.

Resolved visibility at 2026-12-01T07:32:45.997023+00:00: the same monitor received a successful PENDING/Priority25 response from the controller. Evidence: ../results/controller_recovery.json. Retain both failed observations and accounting fallback; no job was cancelled or resubmitted, and no scientific result changed. Underlying timeout cause remains unknown.
