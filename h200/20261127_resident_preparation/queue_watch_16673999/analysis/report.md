# R35 scheduler observer

Read-only five-minute scheduler/run observer for job16673999. All snapshots remain under resident_preparation. No observer Git staging, commit or push while the campaign parent is nonterminal; preserve queued numerical/private source and parent-owned run roots.

Observer interruption: execution handle32400 returned143; original observerPID628794 no longer present. Direct Slurm check05:13:18UTC confirms job16673999 remainsPENDING, no start/end recorded. Cause is unresolved. Restarted the existing single-lock observer in tmux windowh200-watch-16673999; logs remain in results/watch.log, first query preserves05:15:17UTC. Measurement job/source unchanged. A tail follower may be renewed without restarting this tmux-owned observer.

Read-only follower renewal: `/usr/bin/python3 -B -u h200/20261127_resident_preparation/queue_watch_16673999/follow.py`. Manual--check-only passed at2026-12-05T06:31:51UTC, verifying the existing observerPID1108177 and48complete log lines; zero Slurm queries/Git writes/restarts. Evidence: results/follower_CPU_check.json. The helper counts complete newline-terminated records before tailing from the next line so concurrent partial log writes are retained. Run it only after an existing follower is confirmed terminal; never replace the observer or measurement job from a follower failure.


Terminal closeout2026-12-06: parent and all steps COMPLETED0:0,00:54:22–01:40:21UTC. Watcher exited normally after terminal accounting. Six16Kprefill captures independently verified; contention acquisition0 clock-rejected. No replacement submission was triggered by a monitoring failure. Terminal evidence: results/terminal_accounting.json.
