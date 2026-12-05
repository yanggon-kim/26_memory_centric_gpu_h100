

## R34 observer publication lock delay — 2026-12-05T02:49:30.770518+00:00

Own observer checkpoint PID144688 held h200_checkpoint.lock while GitLFS rev-list waited on shared storage. Allocated-node prefill checkpoint PID4152557 waited189seconds in ldlm_flock_completion; competition checkpoint PID4153606 also waited. Validated own observer publisher command and process group144688, sent SIGTERM to that group only. Numerical parent and both pipelines preserved. No index lock removed. Observer commit/push may have partially completed; reconcile local and remote SHA before any independent observer retry. Resume: Give measurement publishers priority; avoid independent observer publication during active allocations. Preserve any timeout/failure and handle at terminal safe boundary. Evidence: h200/20261127_resident_preparation/allocation_observer_16636550/results/observer_publisher_cancellation.json. No numerical qualification is implied.
