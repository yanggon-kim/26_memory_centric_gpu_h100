

## R34 observer storage stall — 2026-12-05T02:48:53.981058+00:00

Login-node ps: observer log reader PID156474 in cl_sync_io_wait after90seconds; observer publisher GitLFS rev-list PID150311 in cl_sync_io_wait after160seconds. Both handles remain live. Shared-storage latency delays observer reads and publication; no scientific performance effect or failed experiment is established by these observer waits. Polled same live handles and inspected OS wait channels; no active writer killed or index lock removed. Resume: Await reads and publisher; inspect allocated-node process state and retained case outputs. Preserve actual case timeouts if any. Evidence: h200/20261127_resident_preparation/allocation_observer_16636550/results/observer_storage_stall.json.
