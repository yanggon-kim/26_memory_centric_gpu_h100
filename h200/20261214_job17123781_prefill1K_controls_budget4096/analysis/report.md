# Whole/chunk40961Kphysical control

Fresh source/UUID and full64dualHF required. Selected physical counts only; no clean latency/BW/energy.

- Limitation prefill1K4096_continuation: FileNotFoundError(2, 'No such file or directory'). Evidence: results/worker_outcome.json; logs; runs. Tried: Fresh child/session, exact UUIDs/source, strict full64reference, closed process monitors, thermal guard and protected budget. Resume: Review actual failed stage before a distinct repair; retain completed arms without crossUUID pooling.
