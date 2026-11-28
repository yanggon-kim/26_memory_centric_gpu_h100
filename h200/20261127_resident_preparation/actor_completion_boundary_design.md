# Bounded actor completion repair after job16291556

Status: implemented in versioned canonical sources at a closed boundary;102CPUchecks passed. Not GPU-tested, no new submission yet. See results/actor_completion_repair_CPU_review.json and results/actor_completion_final_CPU_tests.json.
Keep the original consumer process rejected and every original sample/archive.

## Evidence and purpose

The NSYSconsumer actor PID2476708 has7710monitor samples. Only the final row rejects ancestry (process unavailable). Its preceding row verifies the same actor as owned. The rejection is9.885272645seconds after the final recorded request completion and199.102810658seconds after the selected profiler stop. Both actors exited0and all12literal functional rows passed. Actual monitor maximum gaps are4.904579413seconds producer/4.625580180seconds consumer, despite nominal50ms.

The isolation gate is correct to reject an unavailable lookup. Do not accept missing PIDs, cache old ownership as an exemption, drop the final row, accept exit0, or requalify this cohort. Prevent the acquisition race instead: keep the actor alive until a final strict sample closes an explicit synchronized GPU measurement window.

## Implemented contract and review checklist

1. Add a pure CPU completion protocol helper, initially outside the canonical numerical tree for CPU tests, then promote/version before a new allocation. A supervisor generates a fresh nonce and fixed ready/ack paths per role, job, UUID, label and source identity. Reject preexisting/symlink paths and mismatched identities.
2. Add an explicit optional h200_session CLI/run option for an actor completion boundary. Legacy behavior stays the default. Enable only for the profiled connector roles initially. The actual NSYS/Python numerical command remains pinned; pass the protocol specification through the supervised environment.
3. The profiled actor calls completion only after functional.main returned, all12trials and diagnostic closes passed, existing owned cleanup finished, and profiler capture stopped. Perform torch.cuda.synchronize outside all measured/captured request windows. On any error, do not emit readiness. The reviewed actor code records real sync timestamps and binds ready metadata to immutable run/gate/spans/cleanup hashes.
4. The actor atomically publishes ready and waits alive for a matching acknowledgement (bounded15seconds and within the unchanged overall role/pair deadlines). It performs no further GPU measurement. CPU teardown after acknowledgement is a separate lifecycle phase, not a timing/energy window. Do not use os._exit, which could bypass profiler/report shutdown.
5. The monitor must retain every existing foreign/unavailable/error rejection. After a normal fully owned NVML sample, validate the ready marker, actual actor ancestry/liveness, expected source/job/UUID/nonce and completed-work ordering. Actor PID must have been observed as owned during GPU work. If the GPU is now empty, still verify actor liveness/ancestry explicitly. Any unknown or foreign current process rejects; there is no exemption.
6. Flush the final sample with a bound readiness hash/window-end record before acknowledging and stopping the measurement monitor. The actor can exit only after that acknowledgement. If acknowledgement/readiness is missing, malformed, inconsistent or timed out, reject the command. Record the exact monitor window and separate subsequent process cleanup. Before any later GPU case, retain the original full idle gate.
7. Require the new boundary proof in the connector reviewer when the new pair declares the completion protocol. Independently check hashes, nonce/actor identity, all samples, timing order and final marker. Reject omitted proofs. Preserve strict behavior on old records; job16291556 must still reject.
8. Keep original12trial counts, profiler request selection, kernel association logic, strict default HF/unchanged StaticCache gates, source isolation, role660s/pair840s bounds and15minute closeout reserve. No clock/power/driver/MIG/system change.

## Required CPU checks before any GPU retry

- Real CPU child remains alive until acknowledgement; final monitor sample precedes exit.
- Strict foreign and unavailable ancestry still reject, even with a ready marker.
- Missing/stale/wrong nonce/job/UUID/PID/source markers reject; preexisting and symlink output paths reject.
- No GPU-sync success means no readiness; actor timeout is preserved and fails.
- Missing final sample, malformed or missing acknowledgement/proof rejects.
- Immutable output hashes/timestamp ordering and actual actor ancestry are validated.
- Legacy supervisor/reader paths and existing connector tests retain behavior.
- Actual rejected consumer record still rejects; no retrospective gate change.

## Next campaign sequencing

Publish the completed rejected-isolation diagnostic recovery first. At a safe closed boundary pull with --ff-only (disable local pull.rebase configuration for the command), verify both required ancestors, then version/promote the bounded repair and run CPU contracts. No GPU command is ready merely from this design.

The next full producer cohort also needs the already prepared startup-budget/provenance repair (336/512/332s phase budgets,3900s complete admission, original3acquisitions/3warmups/10timed and660s cap unchanged). The prepared node-local bytecode batch patch avoids restoring22522removed .pyc files on near-quota scratch; it is unapplied. A fresh two-H200 job can run producer work after fresh functional gates, with conditional repaired connector capture only if its entire1800s bound still fits. Preserve all failed/clock-rejected outcomes; never retry solely to seek favorable clocks. Decide final job route after actual CPU validation and allocation admission.
