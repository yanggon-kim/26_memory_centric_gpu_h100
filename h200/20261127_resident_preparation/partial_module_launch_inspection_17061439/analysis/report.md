# Retained R49 partial callback/launch observations

Read-only inspection after all4terminal Slurmstates and exact parent archive seal. It correlates only the callbacks actually recorded in the archived v1 collector. The original missing outer model callback and rejected full coverage gate remain explicit in every role. No missing callback is synthesized or waived. See results/inspection.json for matched/empty/ambiguous/unmatched and exported bidirectional closure observations. These are intrusive partial observations, not full semantic/trace completeness, clean timing, serving, physical bytes or energy qualification.

All6partial inspections have0empty recorded core callbacks,0ambiguous innermost range matches,0blocking profiler diagnostics and positive bidirectional closure for exported API/kernel records. This does not repair missing callbacks or prove simultaneous API/kernel loss absent.

| Arm | Role | Model-marked matched kernels | Matched context | Context grant SMs | Unattributed kernels |
|---|---|---:|---|---:|---:|
| stock | producer | 1542 | {0: 1542} | 132 | 158 |
| stock | consumer | 105210 | {0: 105210} | 132 | 2274 |
| green132 | producer | 1542 | {0: 1542} | 132 | 158 |
| green132 | consumer | 105210 | {2: 105210} | 132 | 2274 |
| green112 | producer | 1542 | {0: 1542} | 132 | 158 |
| green112 | consumer | 105210 | {2: 105210} | 112 | 2274 |

Every recorded model-marked kernel uses the expected context in its own actor/capture; Green grants132/112are verified from its bound driver allocation. This is an observation about recorded, marked kernels only. Unattributed kernels and the missing outer model callback remain unresolved; full decoder/model/trace qualification remains false. Engine-call context observations are retained separately and do not turn intrusive host spans into clean latency or goodput.

Arm names describe the consumer allocation. Allthree producers have realKV transfer enabled and stay on their default132SMcontext. Consumer observations aggregate two first handoff queries and124following post-prompt calls; these counts do not constitute a pure-decode latency sample. Module descriptors were capture-wide, so this report does not invent per-request module identities.

Unattributed kernels:158per producer capture and2274per consumer capture. In each Green consumer trace, all2274unattributed records also carry that actor's Green Context ID2. Their semantic role remains unassigned. Matching context does not identify a kernel's model/sampler/transport role or prove missing events absent. Every gate/qualification limit from the original cohort is retained.

- Limitation R49_partial_module_launch_scope: All6archived captures match their recorded module callbacks to actual launch-correlated kernels with0empty recorded core callbacks and0ambiguities;132/112Green consumers have105210model-marked kernels in the expected granted context. Full outer-model coverage remains rejected.2274consumer and158producer kernels per capture remain semantically unattributed; no clean timing or full trace/model qualification.. Evidence: results/inspection.json; results/contexts.json; exact existing parent strict archive proof. Tried: Read-only terminal and strict archive admission, source/class snapshot checks, actualNVTX/hostAPI correlation,0blocking profiler diagnostics, bidirectional exported launch closure and bound driver context-grant checks. Original full-gate failure preserved; old run files unchanged.. Resume: Validate queued protocol-v2 outer-forward repair on actualGPUdata, then classify remaining unmatched work using explicit source/ranges and preserve unknowns. Decoder-step timing, goodput, traffic and energy require their own matched comparisons.
