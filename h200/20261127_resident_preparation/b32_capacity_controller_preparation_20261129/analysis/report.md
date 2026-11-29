# Explicit B32 headroom controller candidate

Unapplied, CPUvalidated only. No GPU run. The failedR17B32/C4096stockwarmup remains preserved. A possible KVcapacity constraint is unresolved, and no capacity repair is claimed.

The candidate adds an explicit primaryB32/C4096-only `b32_headroom087_v1` selector and forwards it through bootstrap/coordinator/worker. It changes only GPUmemoryutilization0.85to0.87. Separate immutableconfig filenames, per-row config hashes and execution-route metadata label this new configuration. Existing default bytes/routes and all shape/precision/model/seed/conditioning/barrier/output/clock/isolation/strictreference gates remain unchanged.

Nine CPU safeguards passed: default config immutability, soleenginechange and declaration, wrongshape/profile rejection, refusal to overwrite a different profileconfig, actualpilotcommand/config/failed-arm labeling, unchangeddefault acquisitionroute, bootstrap/worker forwarding, CLI rejection before workerexecution, and refusal to overwrite an altered conditioned profileconfig before the next producer executes. `git apply --check` passed against both currentcanonicalbasehashes.

Adopt only at a terminal safe boundary after revalidatingbasehashes and preservingjobs/results. Applypatch, retest and publish source before a fresh bounded GPU pilot. Own exactfull64dualHF/all7actualkernelproofs and3x9x10cohort remain required; early resourcepilot exit0 cannot qualify a curve. Evidence and structured adoption conditions are in `../results/candidate_source.json`.
