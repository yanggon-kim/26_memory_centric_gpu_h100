# B32 bounded headroom preparation

No GPU launched. The failed stock warmup reported132640KVtoken slots; the workload upper logical requirement is32*(4096+64)=133120slots. This is a capacity warning, not proof that KVpreemption caused the observed outputcount/ID assertion.

Prepared the unchanged controlled eager producer with one explicit configuration change: GPUmemoryutilization0.85to0.87. All shape/precision/model/seed/barrier/output/conditioning settings are identical. No power/clock/system settings change. Original failed cohort remains separate. This resourcepilot has3warmups/3diagnostic trials and cannot qualify latency or anSMcurve.

The installed scheduler code can preempt a running request when KVblock allocation fails; this describes a possible path only. A current strictfull64dualHF and ownactualkernelproof/fresh3acquisitioncohort remain mandatory. CurrentHFStaticCache already allocates4160positions for this shape; its implementation and gate remain unchanged.

Activate only via coordinator after both current workers finish, with currentUUID/source/deadlinechecks and1500seconds before launchcutoff; otherwise retire this allocation-specific task. Exact command is represented as structured arguments inresults/plan.json.
