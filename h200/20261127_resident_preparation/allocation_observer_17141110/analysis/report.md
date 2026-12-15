# Job 17141110 allocation observation

Two H200s allocated on atl1-1-03-019-14-0. Start 2026-12-15T02:15:33+00:00; scheduled end 2026-12-15T04:15:36+00:00; first preemption eligibility 2026-12-15T03:15:33+00:00. Node-local staging is underway.

Allocated UUIDs: GPU-b51c6186-ac3b-5149-8b8a-f33943072c47, GPU-5fdf3697-20d4-8564-a920-317ecda4e1a9. Early read-only inventory reports NV18 between the pair, driver 615.71.09, RmProfilingAdminOnly=0 and 143201 MiB free on each board; temperatures31/30C. These are startup observations, not measurement qualification.

The job targets whole/chunk1024 and whole/chunk4096 at context1024, three fresh paired physical captures on each independently owned GPU. Both budgets may execute one prefill step; retain null controls. Physical counts do not establish clean TTFT, bandwidth, serving goodput or energy.

Observers write only under resident preparation; the nonterminal parent owns all active run roots. Exact commands and raw output are in logs/slurm.json and logs/early_inventory.json.

Runtime/model staging verified in308.365968s. Initial parent checkpoint remote c8ae6ba8cbf3b123657b290a486d84f96f6dc9cb closed with positive cleanup. Both independent case controllers passed inventory and entered optimized smoke at02:25:16–17UTC. This passes the preceding fresh-lifecycle failure point; it is not correctness, physical-counter or performance qualification. Source/session details: results/initial_case_launch.json.

### 2026-12-15 job17141110 physical-prefill warmup JIT observation

The C1024 whole-prefill selected-counter acquisition on budget1024 logged Triton `_compute_slot_mapping_kernel` JIT during inference. Evidence: `h200/20261127_resident_preparation/allocation_observer_17141110/logs/first_counter_JIT_snapshot.json` (snapshot SHA256 fa8a6bd241067d101abdc0e5092a142b4cd26f8d69911ec9dc1040424c151c7e). Startup/instrumented elapsed time cannot establish clean TTFT or achieved bandwidth; physical DRAM/L2 counts still require unchanged full64, selected-range replay, counter and independent terminal review gates. No timing qualification is claimed and no warmup or output gate was weakened. Continue the registered physical-count comparison; future clean timing requires a separately declared shape-covered warmup pilot and unchanged clock/isolation gates. The active parent retains its report; reconcile this note beside the case after terminal closure.

### 2026-12-15 job17141110 budget4096 third-pair compiler failure

The third whole-prefill arm (acquisition2,C1024,budget4096) exited1 after108.414s with `nvcc fatal: Host compiler targets unsupported OS` while FlashInfer built its sampling extension. No NCU report exists; replay and counter gates failed. Two prior whole/chunk pairs passed controller checks but cannot complete the registered three-pair comparison. Evidence: `h200/20261127_resident_preparation/allocation_observer_17141110/results/counter_failure_diagnosis.json`; failed log SHA256 6c6539332bc07586447ba8a91809174c5d35604269ecf9fcd9953b029cb8f273. No thermal block was recorded. The exact compiler failure cause remains unresolved; an observed shared FlashInfer cache path does not prove a race. Preserve all arms and failed evidence. Inspect frozen compiler/cache/NVCC evidence and require a distinct bounded versioned pilot before recovery; no unchanged retry, repetition trimming or crossUUID pooling. The other budget1024 control captured6/6arms pending independent review. Observer note will be reconciled into the affected case report after terminal parent state.
