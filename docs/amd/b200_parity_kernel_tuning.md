# AMD whole-decoder kernel tuning at reduced CU counts

**Find how many compute units (CUs) each available AMD GPU can give up while keeping optimized whole-model decode within 5% of the best full-device implementation.** Measure how much of that headroom requires kernel changes, how memory service constrains it, and where prefill or serving rules it out.

This is the next assignment on `amd/mi300x-phase0`. The owner's execution prompt activates it. Implement the experiments, submit and monitor Slurm jobs, analyze results, and commit and push the evidence on this branch. Use judgment to adapt the implementation to each GPU. Preserve scientific controls and record deviations. Earlier campaign queues are historical. Preserve active jobs and frozen run roots.

## 1. Schedule by live availability across all AMD GPUs

**Cover every distinct AMD GPU model accessible to this project on Slurm.** One allocated GPU suffices for each primary case. Use additional granted GPUs for independent cases and replicas. A GPU type needs its own results even if it shares an ISA with another model. Different partition aliases for identical hardware do not require duplicate campaigns. Track materially different GPU partitions or memory configurations separately.

Start with low-frequency, read-only discovery on the login node. Adapt commands to local permissions and accounting.

```bash
git status --short --branch
sinfo -o '%P %a %l %D %t %G %f'
sinfo -N -o '%N %P %t %G %f'
squeue -u "$USER" -o '%.18i %.16P %.32j %.8T %.10M %.10l %R'
squeue --start -u "$USER"
sacct -S now-7days -u "$USER" -o JobID,JobName,Partition,State,Elapsed,AllocTRES
```

1. Reconcile current jobs, project balance, account/QoS, reservations, access, billing granularity, storage quota and time limits. Check eligible partitions with `scontrol show partition` and device/GRES details with `scontrol show node` where allowed. [Start estimates](https://slurm.schedmd.com/squeue.html) may be missing or change. Verify actual GPU SKU, physical identity, CU count, architecture, partitioning and free memory **inside** each allocation.
2. Historical leads are MI300X (`mi3001x`, `mi3008x`), MI325X (`mi3258x`) and MI350X (`mi3501x`, `mi3508x`). Discover any additional accessible AMD models and include them. These names, previous quotas and CU counts are hints. Record visible but ineligible types and reasons.
3. Choose the earliest feasible smoke slot with enough time and memory. If several are comparable, favor an untested type, then MI350X because the old half-CU result was poor, then lower cost. **Do not wait for a preferred GPU while another eligible type can advance the work.** Queue independent short jobs on different types within site, account and project limits. If a rare type is busy, leave one eligible job pending and continue elsewhere.
4. Prefer a single-GPU request where supported. On whole-node-only partitions, validate the first lane before expanding. Use the granted devices for distinct cells or replicas, bind one GPU per worker, and pair comparisons on the same device. Track shared host and power effects. Never use unallocated devices, run GPU work on login nodes, alter clocks, power, firmware, partitions or permissions, or interrupt unrelated jobs.
5. Maintain `docs/amd/cu_tuning_status.md` and a machine-readable queue. Include GPU type, partitions, verified hardware, expected cost, job IDs, release SHA, queued/running/completed cases, blockers, remaining work and exact resume commands. Recheck availability at job boundaries. Avoid duplicate submissions across aliases. Monitor to terminal state with Slurm accounting and verify artifacts. A pending type remains pending. If access or budget prevents progress, document it and finish all other eligible work.

Use separate immutable releases and plans per cohort. Adapt [the Slurm submission pattern](../../scripts/amd/goal/submit_goal.sh), [worker](../../scripts/amd/goal/goal.sbatch) and [container launcher](../../scripts/amd/vllm_in_container.sh). Audit hard-coded paths, node sizes, masks, GPU index mapping and model caches first. Dry-run all lanes and commit the runnable plan before submission. If resuming, confirm the release and plan hashes agree and skip only previously validated cells. Start with a short smoke plus a paired baseline, estimate production time from observed costs and split long queues into restartable jobs. Ensure the release includes the new documents, kernels, dependencies and tests. Use job-local compile caches, monitor quota and clean up only disposable caches owned by this job. Retain raw data under `$WORK/results_amd/`.

## 2. Starting evidence and what is new

Read [AMD G1–G8 results](goal_followup_results_20261107.md), [acceptance rules](goal_followup_execution_plan_20261105.md), [handbook](handbook/06_goal_and_oc.md) and [long-context results](lc_campaign_results_20261124.md). Reuse code and compatible evidence. The [old hook](../../scripts/sitecustomize.py) adjusted the workgroup grid for `wvSplitK`. The CU mask controls where work runs. `CUBW_CU_COUNT_OVERRIDE` only changes selected dispatch decisions. Check the actual kernel route. The override missed the 7B batch-8 path in prior tests.

At Qwen2.5-32B, B1, 4096 tokens, grid-sized decode at 128 CUs relative to full **stock** measured −0.6% on MI300X, +0.5% on MI325X and +15.5% on MI350X. Clocks varied. Reproduce this anchor and investigate why the models differed.

The [B200 final report](https://github.com/yanggon-kim/26_memory_centric_gpu_h100/blob/409b96c6/b200/analysis/report.md) and [pooled trials](https://github.com/yanggon-kim/26_memory_centric_gpu_h100/blob/409b96c6/b200/analysis/p8_pooled.md) are the comparison standard. In BF16 vLLM graph decode at B8/4096, 72/148 SMs cost +3.66% on 14B and +4.02% on 32B against tuned full. At 7B B32, a custom GQA kernel helped, but a 72-SM pass became inconclusive over nine starts. Quality checks remained open. These are timing references, never acceptance targets.

## 3. Priority order within each GPU type

Give each available GPU type an early P0–P2 result before exhaustively expanding one model. Continue through all feasible priorities on every type. Use separate CPU analysis while GPU jobs run.

| Priority | Work | First useful output |
|---|---|---|
| P0 | Inventory, mask proof, correctness and calibration smoke | A verified optimized decode path |
| P1 | Full and reduced stock, plus the old grid override | Stock slowdown and kernel routing |
| P2 | Independent full and reduced tuning, whole-step integration | Five-way comparison with intervals |
| P3 | Diagnose misses, implement custom kernels, remeasure | First versus second tuning round, boundary and quality |
| P4 | Compute, bandwidth, request generation and sensitivity | Per-CU-count ceilings and evidence for the bottleneck |
| P5 | Batches, contexts, long outputs, prefill, mixed serving and energy | Where the saving survives or disappears |
| P6 | Independent confirmation, cross-GPU synthesis and publication | Report, limitations, model inputs and reproducible data |

### P0. Verify hardware, software and restriction

Record Slurm binding, device UUID or stable pseudonym, XCD (compute die) and shader-engine layout, active CUs, clocks, power, temperature, throttling, other activity, memory capacity and quota. Pin the container digest, ROCm driver/runtime, compiler, Torch, vLLM, Triton, hipBLASLt, attention backend, source revisions, build targets and runtime flags. Smoke a checked kernel and a full model generation. Measure native full and full-count masked controls.

- Prefer the proven [`HSA_CU_MASK` queue control](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/env_variables.html) for whole-engine coverage. Use a fresh worker per mask and set it before runtime initialization. Verify which device index the runtime applies after Slurm remapping. Confirm subprocess inheritance. Leave the grid override unset for stock.
- Probe [HIP execution contexts](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/execution_context.html) if supported. Test resource splitting, `hipGreenCtxCreate` and `hipExecutionCtxStreamCreate` with the loaded runtime. Alternative stream APIs are [`hipExtStreamCreateWithCUMask` and `hipExtStreamGetCUMask`](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/stream_management.html). Use one restriction mechanism at a time unless testing their interaction. Do not require a ROCm upgrade.
- Query alignment and grant. Balance CUs across XCDs and shader engines. On the old eight-XCD cohorts start with validated multiples of eight and test a second balanced placement at the boundary. Use [placement probes](../../scripts/amd/cubw/svc_bench_v8.hip) and [physical mapping](../../scripts/amd/goal/cumap.py) to record the actual XCD, shader engine and CU sets. Requested bit counts alone are insufficient.
- Capture distinct HIP Graphs under each restriction, workload and kernel choice. For execution contexts the graph nodes inherit the context at capture. Redirecting replay alone cannot establish confinement. In separate diagnostics verify capture and replay, graph entry/interior/exit, auxiliary streams, logits and sampling, with physical probes and dispatch/queue evidence. Test for escapes using the validated cohort-specific [isolation controls](goal_g5y_plan_20261109.md) including positives. Keep instrumentation outside timing.
- Label each path verified whole-step, model-only, partial or unverified. If optimized graph confinement fails, try another supported route, retain verified eager curves separately, and continue eligible full-GPU traffic, tuning and scheduling work. Record the precise blocker. Never infer CU restriction from a smaller grid or occupancy alone.

### P1. Match the B200 workload

Use Qwen2.5-Instruct with BF16 weights and KV, one GPU, tensor parallelism 1, pinned [B200 revisions](https://github.com/yanggon-kim/26_memory_centric_gpu_h100/blob/409b96c6/b200/configs/model_revisions.json), greedy output, EOS ignored, seed 20261013, prefix caching, speculative decoding and detokenization disabled. Record substitutions as distinct cohorts. Match the fastest stable vLLM graph path, log actual backends and graph fallbacks.

The reference weights are pinned below so compute nodes can use local mirrors.

| Hugging Face ID | Revision |
|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` |
| `Qwen/Qwen2.5-14B-Instruct` | `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` |
| `Qwen/Qwen2.5-32B-Instruct` | `5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd` |

| Axis | Required order |
|---|---|
| First comparison | 32B B8/4096 at full, approximately 75% and 50%, plus 32B B1 historical anchor. Start on 7B if memory or weight access blocks 32B |
| Matched B200 cases | 14B and 32B B8, 7B B1/8/32/64, 32B B1, 1.5B B1/8 at 4096. Include 1K controls for 1.5B and 7B B1/8 |
| CU sweep | 100%, 87.5%, 75%, 62.5%, 50%, 37.5%, 25% retained. Deduplicate attainable counts, add historical anchors and refine around 5% with adjacent legal counts. Measure a lower failure when possible |
| Extension | Sweep B1/8/32/64 at 4K for 7B, 14B and 32B. Sweep 1K, 4K, 16K and 32K at B1/B8. Reserve output positions, use 32000 when the limit is 32768. Record OOMs and exact lengths |

For the synthetic B200 comparison prompts use token `(i + 3*j) % 10000` at position i for request j. Reserve separate seeded random and natural-language prompts for validation. Match the [B200 timing driver](https://github.com/yanggon-kim/26_memory_centric_gpu_h100/blob/409b96c6/b200/scripts/engine.py). Prepare fresh uncached requests, verify one first output per request before decode, allow 0.3 s settling, skip four decode ticks and time the next 20 growing steps with one trailing output. Confirm one token per request per step, no prefill, preemption, batch drift or swaps. If a long prompt requires chunking, verify the barrier or classify as mixed. Also run sustained windows without settling.

Report synchronized wall ms per complete engine step, GPU period with all streams accounted for and actual aggregate output tokens/s. Include scheduling, all layers, attention, KV updates, projections, normalization, LM head, logits and sampling. Keep separate prefill, operator-only and instrumented timings. Verify graph replays and compare against native production settings.

### P2. Separate generic tuning from the benefit of retuning for fewer CUs

Let F be the verified full count and n the actual reduced count. For every primary comparison run all five arms on identical inputs. At each legal n use the same full references from that session. Add the historical grid-only override as a sixth diagnostic arm. Save chosen algorithms, grids, compilation settings, actual dispatch signatures, workspace and fallbacks.

| Arm | Definition |
|---|---|
| S(F) | Native unrestricted stock vLLM |
| S(n) | Restricted stock with unchanged defaults |
| T(F) | Best validated implementation independently tuned for full hardware |
| X(n) | T(F)'s choices frozen at n, graphs recaptured for n |
| T(n) | Independently tuned at n, including stock and the transferred winner as candidates |

Hold data layout, precision, KV capacity, scheduler policy and useful work fixed for comparable arms. If a library silently retunes X(n), label it adaptive and withhold the strict transfer claim. Give full and reduced counts equal search budgets and candidate families. Include every new kernel on the full GPU. Test both native and full-count restricted controls for wrapper overhead.

1. Profile full and reduced stocks separately with ROCTx and available rocprofv3 activity tracing. Rank changes by absolute added time per step. Confirm whether `wvSplitK`, hipBLASLt, Triton, AITER or another backend actually runs. Separate attention forward/reduction, QKV, O, gate/up, down, LM head, normalization, RoPE, KV writes, sampling, gaps and uncovered work. Use interval unions for concurrent kernels.
2. Reproduce dominant shapes including strides and bias. Search hipBLASLt solutions, split-K and skinny GEMM grids, including the [E6 shape controls](../../scripts/amd/cubw/e6_shapes.py). Try Composable Kernel, HIP or Triton where the library loses. Sweep workgroup geometry, waves, tiles, pipeline stages, LDS use, register pressure, occupancy and tail waves. Record compilation failures and every candidate measured.
3. For grouped-query attention (GQA), verify physical KV heads, page layout, query grouping, actual split count and reduction traffic. Compare supported vLLM backends and AITER, Triton or HIP implementations. Sweep split-KV, tiles, head grouping, scheduling and workgroup residency. Do not assume more splits win.
4. Screen in isolation under the same mask and graph policy, then integrate winners into vLLM. Select by complete decoder latency on tuning inputs. Freeze per-shape configurations and search logs before fresh validation. Do not use confirmation data to pick a faster baseline.

### P3. Second kernel round and independent confirmation

Implement at least one targeted custom kernel or dispatch change for the dominant measured loss on each distinct architecture. Share source across compatible GPUs, then retune and validate each SKU. Prioritize B32/B64 attention when workgroups spill into extra waves. Try smaller per-workgroup LDS/register footprints, multiple resident workgroups per CU, local online-softmax reduction and alternate KV partitions. The [B200 GQA source](https://github.com/yanggon-kim/26_memory_centric_gpu_h100/blob/409b96c6/b200/scripts/gqa_lib.cu) illustrates the idea. Adapt the design to AMD wavefronts, MFMA and LDS. If projections dominate, prioritize their measured bottleneck instead.

Check isolated kernels against a high-precision reference, including irregular lengths, page boundaries and nonuniform batches. Test in the whole decoder and ablate projection-only, attention-only and combined changes. Compare the new full-GPU winner and the prior library attention with the same projection choices in the same session. Preserve round-one failures. Document a blocked custom integration and pursue another feasible bottleneck.

**Decision protocol for P1–P3**

- Preregister search budgets, relevant shape list, held-out prompts, clock and correctness gates, exclusions and pairing before production. For final cells use ≥3 independent fresh engine starts per arm, ≥3 untimed warmups and ≥10 matched randomized blocks per start. If masks require separate processes, pair by GPU, session, seed, prompt and round. Balance order across restarts, bracket comparisons with full controls and avoid simultaneous timed jobs on one device.
- Use a ratio of medians over paired trials. Hierarchically bootstrap starts then matched blocks with 10,000 resamples, seed 20261013. Keep whole trials intact. Publish pointwise two-sided 95% intervals, all start medians, clean pair counts, exclusions and all-trial sensitivity. Never pool GPU types. Lock a boundary and confirm on new data. Repeat it and the adjacent lower count in a second session, targeting ≥6 starts total and ≥9 when decisions disagree. Report every comparable session together and separately.
- Report stock penalty `S(n)/S(F)−1`, practical penalty `T(n)/S(F)−1`, primary fair penalty `T(n)/T(F)−1`, frozen penalty `X(n)/T(F)−1`, specific retuning benefit `1−T(n)/X(n)` and full tuning gain `1−T(F)/S(F)`. Include ms, tokens/s, n/F and percent reduction. A timing pass requires the unrounded upper bound ≤5%. A lower bound >5% fails. Otherwise label inconclusive. Also report 1%, 3% and 10% boundaries, nonmonotonic cases and the smallest tested passing count.
- Apply the old AMD clock gate to each reported pair, including the tuned baseline. Require pooled in-window maximum/minimum graphics clock ≤1.05, monitor memory clock and power, and report thermal, contention and drift sensitivity. Flag missing or unstable clock evidence as observational. Never filter unfavorable sessions after seeing the outcome.
- Keep timing, placement, clock and correctness verdicts separate. Require exact greedy token digests versus native stock for qualified AMD noninferiority. On matched prefixes check finite logits, maximum absolute difference ≤0.5 and equal argmax unless the reference top-two gap ≤0.25. Compare directly against stock and separately against an FP32-matmul control. Record first divergences, RMS and maximum error by shape. Use teacher forcing for shared histories beyond divergence.
- The B200 timing winners had unresolved numerical outliers. Add a fixed held-out natural-text quality check for stock, T(F), T(n) and the adjacent failing count, including the final custom kernels. Compare paired next-token loss/perplexity and greedy agreement with a predeclared acceptable margin and confidence interval. Confirm the tuned **decode** path runs during scoring. A prefill-only evaluation misses these kernels. Retain failures even if stock also misses the FP32 control. Withhold equivalence claims whenever correctness, placement or clock gates fail.

### P4. Explain what limits performance

At each verified count calibrate large BF16 GEMM, shape-specific projections, copy and read-only streaming with rotating buffers larger than cache. Check outputs and useful byte accounting. At full, near-boundary and failing counts, compare stock, frozen and retuned kernels in detail.

1. **Request generation.** Sweep independent loads, vector width, active workgroups per CU, occupancy, stride, KV gathers, dependent pointer chasing and balanced versus alternate placements. Hold useful bytes fixed. Report useful GB/s, GB/s per active CU, achieved wave counts where measurable, registers, LDS, spills and latency. Test a concurrency change in the decoder. Distinguish falling stream capacity from poor kernel utilization.
2. **Traffic and rooflines.** Probe permissions with a real capture. Use [counter validation](../../scripts/amd/goal/counter_audit.py) and the existing G4 streaming, L2 and last-level cache controls. Validate units, coverage and graph path. Keep physical HBM, pre-cache requests, useful bytes and analytical demand distinct. If blocked, save the error, use activity traces and HIP events, and leave unsupported physical fields NA. Do not bypass restrictions. An eager trace needs its own timing and scope.
3. For dense projections estimate `2 × B × in × out` FLOPs. For attention estimate `4 × B × query_heads × L × head_dim` per layer and `2 × B × KV_heads × L × head_dim × element_bytes` past KV reads. Include weights, writes and temporaries explicitly. Compare kernel performance with `min(C_n, BW_n × intensity)` using matching calibrated ceilings and byte conventions. Label useful-byte rooflines as proxies. Record GPU busy time, idle gaps and uncertainty. Service estimates alone cannot uniquely measure overlap.
4. **Bandwidth sensitivity.** Reuse the [G5 isolation design](goal_g5y_plan_20261109.md) where applicable. On an exclusively allocated device keep the victim CU mask fixed and reserve disjoint CUs for an owned helper. Compare absent, idle, arithmetic, cache-resident and low/medium/high memory loads. Verify physical separation, overlap, actual traffic, clock stability and a sensitive leak probe with positive controls. Recalibrate victim stream and compute ceilings under each treatment. Report latency against achieved helper activity. Estimate local decoder bandwidth elasticity only with G4-validated decoder-side measurements and independent calibration. Otherwise report the contention response only. Never infer hardware scaling from contention alone.
5. **Projection.** Use measured fair time ratio r. For assumed scalable time fraction f and delivered bandwidth multiplier ρ, report `projected time / full tuned time = r × (1 − f + f/ρ)` and inverse speedup. Sweep f from 0 to 1 and ρ = 1.10, 1.25, 1.50, 2.00. Propagate uncertainty and report break-even. Label projections conditional. CU masking leaves the physical chip intact and cannot measure reclaimed area, HBM stack feasibility or cost.

### P5. Check serving limits and energy

Use the [existing replay](../../scripts/amd/cp/cp_replay.py), [serving driver](../../scripts/amd/cp/cp_serve.py) and [trace generator](../../scripts/amd/cp/cp_trace.py). Compare full, near-boundary and lower allocations. Start with 7B and repeat key transitions at 32B or the largest feasible matched model.

- Separate isolated prefill, sustained decode and mixed serving. Test 1K/4K/16K/32K prompts and 128/1024/4096 output tokens within capacity. Include long-output reasoning-style and mixed-length requests. Measure whole prefill versus chunked budgets 256/512/1024/2048 and engine defaults where supported. Verify actual chunks.
- Replay identical arrival traces at low, near-saturation and overload rates with a burst repeat. Log pure-decode, mixed and prefill-only iteration counts and GPU time, TTFT, inter-token latency, time per output token, p50/p95/p99, goodput under declared latency targets, throughput, queue growth and preemptions. Compare stock and tuned dynamic execution, record fallback frequency and separate fixed-batch-only kernels. Use full prefill plus restricted decode as a phase-isolation proxy. Keep modeled KV transfer separate from prior physical disaggregation results.
- Measure gross board J/output token for matched full and reduced stock/tuned variants, including final kernels. Use ≥3 independent sustained windows per arm, ≥5 seconds, ≥5 accumulator updates and ≤10% disagreement against bracketed integrated power. Save raw sensors, clocks and valid-window token counts. Report NA on failed gates. No silent idle subtraction. A masked board cannot establish energy savings on redesigned silicon.

### P6. Publish, verify and hand off

Use `scripts/amd/cu_tuning/` for new runners and tests, `docs/amd/cu_tuning_design.md` for preregistration and amendments, `docs/amd/cu_tuning_status.md` for Slurm progress and limitations, `results_published/<unique-cohort-job>/` for compact evidence, and `docs/amd/cu_tuning_results.md` for the final report. Append to [the experiment log](experiment_log.md). Preserve old campaigns.

- Commit scripts, exact commands, immutable configs, environment and model hashes, search candidates, selected kernels, patches, job IDs, per-trial CSV/JSON, correctness, placement, sensor checks and machine-readable model inputs. Keep heavy traces and raw logs on project storage with paths and checksums. Never commit credentials, restricted data, model weights or private prompts.
- Produce a GPU-by-workload coverage table including every detected type and every blocked or pending case. Plot five-arm timing curves, first versus second tuning rounds, batch/context boundaries, request and roofline curves, sensitivity, energy and serving. Compare with B200 on matched shapes using normalized ratios and explicit differences in clocks, software and quality. State the strongest counterexample.
- Test pairing, thresholds, clock/quality rejection, mask routing, failed-counter fallback, manifest completeness and resume logic. Rebuild summaries from committed trials. Publish early after the first complete pair and after each milestone via one coordinated Git writer. Fetch, reconcile concurrent work, push to `origin/amd/mi300x-phase0` and verify the remote SHA. Never force-push.
- Continue through all feasible work. A queue delay is not proof of unavailability. Report terminal failures and partial coverage honestly. Leave exact resume commands for outstanding jobs. Finish with the report path, commit hash and a clear verdict for each GPU on timing, correctness, memory sensitivity and the limits of the architecture inference.
