# B200 experiment plan for the memory-centric GPU

**Find the smallest verified SM allocation that keeps an optimized, complete LLM decode step within 5% of the best full-GPU implementation.** Determine whether kernel tuning moves that boundary and whether the remaining work benefits from more delivered memory bandwidth. A negative result is useful.

This is an execution assignment for `codex/b200-decode-motivation` in [26_memory_centric_gpu_h100](https://github.com/yanggon-kim/26_memory_centric_gpu_h100). Implement the missing runners, run them, analyze the evidence and push reproducible results. Adapt to installed APIs and hardware. Record every consequential change and its reason. No other machine or research checkout is required.

## What this can establish

Our proposed decode accelerator could trade arithmetic area for memory interfaces while retaining the ability to issue many concurrent reads. A conventional GPU might still handle prefill. We need five pieces of evidence.

| Question for the motivation section | Evidence that would support it | Evidence that would weaken it |
|---|---|---|
| Does decode use little arithmetic per byte? | Low intensity relative to measured machine balance, high read demand | Compute saturation or a host bottleneck |
| How much compute headroom is usable? | Small whole-step loss with a verified SM cut, including larger models | Penalty already large at moderate cuts |
| Can software recover lost performance? | Retuning wins against the full-GPU winner run unchanged at the same reduced count | Both counts benefit equally, or only one operator wins |
| What breaks first? | Streaming speed holds while application delivery falls, recoverable by increasing independent loads | Data volume, arithmetic, launch or reduction costs explain the change instead |
| Would more bandwidth help? | Step time responds more strongly to calibrated bandwidth changes than to compute changes | Little response, mixed prefill dominates, or requests cannot feed HBM |

A restricted SM allocation also removes access to those SMs' schedulers, registers, shared memory and load/store resources. It leaves the physical GPU, HBM stacks and package in place. A positive result motivates studying a different balance. It cannot establish freed die area, PHY shoreline, stack count, package feasibility, energy savings or speedup on future silicon.

### RTX reference to reproduce independently

Historical source in the parent project, `02_projects/llm_decode_261013/sm_tuning_study/vllm_step/README.md` and `results/replay.md`. These numbers are context only. The B200 agent does not need those files. Qwen2.5-1.5B-Instruct, BF16, vLLM 0.22.1, Torch 2.11.0+cu130, full decode CUDA Graphs, native grouped-query attention (GQA). The percentages are whole-step latency increases.

| RTX 5080 allocation | B1, 1K | B1, 4K | B8, 1K | B8, 4K |
|---|---:|---:|---:|---:|
| 84/84 (100%) | 4.775 ms | 4.922 ms | 5.739 ms | 6.570 ms |
| 48/84 (57.1%) | +0.64% | +2.86% | +3.23% | +4.88% |
| 40/84 (47.6%) | +2.10% | +4.18% | +7.72% | +12.76% |

The 48-SM B8/4K interval was +3.144% to +4.964%. At 40 SMs attention forward and reduction accounted for about 74% of added GPU kernel time in a separate trace. vLLM already shared KV heads. Removing explicit KV expansion helped an earlier eager implementation. It does not demonstrate an SM-specific tuning win. Discover what B200 actually runs.

## Order of work and rental policy

All primary jobs need **one allocated B200**. Use a single GPU with tensor parallelism 1. Extra visible devices are outside scope unless assigned. Never launch paid resources or change driver settings, clocks, permissions, power limits or partitioning. Respect the rental deadline, storage budget and site rules. Do not wait for counter access.

| Order | Deliver before expanding the matrix | GPUs |
|---|---|---:|
| P0 | Inventory, correctness, optimized baseline, actual restriction and profiler capability checks | 1 |
| P1 | Stock whole-step curves at B1 and B8, including an early larger model | 1 |
| P2 | Full versus reduced tuning, integration, blind confirmation and retained-SM frontier | 1 |
| P3 | Per-allocation compute and bandwidth ceilings, step breakdown and traffic | 1 |
| P4 | Bandwidth versus compute sensitivity and conditional break-even | 1 |
| P5 | Diagnose loss of memory request throughput and test a recovery | 1 |
| P6 | Workload limits, chunked prefill, long outputs, prefill/decode separation | 1 |
| P7 | Qualified energy comparisons, synthesis, reproducibility and handoff | 1 |
| Extension | Actual prefill/decode transfer or tensor parallel comparison only with separate authorization | 2+ |

Run **one complete comparison early**. After smoke, do B8/4096 at full, roughly 75% and 50%, then B1/4096. Get the same anchors on a 7B or larger model early. Start a focused P2 comparison and small P3 controls at the first meaningful slowdown before any large sweep. Collect telemetry and checkpoint from the start. Then finish each priority and all feasible extensions in order. Do not spend the rental on the small model, setup, tuning one projection or exhaustive profiling.

Estimate remaining time from pilot durations including load, compilation and graph capture. Reserve time for analysis and upload after each milestone. If interrupted, publish the strongest complete pairs and an explicit remaining queue. Resume only missing or invalid cells. Existing H100 manifests, old trace tasks and simulator builds are out of scope.

## P0 · Establish what this rental can measure

1. Check branch, worktree and prior B200 status. Give each acquisition a unique UTC ID. Create `b200/STATUS.md`, `b200/LIMITATIONS.md` and a machine-readable case manifest. Record the initial hypothesis, primary cases, correctness criteria, thresholds, search budget and planned comparisons **before** looking at timings.
2. Check allocation boundaries. Respect scheduler/container visibility and select only an assigned UUID. Capture the real device identity, exposed SM count, memory size, MIG/virtualization, topology, free space, utilization, competing processes, throttling and clocks. A partition gets its own label. If the GPU is shared, flag contention and repeat unstable pairs in a quiet window.
3. Inventory driver, toolkit, compiler targets, OS, Python, Torch/CUDA, vLLM, Triton, attention libraries, profiler versions, build flags and model cache. Use an isolated compatible environment if needed. Test an actual matmul and one generation. Pin the working environment and immutable model revisions. Avoid reinstalling a working stack. Read the existing [vLLM runner](../scripts/controlled_vllm_experiments.py), [ceiling runner](../scripts/measure_roofline_ceilings.py) and [energy checks](../scripts/software_decode_experiments.py) as examples. Audit their H100-specific assumptions before reuse.

Example discovery commands, after respecting the assigned visibility. Preserve successes and individual failures.

```bash
git status --short --branch
git rev-parse HEAD
nvidia-smi -L
nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,memory.free --format=csv
df -h .
nvcc --version
python -m pip show torch vllm triton cuda-python flashinfer-python
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_properties(0))'
ncu --version
ncu --query-metrics
nsys --version
```

### Separate counter permissions from timing and SM verification

Build a short CUDA streaming-read kernel with a checked output and a working set larger than L2. Run it normally first. Query supported metrics, then try **one actual capture** of a known launch. For example, adapt the executable and metric names below to the installed tools.

```bash
ncu --metrics dram__bytes_read.sum,dram__bytes_write.sum --launch-count 1 --csv ./probe
nsys profile --trace=cuda,nvtx --force-overwrite=false -o "$RUN/probe" ./probe
```

Target the read kernel explicitly if initialization launches other work. Verify the intended launch, device, numeric values and plausible byte count. A metrics list alone proves nothing. Test Systems tracing independently and inspect exported events. Disable expensive profiling during ordinary timing.

| Available evidence | Continue with | Claims to withhold |
|---|---|---|
| Nsight Compute (NCU) works | Bounded per-kernel counters, documented replay/cache policy, verify decode coverage | Whole-step bytes from partial samples |
| NCU denied, e.g. `ERR_NVGPUCTRPERM` | Save exact error once. Use CUDA events, synchronized wall time, NVTX and permitted Nsight Systems or Torch/CUPTI activity traces | Physical reads, cache hit rates, spills, stall counters or achieved DRAM utilization without another validated source |
| No CUDA tracing either | Use driver resource queries, SM-ID probes, instrumented operator boundaries, known-byte microbenchmarks, matched wall and GPU timings | Kernel coverage or attribution that cannot be verified |
| NVML/DCGM device telemetry available | Record units, sample cadence, idle traffic and isolation. Use only supported fields with documented meaning | Device-wide busy percentage as bytes/s, or device averages as per-kernel values |

For a tool/version mismatch try a supported installed alternative. For a permission denial, record the limitation, mark unavailable fields `NA` and proceed immediately. No privilege escalation, counter bypasses or repeated permission retries. Distinguish **measured physical HBM bytes**, **programmed useful bytes**, **logical tensor estimates** and **modeled values** in every output.

### Prove the SM limit on the actual execution path

Prefer CUDA Green Contexts. A [pinned H200 helper](https://github.com/yanggon-kim/26_memory_centric_gpu_h100/blob/52f3eb192bd58048d0f487d16c6ff297ce614b19/scripts/shoreline_green.py) illustrates resource queries. Build a B200 adapter here and test the installed CUDA APIs. Keep handles alive through graph and stream teardown.

1. Measure native unrestricted stock and a full-count restricted-path control. Query the device minimum and alignment. Record requested fraction, granted count, actual fraction and stream/context identity via driver queries such as `cuStreamGetDevResource` and `cuStreamGetGreenCtx`. Compare controls explicitly. Use the native full baseline for headline results.
2. Enter the selected context in the model worker, route its streams, warm up, compile and capture **separate graph entries for each allocation, configuration and shape**. Replay only matching entries. Verify model, KV updates, logits and sampling. Inspect side streams, child processes, default-stream escapes, graph fallbacks and actual graph replay counts. A wrapper around the caller alone is insufficient.
3. In a separate diagnostic build, run many resident blocks marking physical SM IDs with PTX `%smid`. Size the bitmap for the ID range, including gaps. Repeat to saturate and compare the reference stream set with markers **inside** graph entry and exit. Check representative interior operations and every auxiliary stream. Save raw ID sets. For eager, bracket the same worker streams. Remove probes for timing.
4. Where tracing works, correlate all launches over several checked steps to the proven streams/green contexts. Cross-check trace IDs with markers. Some profiler versions reported zero for graph contexts on RTX. A zero ID is inconclusive. Without traces, document equivalent routing evidence and its coverage. Entry/exit markers alone do not prove that all work stayed restricted.
5. Label each case `verified-whole-step`, `verified-model-only`, `partial` or `unverified`. Only the first qualifies for a whole-step reduced-SM claim. A requested count, occupancy cap, grid size or utilization percentage is insufficient. If optimized graph routing fails, try a worker-local capture fix and a separately verified supported alternative. Keep any valid **eager** curve under its own label. Continue full-GPU traffic, sensitivity and scheduling experiments. Log the blocker and next fix. Never substitute an eager result for a graph result.

## P1 · Measure the stock complete decoder

Use the fastest supported production vLLM decode path as the stock target, including CUDA Graphs where supported. Record default backend selection, graph mode, eager fallbacks, actual kernels and compile settings. Match engine settings across SM counts. Validate the controlled engine against a native serving run. If controlled synchronous execution differs from production defaults, publish both separately. Keep operator microbenchmarks diagnostic.

### Workload coverage

Use BF16 weights and KV, dense models and a single GPU first. Pin exact model IDs, revisions and tokenizers. Prefer public, accessible weights. Use available equivalents with a recorded reason if access, memory or framework support prevents a case. Do not silently shorten prompts, quantize or drop requests.

| Axis | First pass | Extend after paired anchors |
|---|---|---|
| Model | Qwen2.5-1.5B-Instruct for RTX continuity and Qwen2.5-7B-Instruct for scale | 14B and 32B, then a permitted 70B/72B if weights, KV and workspace fit. Add a supported MoE contrast if feasible |
| Concurrent sequences B | 1, 8 | 4, 16, 32, 64 and the highest sustainable point |
| Prompt length L | 1024, 4096 | 16384, 32768, 65536 within validated model limits including output |
| SMs retained | 100%, 75%, 50% | 87.5%, 62.5%, 37.5%, 25%, nearest valid point to RTX 57.1%, refine around each crossing |
| Precision | BF16 | Separate quality-checked FP8 study if supported and authorized, identify weights, activations and KV dtypes independently |

Deduplicate rounded counts and include actual retained percentages. Complete the four small-model B × L anchors and at least B1/B8 at 4K on a larger model. For scale, sweep B at 4K and L at B1/B8. Compare full, near-boundary and clearly slower allocations before filling intermediate counts. Track capacity, OOM and unsupported cases. Avoid an unbounded Cartesian product. Save the planned case list and statuses.

### One pure-decode trial

- Set seed 20261013. For the RTX bridge use token ID `(i + 3*j) % 10000` for position i and request j after validating the vocabulary. Use independent held-out prompts as a second corpus. Disable prefix caching, speculative decode and detokenization. Use greedy sampling, ignore EOS and hold scheduler, KV capacity, graphs and batching fixed per paired shape.
- Use a fresh batch each trial. Verify no cached prompt reuse and exactly one selected token for **every** request before timing. For the bridge, fit a single prefill iteration. For longer prompts, log any prefill chunks and exclude them from pure decode. If early requests start decoding before the barrier, isolate a synchronized cohort or classify the run as mixed.
- Advance two untimed decode ticks, then time 20 growing steps for the bridge (23 outputs total). Verify every step adds one token per live request, with no prefill, evictions, preemption, swaps or batch drift. Add a longer steady-state window and fixed-position operator replays to distinguish growth from noise.
- Include scheduling, all layers, attention, QKV/O, MLP, normalization, KV writes, LM head, logits and sampling. Synchronize around the **window**. Record wall ms/step, matched CUDA event ms/step with stream joins, actual aggregate output tokens/s and GPU gaps. For constant B, tokens/s = 1000 × B / wall ms per step. Report model-only or fixed-position measurements separately. Measure per-token latency distributions in separate lightly instrumented runs.
- Compare outputs with native full stock. Save generated IDs or verifiable hashes plus mismatch samples, per-request lengths, greedy agreement and a diagnostic logits comparison on identical prefixes. Predeclare numeric tolerances per precision. Check finite outputs, KV indexing and correctness at split boundaries. Report exact matches separately. If tokens diverge, investigate on teacher-forced histories and label separately. Exclude unresolved correctness failures from equivalence claims.

### Replication and decision rule

Warm up compilation and graph capture, then run at least three untimed trials per cell. For final comparisons use at least three independent engine starts, each with at least ten randomized paired blocks containing all compared variants at the same shape. Rebalance run order, monitor clocks and temperature, and bracket long blocks with full controls. A single-start pilot is provisional. Preserve raw trials, failed pairs and reasons for exclusions.

Estimate the ratio of medians on matched trials. Bootstrap paired blocks within resampled engine starts (10,000 draws, fixed seed, two-sided 95% interval). Keep all steps of a trial together. Report per-start spread and add independent starts near the boundary. Never count tokens as independent runs. If sparse or unstable, say so.

For each shape report the **smallest confirmed retained count** with the upper 95% slowdown bound ≤ 5%, plus 1%, 3% and 10% thresholds. Use unrounded values. If the interval straddles a threshold, mark inconclusive. Show the neighboring failure and all nonmonotonic points. Confirm selected boundaries on fresh data. State whether intervals are pointwise. For a joint claim over many cases use simultaneous intervals or limit claims to individual cases. Give the common passing allocation across a declared workload set only if actually tested.

## P2 · Find out whether tuning buys back SMs

**This is the main engineering task.** Implement and run a B200-specific search. Integrate winning changes into the complete decoder. A faster standalone GEMV or attention kernel cannot close this milestone.

| Symbol | Measurement at a fixed model, B, L and precision |
|---|---|
| S(F) | Stock unrestricted full GPU |
| S(s) | Stock under verified reduced count s |
| T(F) | Best validated full-GPU configuration including stock |
| X(s) | Full winner's configuration frozen and re-captured for s |
| T(s) | Independently tuned at s, including stock and the transferred winner |

Disable silent re-autotuning in X where possible. Log chosen algorithms, tile shapes and dispatches. If a backend forces changes, label the transfer adaptive and withhold a strict frozen comparison. Optionally run the reduced winner at full count as a reverse control.

1. Compare matched full and reduced traces. Rank operators by extra **absolute time** and share of the step. Inspect real Q/K/V shapes, head mapping, KV page layout, dtype, number of splits, grid/block shape, reductions and temporary data. Check for native GQA before proposing a KV change.
2. Start with the largest recoverable loss. Try supported attention backends (e.g. FlashAttention or FlashInfer), split-KV count and reduction strategy, grouping query heads per KV head, tile and page geometry, persistent work distribution and load balance. Verify useful work and workspace across short and long contexts.
3. For QKV, output, gate/up, down and LM head, compare GEMV, small-M GEMM and library algorithms. Tune split-K, tile size, warps, pipeline stages, CTA count per SM and wave tails. Explore fusion of RMSNorm, residuals, RoPE or KV writes if traces justify it. Try supported Blackwell-specific data movement, warp specialization and tensor-core paths where applicable.
4. Go beyond runtime flags when the stock path loses performance. Implement at least one targeted kernel or dispatch/scheduling change against the measured bottleneck using a suitable backend such as Triton, CUDA, CUTLASS or cuBLASLt. Validate it in isolation, then insert it into the same engine. Preserve patches, build commands and fallback counts. If integration is blocked, publish the isolated result and exact blocker. Keep working on the next feasible candidate.
5. Give full and reduced the same candidate families and search budget. Start with a small screen, promote the top candidates, then lock choices **before** fresh measurements. Record rejected configurations, errors, workspace and compile time. Check held-out prompts, neighboring shapes and a larger model. Report one-change-at-a-time ablations and interactions for the winning combination.

Report the following ratios with paired intervals, raw ms, tokens/s, s/F and percentage retained. Lower times are better.

| Quantity | Formula | Interpretation |
|---|---|---|
| Stock penalty | S(s) / S(F) − 1 | Cost of restriction before manual tuning |
| Practical replacement | T(s) / S(F) − 1 | Can tuned reduced match today's stock? |
| **Primary fair penalty** | **T(s) / T(F) − 1** | How much optimized full performance survives? |
| SM-specific retuning gain | 1 − T(s) / X(s) | Benefit beyond transferring the full winner |
| Gain over reduced stock | 1 − T(s) / S(s) | Total software benefit at s |
| Full tuning gain | 1 − T(F) / S(F) | Generic optimization opportunity |

Compare the qualifying stock and tuned frontiers. If reduced passes only against S(F), report exactly that. If stock already passes and retuning adds nothing, the finding is headroom. If X(s) matches T(s), a special reduced-SM kernel is unnecessary for that case. Do not tune the baseline into a disadvantage.

## P3 · Rebuild the roofline at each allocation

Run the same verified SM controls as the decoder. At every reported count measure sustained BF16 dense GEMM throughput, shape-matched projection throughput, large read-only streaming and copy bandwidth with checked outputs. Include an L2-resident control and rotating buffers well beyond L2. Sweep enough blocks and independent loads to find saturation. Record useful read and write bytes separately, repetitions, working set and spread. Recalibrate for other precisions.

Profile representative full, boundary and failing cases, stock and tuned. Split attention forward/reduction, projections, MLP, normalization, LM head, sampling and idle gaps. Track kernel counts, CUDA time, host gaps, overlap and uncovered work. Use the union of concurrent GPU intervals for busy time. Summed kernel durations can exceed wall time. Instrumented durations and normal timings must remain distinct.

When permitted, collect DRAM reads and writes, L2 traffic, tensor/scalar activity, load/store throughput, occupancy, registers, shared memory, local traffic/spills and memory dependency stalls. Query actual supported metrics. Keep launch selection, replay count, cache policy, NVTX boundaries and mapping to layer and step. Check that profiling preserved the allocation. Never multiply a sampled layer into a measured full-step total.

For each dense projection estimate work as `2 × B × in × out` FLOPs. For one decode attention layer estimate QK plus AV as `4 × B × query_heads × L × head_dim`. Include separate terms for omitted work. Count active weight bytes once per distinct tensor per step and logical past KV reads as `2 × B × kv_heads × L × head_dim × bytes_per_element` per layer. Add KV writes, scales, activations and temporaries explicitly. Use actual lengths, active experts and sliding windows where relevant. These are algorithmic references. Cache residency may reduce physical reads. Excess traffic alone cannot identify repeated addresses.

- With complete matching counters, compute `I = FLOPs / (HBM read + write bytes)`, `P = FLOPs / time`, `BW = bytes / time`. For each s, compare P with `min(C_s, BW_s × I)` using the matching precision, operation and traffic convention for the empirical ceilings. Report the ridge `C_s / BW_s`, achieved fraction and uncertainty. Show kernel points separately from a whole-step diagnostic proxy. A dense tensor-core roof is not a scalar softmax roof.
- Without counters, plot a clearly labeled **useful-byte proxy** using calibrated useful-byte streams and logical bytes. Include `logical bytes / step time` and its assumptions. Leave achieved physical HBM utilization, physical arithmetic intensity and read amplification unavailable.
- For overlap, where matched service estimates exist, let `c = work / C_s`, `m = bytes / BW_s`. Show ideal overlapped and serialized references `max(c,m)` and `c+m`. They are service-time models. A timeline or these estimates alone cannot uniquely split actual compute-only, memory-only and overlapping cycles.

## P4 · Test whether more delivered bandwidth could help

At full, near-boundary and failing counts, hold model, bytes, B, L, precision and selected implementation fixed. Measure bandwidth and compute sensitivity separately. SM reduction itself changes both. No clock changes are authorized by this assignment. If the site provides approved independent operating points, compare those, recording effective clocks and recalibrating both ceilings at each point.

Otherwise, on an exclusive allocation where permitted, use controlled **within-job** interference as a sensitivity test.

1. Keep the victim allocation constant and place a helper on a separately verified disjoint SM subset. Use identical reserved resources in the idle control. If disjoint isolation is unavailable, label the result confounded or skip. Never generate interference against other users.
2. Compare idle, low and moderate streaming traffic with a register-heavy compute helper and a cache-resident control. Include solo runs of each. Check overlap, power, clocks, L2 effects and thermal drift. A disjoint compute helper controls for shared power effects. It does not directly lower the victim's arithmetic ceiling.
3. Re-measure victim streaming throughput and compute ceilings at each load. Report `E_BW = −Δln(step time) / Δln(delivered bandwidth ceiling)` when compute is stable. Analogously estimate `E_C` only when compute changes independently at stable bandwidth. Use paired uncertainty, multiple levels and the independent calibration, never bytes divided by the same decoder time as the explanatory variable. Report unidentifiable effects as NA.

Slowdown under contention is evidence of sensitivity in that range. Extrapolation above installed bandwidth remains conditional. For each measured fair latency ratio `r = T(s)/T(F)`, sweep hypothetical **delivered** bandwidth multipliers 1.10, 1.25, 1.50 and 2.00 and scalable time fractions f from 0 to 1.

```text
projected time / full tuned time = r × [(1 − f) + f / ρ]
projected speedup over full tuned = 1 / projected ratio
minimum f to break even for ρ > 1 = max(0, (1 − 1/r) / (1 − 1/ρ))
```

If the minimum exceeds 1, that scenario cannot recover the penalty. Propagate the interval on r. Mark f as assumed unless independently supported. Never substitute SM idleness, attention share or peak HBM bandwidth for f. Explain bandwidth delivery, fixed overhead, overlap and bottleneck shifts. No observed SM fraction converts directly into extra HBM stacks.

## P5 · Explain the first failure

At matched passing and failing allocations, compare fixed useful-byte streams with different request patterns. Sweep independent loads per thread, vector width, resident blocks/warps, unroll and pipeline depth. Contrast coalesced reads, KV-page gathers and dependent pointer chains. Hold address set, useful bytes and arithmetic fixed where possible. Verify outputs and inspect generated code to prevent optimized-away loads. Report useful GB/s, bytes/SM/s, latency, grid waves, registers, occupancy and any available stall/spill evidence.

Test a targeted recovery in the actual decoder, e.g. redistribute KV splits, pipeline more independent loads or reduce reduction traffic. Compare equal work before and after at both counts.

| Observation | Candidate explanation and discriminating check |
|---|---|
| Streaming and decoder both lose rate with fewer SMs | Insufficient parallel requests. Test whether more independent loads restore both |
| Streaming holds, decoder worsens at similar measured bytes | Inspect irregularity, wave tails, attention reductions, barriers and launch gaps |
| Physical bytes rise | Check workspace, KV duplication, spills and cache effects before attributing a rate loss |
| GPU time increases while wall time barely changes | CPU/scheduler masking. Recheck graph execution and serving throughput |

Report competing explanations. A recovery with extra concurrency supports preserving request generation. It cannot isolate address generation, queue capacity or return paths as individual circuits.

## P6 · Locate the workload boundary

Use the same model and full/near-boundary/failing counts. Start with a larger dense model. Repeat representative wins and losses on a second scale.

- **Pure prefill, pure decode and long outputs.** Compare 1K, 4K, 16K and 32K prompts, extending to 64K if supported. Pair short outputs (128) and long outputs (1024 and 4096), including 1K in/4K out. Hold prompts, arrival traces, generated lengths and request population constant across policies. Separate growing-context effects from B changes. Report prompt/output ratio, KV capacity, preemptions, OOMs and performance by context bin.
- **Chunked prefill.** Compare off, on with engine defaults and several feasible budgets such as 256, 512, 1024 and 2048 tokens. Verify actual chunk sizes and iteration composition. When off is unsupported, label the closest verified whole-prefill control. Measure isolated prompt overhead relative to whole prefill, then mixed serving at low, near-saturation and overloaded offered rates determined by a pilot. Include bursty arrivals. Keep absolute offered load fixed for comparisons and report achieved load and queue growth.
- **Serving metrics.** Classify every iteration as prefill-only, mixed, decode-only or idle. Report counts, elapsed and GPU busy shares, linear versus attention time, decode attention where identifiable, tokens/s, TTFT (time to first token), inter-token latency and per-request time per output token at p50/p95/p99 with sample counts. Predeclare latency targets and report goodput meeting both. Avoid tail claims with insufficient samples. Do not assign a fused mixed kernel to a request class without evidence.
- **Prefill/decode disaggregation.** On one GPU measure full-resource prefill and reduced-resource decode separately. Include a KV byte and transfer-time sensitivity model with explicit link-rate, serialization and overlap assumptions. Compare with the best colocated schedule at equal workload. Label this a phase-isolation proxy. Only with separately authorized devices run real KV transfer, verify outputs and measure link throughput, queueing, overlap, TTFT and goodput against an equal-device colocated control. Separate tensor-parallel communication from phase transfer.
- **Generality.** Check larger models, high batching, alternate precision and MoE where eligible. For MoE log active experts, routing imbalance and active bytes. Explicitly show workloads where prefill or compute demand erases the saving.

## P7 · Energy and final evidence

Start sensor checks at P0. For matched full and reduced winners, collect at least three independent, long, uninterrupted pure-decode windows. Start with 1024 generated steps and extend to 2048 or more when necessary for ≥5 seconds. Keep token positions comparable. Sample board power at approximately 20 ms, save actual timestamps, cumulative energy, idle diagnostics, clocks, temperature and throttle reasons.

Compute gross board J/output token using cumulative delta and separately integrate bracketed power with interpolated boundaries and trapezoids. Follow the [existing sensor checks](../scripts/software_decode_experiments.py). Require positive counter delta, at least five observed counter updates, adequate power cadence and coverage, and relative difference ≤10% of counter energy. Report primary energy as NA on failure and preserve both raw estimates. No hidden idle subtraction. Report tokens/J and latency together. Board sensors cannot establish component energy or manufacturing cost.

### Deliverables and restart contract

Keep the campaign under this directory. Create the following as work proceeds.

```text
b200/
  STATUS.md                       # current branch, last validated run, next commands
  LIMITATIONS.md                  # blockers, affected cells, workarounds, residual uncertainty
  scripts/  tests/  configs/      # runners, kernel sources/patches, validation, locked choices
  runs/<UTC-id>/                  # environment, commands, manifest, trials, logs, checksums
  analysis/                       # regenerators, tidy CSV/JSON, plots, report.md
```

1. Each case needs an ID, parent attempt, code commit and patch hash, device and software manifest, model revision, precision, path, B/L/output, actual SM count and proof, tuning configuration, acquisition/block, metrics with units and evidence class, correctness, status and reason. Use `planned`, `running`, `complete`, `failed`, `blocked` or `skipped-budget`. Preserve partial evidence. Never silently replace failed runs.
2. Write executable commands for environment setup, smoke, sweep, tuning, profiling, analysis, validation and resume. Test the barrier, token counts, SM proof, counter-denied fallback, paired statistics, threshold rounding, energy gates and manifest completeness. Check that plots regenerate from committed inputs. Keep bulky traces outside Git with sizes, checksums and authorized storage locations. Retain small exports needed to audit conclusions. Never commit weights, secrets, access tokens or private prompts.
3. Publish a table per workload with all counts, percentages, raw times, intervals, throughput, pass/fail, correctness, backend, energy and evidence quality. Plot stock/frozen/tuned curves, B × L frontiers, per-allocation rooflines, compute versus bandwidth demand, request-rate recovery, sensitivity and break-even, and scheduling limits. Mark missing counter panels unavailable or replace with clearly labeled proxies. Show negative results and confidence limits.
4. In `analysis/report.md` answer the five motivation questions first. State the largest **verified** cut by workload, incremental tuning benefit, failure mechanism and strength of bandwidth evidence. Include the strongest counterexample and what remains unknown. Separate measurements, analytical estimates and hypothetical hardware scenarios. Link every claim to case IDs and regeneration commands.
5. Checkpoint after P0, first complete pairs, each priority and before shutdown. Update both status files, validate staged paths, commit small reproducible increments and push to `origin/codex/b200-decode-motivation`. Verify the remote hash. Never force-push or discard concurrent work. If publication is blocked, preserve a local commit, log the exact failure and give recovery instructions. Leave a copyable next command for every unfinished priority.

The assignment ends with validated evidence or explicit, documented constraints for every planned job. A failed hypothesis is a completed scientific result. An unverified SM restriction is an open measurement.
