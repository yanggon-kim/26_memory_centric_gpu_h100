# Independent kernel review

## Executive assessment

**Your highest-value opportunity is attention at B32. Your best projection opportunity for lowering the SM requirement is gate/up at B8, followed by down.** I would keep the existing cuBLASLt QKV and O choices for 7B at 72–148 SMs while investigating the other kernels.

The distinction between improving absolute decode speed and reducing the required SM count is particularly important here. Several seemingly inefficient kernels are already almost completely insensitive to SM count.

I use the following labels throughout:

- **Measured** — reported in your supplied results.
- **Derived** — arithmetic or consequences of your supplied code.
- **Inferred** — my interpretation of those results.
- **Estimated** — an unmeasured performance hypothesis.
- **CUDA** — standard CUDA programming or PTX semantics used in the analysis and proposed implementation. I have not independently consulted documentation, compiled code, or run experiments, in accordance with your instructions.

---

## 1. What actually needs improving?

Let \(T_f=T(148)\), and let \(G_s\) be the time saved by a new set of kernels at SM count \(s\), including all reductions and auxiliary kernels.

The new acceptance condition is

\[
T_s-G_s \leq 1.05(T_f-G_f).
\]

Equivalently, the quantity that matters is

\[
\boxed{G_s-1.05G_f \geq T_s-1.05T_f.}
\]

I would use the left-hand side as the primary optimization score throughout the project.

### Current distance from the objective

**Derived from your uninstrumented step timings.** Positive numbers indicate the additional improvement required. Negative numbers indicate remaining margin.

| Batch | Full GPU | 5% cutoff | 112 SMs | 88 SMs | 72 SMs |
|---|---:|---:|---:|---:|---:|
| B8 | 3334 µs | 3500.7 µs | — | −38.7 µs | **+49.3 µs** |
| B32 | 4215 µs | 4425.75 µs | **+198.25 µs** | **+175.25 µs** | **+225.25 µs** |
| B64 | 5503 µs | 5778.15 µs | −19.15 µs | −13.15 µs | **+424.85 µs** |

Expressing the deficits per transformer layer makes the target much easier to reason about.

| Configuration | Required differential saving per layer |
|---|---:|
| B8, 72 SMs | **1.76 µs** |
| B32, 112 SMs | **7.08 µs** |
| B32, 88 SMs | **6.26 µs** |
| B32, 72 SMs | **8.04 µs** |
| B64, 72 SMs | **15.17 µs** |

These figures already suggest three different problems.

- **B8 at 72 SMs appears quite achievable.** A modest improvement in one large projection could suffice.
- **B32 is primarily an attention problem**, according to the trace.
- **B64 at 72 SMs is substantially harder.** I would obtain the missing component breakdown before committing substantial custom-kernel engineering to it.

The smallest passing SM count is not established by the supplied measurements. Among the listed uninstrumented results, 88 passes B8 and B64, while the listed reduced configurations all fail B32.

### The B32 trace is especially informative

Using the tuned rows of your trace:

| Component, µs/layer | T148 | T112 | T88 | 112 penalty | 88 penalty |
|---|---:|---:|---:|---:|---:|
| QKV | 8.64 | 8.68 | 8.64 | 0.04 | 0.00 |
| O | 7.57 | 7.54 | 7.57 | −0.04 | 0.00 |
| Gate/up | 41.43 | 42.54 | 44.75 | 1.11 | 3.32 |
| Down including reduction | 27.46 | 27.75 | 29.04 | 0.29 | 1.57 |
| Attention | 44.18 | 57.96 | 55.07 | **13.79** | **10.89** |
| Norm/activation/RoPE | 11.57 | 11.71 | 11.93 | 0.14 | 0.36 |
| LM head, amortized | 5.71 | 5.75 | 6.00 | 0.04 | 0.29 |

**Derived:** At 112 SMs, recovering approximately 51% of the measured attention penalty would close the uninstrumented deficit, assuming no full-GPU improvement and comparable timing changes in the two measurement environments.

At 88 SMs, the corresponding fraction is approximately 57%.

That is a strong reason to prioritize attention.

---

# 2. Review of the existing kernel choices

## 2.1 QKV

**Verdict: Very good at 72–148 SMs for 7B. Investigate 56 SMs separately.**

The relevant shapes are:

| Model | Input | Output | BF16 weight bytes |
|---|---:|---:|---:|
| 1.5B | 1536 | 2048 | 6.29 MB |
| 7B | 3584 | 4608 | 33.03 MB |
| 14B/32B | 5120 | 7168 | 73.40 MB |

For 7B B8, the winning Lt algorithm takes:

- 8.03 µs at 148 SMs.
- 7.96 µs at 112 SMs.
- 7.97 µs at 72 SMs.
- 10.41 µs at 56 SMs.

This is an excellent scaling result for your objective.

The useful bandwidth of 3.9 TB/s looks disappointing beside 7.3 TB/s. However, a kernel that saves 2 µs at both 148 and 72 SMs actually makes your 5% criterion about 0.1 µs/layer harder to satisfy.

**Inferred:** The abrupt transition below 72 SMs, combined with the output dimension \(4608=72\times64\), is consistent with an output-tile scheduling boundary. The exact CTA tile cannot be established from the algorithm ID alone.

The B32 results reinforce this interpretation. Stock has a pronounced scheduling cliff, while the selected Lt configuration largely eliminates it.

### What I would change

- Keep the existing 7B choices at 72–148.
- Search specifically for smaller output tiles and alternative split-K strategies at 56.
- Investigate the bias epilogue restriction. QKV is excluded from your skinny screen, so its candidate pool is narrower.
- Test 32B independently, where the performance transition occurs at a different SM count.

The 1.5B QKV result of approximately 1.38 TB/s is also almost perfectly flat across SM counts. That is an absolute-latency opportunity with little demonstrated leverage on the SM objective.

---

## 2.2 O projection

**Verdict: Keep Lt for B8 and B32. Prefer the validated skinny winner at B1.**

For 7B B8, the best Lt time is approximately 7.1 µs everywhere from 56 to 148 SMs.

The useful-bandwidth trace is remarkably stable:

\[
3.27,\;3.29,\;3.28,\;3.28,\;3.22\ \text{TB/s}
\]

for 148, 112, 96, 72 and 56 SMs.

Your selected kernel already has the desired scaling behavior.

The output dimension is \(3584=56\times64\), so the absence of a substantial transition above 56 SMs is consistent with the QKV observation.

At B1, skinny is clearly useful:

| SMs | Lt | Skinny |
|---|---:|---:|
| 148 | 7.00 | 5.24 |
| 72 | 7.20 | 5.63 |
| 56 | 7.18 | 6.30 |

The skinny advantage shrinks as SMs are removed. Consequently, selecting it improves absolute speed while potentially making the relative SM requirement harder.

For 32B B8, O increases from 11.10 to 12.93 µs between 148 and 72 SMs. That is worth investigating separately.

**I would not spend the first custom-kernel budget on 7B O.**

---

## 2.3 Gate/up

**Verdict: Strong existing implementation, but the most attractive projection to retune.**

This projection has approximately 271.58 MB of BF16 weights per 7B layer.

From the useful-bandwidth table:

\[
t_{148}=\frac{271.58}{6.63}=40.96\ \mu s
\]

\[
t_{72}=\frac{271.58}{6.04}=44.96\ \mu s.
\]

The measured differential is approximately **4.0 µs/layer**, or **112 µs per decode step**.

Recovering 45% of that differential would achieve the B8 72-SM objective, assuming little corresponding full-GPU gain.

The isolated results tell essentially the same story:

- 41.83 µs at 148.
- 43.71 µs at 88.
- 46.07 µs at 72.

**Inferred:** The large weight matrix provides plenty of independent output work. The main problem is likely sustaining efficient memory requests and keeping the selected tensor-core pipeline supplied as SM count decreases. Tile selection, register pressure, pipeline depth, CTA residency and scheduling all deserve investigation.

Your P5 benchmarks are particularly relevant to this projection. Losing effective memory-level parallelism can plausibly explain a substantial fraction of its slowdown.

The existing frag implementation is far behind:

\[
94.85/46.07=2.06\times
\]

at 72 SMs.

I would expand the Lt search before developing a replacement GEMM.

---

## 2.4 Down projection

**Verdict: Good incumbent, with credible opportunities in split-K selection and reduction overhead.**

The 7B down projection reads 135.79 MB of weights. Its long K dimension, 18,944, makes split-K especially attractive.

The isolated winner already changes considerably with SM count:

| SMs | Lt time | Selected split-K field |
|---|---:|---:|
| 148 | 24.41 µs | 4 |
| 112 | 24.51 µs | 4 |
| 96 | 25.43 µs | 5 |
| 88 | 25.74 µs | 3 |
| 72 | 26.64 µs | 5 |
| 56 | 27.28 µs | 4 |

The B8 trace implies:

\[
135.79/4.86-135.79/5.26=2.13\ \mu s/layer
\]

of reduced-SM penalty.

The B32 trace also exposes a separate reduction costing approximately 3.36–3.57 µs/layer.

That is enough overhead to justify an explicit search over reduction schemes, workspace sizes and split factors.

However, removing the entire reduction at every SM count would not necessarily reduce the required SM allocation. The important question is whether a different split/reduction combination improves the constrained configurations more.

At B1 the opportunity is larger. The useful bandwidth falls from 6.59 to 5.36 TB/s between 148 and 72 SMs, approximately 4.73 µs/layer.

---

## 2.5 LM head

**Verdict: Close to the best useful result for B8. Low priority for custom implementation.**

For 7B, the matrix is approximately 1.09 GB. The B8 isolated times are 156.23 µs at full GPU and 164.15 µs at 72 SMs.

The entire differential is only

\[
(164.15-156.23)/28=0.28\ \mu s/layer.
\]

Even complete recovery would supply a small fraction of the B8 deficit.

The B1 skinny result is attractive, subject to improved correctness testing. It also shows why useful TB/s cannot be interpreted as physical HBM throughput: the reported B1 rate exceeds the selected streaming benchmark.

At B32, the isolated differential rises to approximately 19 µs per step, still only 0.68 µs/layer.

I would retain LM-head autotuning as part of the existing process, with little additional engineering.

---

## 2.6 Attention

**Verdict: The principal unresolved kernel. The B32 search is incomplete, and the existing split/reduction heuristic is particularly questionable under Green Contexts.**

For 7B, the logical KV bytes per layer are:

\[
D=2_{\mathrm{K,V}}\times B\times4096\times4\times128\times2.
\]

| Batch | KV bytes/layer | Ideal streaming time at 7.3 TB/s |
|---|---:|---:|
| B1 | 8.39 MB | 1.15 µs |
| B8 | 67.11 MB | 9.19 µs |
| B32 | 268.44 MB | 36.77 µs |
| B64 | 536.87 MB | 73.54 µs |

At B32, the tuned attention trace implies:

| SMs | Attention time/layer | Useful bandwidth |
|---|---:|---:|
| 148 | 44.18 µs | 6.08 TB/s |
| 112 | 57.96 µs | 4.63 TB/s |
| 88 | 55.07 µs | 4.87 TB/s |

Full-GPU attention is already relatively efficient. This is favorable for your objective because the constrained GPU has more room to improve.

### Your original search missed an important region

Under the simplified split formula in the question:

| Model/batch | Base CTAs | Target 222 | Target 256 | Target 384 | Target 512 |
|---|---:|---:|---:|---:|---:|
| 7B B8 | 32 | 6 | 8 | 12 | 16 |
| 7B B32 | 128 | 1 | 2 | 3 | 4 |
| 7B B64 | 256 | 1 | 1 | 1 | 2 |
| 14B/32B B8 | 64 | 3 | 4 | 6 | 8 |
| 14B/32B B32 | 256 | 1 | 1 | 1 | 2 |

The obvious implication is that your B32 and B64 searches have barely exercised split KV.

There is an important complication. Your actual FlashInfer excerpt contains additional restrictions:

- A tuned maximum split count.
- A minimum number of mainloop tiles.
- A 4096-token minimum per raised split in wave-fill mode.
- CGA occupancy checks and separate kernel selection.
- Global reduction scratch and counter constraints.
- A change to persistent scheduling for one split.

At a 4096-token window, the stated wave-fill condition prevents raising the split count above one through that particular increase path.

Increasing `sm_target` could still increase the ordinary one-wave split calculation, subject to the other caps. **Log the selected kernel and final split count. The requested target alone is insufficient evidence that the intended experiment ran.**

### Why two splits are particularly promising at 88 SMs

Assuming one resident attention CTA per SM, uniform CTA duration and ignoring reduction cost, define the slot utilization

\[
F(S,s)=\frac{128S}{s\lceil128S/s\rceil}.
\]

| Splits | 148 SMs | 112 SMs | 88 SMs | 72 SMs |
|---:|---:|---:|---:|---:|
| 1 | 86.5% | 57.1% | 72.7% | 88.9% |
| 2 | 86.5% | 76.2% | **97.0%** | 88.9% |
| 3 | 86.5% | 85.7% | 87.3% | 88.9% |
| 4 | 86.5% | 91.4% | **97.0%** | 88.9% |
| 5 | 86.5% | 95.2% | 90.9% | **98.8%** |
| 7 | 86.5% | **100%** | 92.6% | 95.7% |

**Inferred:** Two splits at 88 SMs are the most compelling first experiment. At 112 SMs, test several higher values if the kernels support them efficiently. At 72 SMs, one to four splits have the same idealized slot utilization, so an improvement would need to come from another source.

This simple model also explains why fewer SMs might sometimes run attention faster.

It does not establish actual CTA residency or predict runtime.

---

## 2.7 Norm, activation, RoPE and KV write

**Verdict: Optimality unknown. Low priority for the SM objective, meaningful for absolute latency.**

At B32:

| Component | T148 | T112 | T88 |
|---|---:|---:|---:|
| Norm/activation/RoPE | 324 µs | 328 µs | 334 µs |
| KV write | 79 µs | 75 µs | 75 µs |

The combined difference between 148 and 88 SMs is only 6 µs per step.

These kernels are plausible candidates for fusion:

- Residual addition and RMSNorm.
- Bias and RoPE.
- RoPE and paged-KV writes.
- Gate activation and multiplication.

Their current implementation details were not supplied, so I cannot establish which fusions are already present.

**Inferred:** Their approximate SM independence suggests small-grid latency, synchronization and intermediate traffic are important. Fusion could improve every configuration while having little useful impact on the relative threshold.

---

# 3. Ranked experiments

All gains below are **estimates**, expressed per 7B transformer layer, except where the LM head or whole step is explicitly identified. They are conditional engineering targets, not measured predictions. Several candidates address the same penalty and their gains cannot be added indiscriminately.

| Rank | Candidate | Estimated constrained-SM gain | Estimated full-GPU gain | Effort | Correctness risk |
|---:|---|---:|---:|---|---|
| 1 | Explicit attention split sweep | 6–11 µs | 0–3 µs | Low–medium | Medium |
| 2 | Expand Lt gate/up configurations | 1.5–3.2 µs | 0–1 µs | Low–medium | Low |
| 3 | Explicit Lt down split-K/reduction sweep | 0.8–2.0 µs | 0–0.8 µs | Low–medium | Low–medium |
| 4 | Independently select attention reduction mode | 0.8–2.5 µs at B8 | 0–1 µs | Medium | Medium–high |
| 5 | Expand valid B1 skinny configurations | 1–3 µs on down | 0–1.5 µs | Low | Medium |
| 6 | Custom two-resident-CTA-capable GQA attention | 4–10 µs at B32 | 0–2 µs | High | High |
| 7 | Smaller-tile QKV at 56 SMs | 1–2 µs | 0–0.4 µs | Medium | Low–medium |
| 8 | Fuse RoPE and paged KV write | 0.8–2 µs | 0.8–2 µs | Medium | Medium |

## 1. Explicit attention split sweep

**Target:** 7B B32, followed by B64 and 14B/32B B32. Test every SM count, including 148.

Add a debug or autotuning override for the final number of KV splits. Apply it during kernel selection, with normal workspace and compatibility validation.

Test:

- B32: \(S=1,2,3,4,5,6,7,8,9,12,16\).
- B64: \(S=1,2,3,4,5,6,8\).
- Prioritize 88/S2, 112/S3–5 and 72/S5.
- If only the SM target is available, use \(128S\) for 7B B32 and \(256S\) for 7B B64, verifying the actual result.

Record the final CTA grid, cluster dimensions, selected kernel, reduction kernel, workspace and effective KV tiles per CTA.

**Estimated arithmetic:** Suppose constrained attention reaches 5.5 TB/s.

\[
268.44/5.5=48.81\ \mu s.
\]

Then:

- 112 SMs saves \(57.96-48.81=9.15\) µs/layer.
- 88 SMs saves \(55.07-48.81=6.26\) µs/layer.

That almost exactly closes the 88-SM deficit if full-GPU attention does not improve. A 2 µs/layer full-GPU improvement would consume another 2.1 µs/layer of the gain.

**Important safety constraint:** At B64, the 256 base CTAs exceed twice the physical SM count at 112, 88 and 72. Your excerpt explicitly mentions a restriction involving the separate reduction implementation. Audit that implementation and its allocation assumptions before overriding selection. Simply advertising 512 SMs to a component with physical-residency assumptions could be incorrect.

**Falsifier:** After verifying that the intended splits actually executed, reject the split hypothesis as a sufficient solution if no supported combination produces at least 7.08 µs/layer differential saving at 112 or 6.26 µs/layer at 88. A smaller gain may still be worth retaining.

---

## 2. Expand cuBLASLt gate/up configurations

**Target:** 7B B8/B32 at 72–96 SMs, 1.5B B8 at 56–72, and 32B B8 at 56–88.

There is an immediate problem with the current enumeration procedure. It deduplicates candidates using nine algorithm attributes, excluding the descriptor's SM target.

Consequently, the first target that produces an algorithm determines the descriptor retained for every later use of that configuration.

I would first change the candidate identity to include the target and compare results. Then expand the search with:

- SM targets around the actual count and its scheduling boundaries, including 48, 56, 64, 68, 72, 76, 80, 84, 88, 92, 96, 104, 112, 128 and 148.
- More heuristic results per target.
- Explicit enumeration of supported tile, stage, custom-option and cluster configurations.
- Multiple supported workspace limits.
- Validation through the Lt algorithm-check interface.

Start from the algorithm families already winning for gate/up, especially the configurations represented by tile IDs 393, 448, 451 and 10 in your screen.

**Estimated arithmetic:** Raising the 72-SM rate from 6.04 to 6.40 TB/s saves

\[
271.58(1/6.04-1/6.40)=2.53\ \mu s/layer.
\]

Even with a 0.5 µs/layer full-GPU gain, that yields approximately

\[
28(2.53-1.05\times0.5)=56.1\ \mu s
\]

of objective improvement. That would close the B8 deficit.

**Falsifier:** Run a held-out full-graph comparison. Reject the candidate as a standalone B8 solution if its differential gain is below 1.76 µs/layer. If the expanded enumeration cannot improve 72-SM gate/up by even 1 µs/layer, I would deprioritize further Lt parameter searching.

---

## 3. Explicit down split-K and reduction search

**Target:** 7B B8/B32 at 72, 88 and 96 SMs. Extend to 32B after establishing the method.

Use the existing Lt candidates as seeds and explicitly test supported:

- Split-K factors 1 through 12, plus 16.
- Reduction schemes.
- Tile configurations.
- Workspace sizes, including 64 and 128 MiB where supported.

Measure the entire operation including reduction.

The nonmonotonic winning split factors suggest that relatively small changes in grid shape or reduction overhead matter.

**Estimated arithmetic:** Improving 72-SM down from 4.86 to 5.15 TB/s yields

\[
135.79(1/4.86-1/5.15)=1.57\ \mu s/layer.
\]

At B32 and 88 SMs, simply recovering the measured differential would save 1.57 µs/layer.

**Correctness risk:** Split-K reduction order changes floating-point rounding. Validate against the full reference, particularly on long-K cancellation-heavy inputs.

**Falsifier:** Reject further work if the best validated configuration saves less than 0.5 µs/layer differentially at both 72/B8 and 88/B32, with the separate reduction included.

---

## 4. Separate attention split selection from reduction selection

**Target:** 7B B8 at 56–96 SMs and B32 where supported.

At B8, the selected target values imply approximately:

| SMs | Selected target | Nominal splits |
|---|---:|---:|
| 148 | 112 | 3 |
| 112 | 112 | 3 |
| 96 | 112 | 3 |
| 88 | 72 | 2 |
| 72 | 72 | 2 |
| 56 | 56 | 1 |

The nominal choices track a cluster-residency boundary remarkably closely.

I would expose separate controls for:

1. Number of splits.
2. Global-memory versus cluster reduction, where both are supported.
3. KV mainloop tile selection, where the inventory permits it.

At B8 test S2–S10, starting with S2–S5. Compare the same split count with each legal reduction implementation.

The excerpt's one-wave CGA restriction is worth auditing. A cluster-local reduction conceptually needs its own cluster resident. Whether this particular implementation also requires every cluster to fit simultaneously is a separate implementation question. Inspect synchronization and launch requirements before relaxing that guard.

**Estimated arithmetic:** Recovering a useful rate of 4.10 TB/s at 72 SMs gives

\[
67.11(1/3.65-1/4.10)=2.02\ \mu s/layer.
\]

At 56 SMs, even reaching 3.5 TB/s would save

\[
67.11(1/2.77-1/3.5)=5.05\ \mu s/layer.
\]

**Falsifier:** If the same-split comparisons show no meaningful benefit from reduction selection and the best legal configuration saves less than 0.5 µs/layer differentially at 72, stop pursuing this branch.

---

## 5. Expand the valid B1 skinny search

**Target:** B1 down and gate/up, especially 7B at 56–88 SMs.

The supplied screen frequently reports 15 bad candidates. There are 18 skinny configurations attempted per applicable shape.

First separate unsupported configurations, numerical failures and launch failures. Then test:

- 64, 128 and 256 threads, where supported.
- Vector widths 4 and 8.
- Additional K unrolling.
- Explicit tail handling for K dimensions that do not divide the vectorized loop geometry.
- Additional output-row grouping.

The K dimension 18,944 has useful divisibility properties for certain vectorized configurations but awkward tails for others.

**Estimated arithmetic:** At B1, restoring the down rate from 5.36 to 5.9 TB/s would save

\[
135.79(1/5.36-1/5.9)=2.32\ \mu s/layer.
\]

**Falsifier:** Reject the expanded search if no numerically valid configuration improves 72-SM down by at least 1 µs/layer differentially versus the current best B1 configuration.

This candidate has little relevance to B8/B32 unless a new algorithm substantially changes how the batch dimension is handled.

---

## 6. Custom GQA attention with reduced per-CTA resource usage

**Target:** 7B B32, \(H_q=28,H_{kv}=4,D=128,L=4096\), particularly 88 and 112 SMs.

This is my first custom implementation choice. It tests a different explanation of the attention cliff.

Instead of increasing KV splits, attempt to make the original 128-CTA grid capable of concurrent execution with multiple CTAs resident per SM.

The proposed implementation below uses:

- One CTA per request and KV head.
- Four or eight warps per CTA.
- All seven associated query heads processed together.
- Vectorized asynchronous KV loads.
- Warp-local tensor-core attention.
- A final shared-memory merge across warps.
- No global partial-output workspace.
- No separate reduction kernel.
- No cluster requirement.

**Estimated arithmetic:** The constrained-SM target is 5.3–5.6 useful TB/s.

\[
268.44/5.3=50.65\ \mu s,
\qquad
268.44/5.6=47.94\ \mu s.
\]

That corresponds to approximately:

- 7.3–10.0 µs/layer saved at 112.
- 4.4–7.1 µs/layer saved at 88.

These are performance targets for a successful implementation. The probability of beating the incumbent on the first iteration is uncertain. FlashInfer's existing tensor-core implementation may have substantial instruction-efficiency advantages.

**Falsifier:** Check actual residency, spills, useful bandwidth and end-to-end duration. If the kernel cannot achieve two-CTA residency for either variant, or achieves that residency without exceeding 5.2 TB/s at 112 and 88 SMs, the proposed mechanism has largely failed.

---

## 7. QKV tile search specifically below 72 SMs

**Target:** 7B B1/B8 at 56 SMs, optionally intermediate supported counts between 56 and 72.

Search for output tiles smaller than the apparent scheduling boundary. Include alternative supported bias epilogues and split-K configurations.

Where practical, benchmark an unfused-bias matrix multiplication followed by bias incorporation into the existing RoPE processing.

**Estimated arithmetic:** A reduction from 10.41 to 8.8 µs gives 1.61 µs/layer at 56 SMs, while the 148-SM incumbent is already 8.03 µs.

**Falsifier:** Reject if the fastest correct implementation, including any added bias processing, cannot beat 9.5 µs at 56 SMs.

This is probably unnecessary for the first 72-SM milestone.

---

## 8. Fuse RoPE and KV write

**Target:** B8–B64, especially the smaller model.

A single kernel could potentially rotate Q and K, write the final Q buffer, and scatter K and V directly into the paged cache.

At B32, the existing KV-write cost is approximately

\[
79/28=2.82\ \mu s/layer.
\]

**Estimated arithmetic:** Eliminating 30–70% of that separate cost would save 0.85–1.97 µs/layer.

The likely differential gain is small. I would pursue this for absolute speed or after the higher-ranked experiments.

**Correctness risk:** Position indexing, interleaved versus half-rotary layout, page mapping, slot mapping, cache layout and graph replay ordering.

**Falsifier:** Reject as an SM-reduction optimization if the measured differential gain is below 0.3 µs/layer.

---

# 4. Top custom candidate, complete CUDA C++

## Design rationale

The important hypothesis is that attention's single-CTA-per-SM resource footprint contributes significantly to the B32 problem.

For 128 CTAs, permitting two resident CTAs per SM changes the theoretical resource requirement for simultaneous residency to 64 SMs.

That does not guarantee proportional execution speed. The two CTAs still share instruction issue, tensor cores, cache and memory bandwidth. It does eliminate the necessity of a second residency wave under the assumed resource model.

### Assumptions

This implementation deliberately specializes the problem:

- One decode token per request.
- Exactly 4096 valid KV tokens per request.
- No additional mask, sliding window, ALiBi or soft cap.
- BF16 queries, keys, values and outputs.
- Seven query heads per KV head.
- Head dimension 128.
- Four KV heads and 28 query heads.
- Cache pages containing 64 tokens.
- Contiguous head dimension.
- Host-supplied page, token and head strides measured in BF16 elements.
- Separate K and V base pointers, which may point into a combined allocation.
- Query and output layout `[B,28,128]`, contiguous.
- Page table `[B,64]` or larger with an explicit row stride.
- At least 16-byte alignment for K/V tile loads.
- Valid, nonnegative page identifiers.
- Cache contents already include every token to be attended to.
- Finite input values and a positive attention scale.
- BF16 probabilities for the value tensor-core multiplication, with FP32 softmax normalization and accumulation.

The code uses the documented PTX instruction families `mma.sync`, `ldmatrix`, `cp.async`, `cp.async.commit_group` and `cp.async.wait_group`. The MMA form is the same one used by your supplied frag kernel. There are no private instructions or architecture-specific binary encodings.

I have written this as a standalone translation unit targeting `sm_100`. **Compilation, numerical validation and performance verification remain unperformed under your text-only constraint.**

```cpp
// gqa4096.cu
//
// Example build:
// nvcc -O3 -std=c++17 -arch=sm_100 -Xptxas=-v \
//      -Xcompiler=-fPIC -shared gqa4096.cu -o libgqa4096.so
//
// C interface:
//   gqa_prepare(warps)
//   gqa_run(stream, q, k, v, page_table, out,
//           batch, page_table_stride,
//           page_stride, token_stride, head_stride,
//           scale, warps)
//
// All cache strides are in BF16 elements.
// page_table_stride is in int32 elements.
//
// Call gqa_prepare outside graph capture for each selected variant.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace gqa4096 {

using u16 = unsigned short;
using u32 = unsigned int;
using i64 = long long;

constexpr unsigned FULL = 0xffffffffu;
constexpr int D = 128;
constexpr int HQ = 28;
constexpr int HKV = 4;
constexpr int GROUP = 7;
constexpr int LEN = 4096;
constexpr int PAGE = 64;
constexpr int TILES = LEN / 16;

// One warp holds a K tile and a V tile.
// Each tile is 16 tokens x 128 BF16 elements.
constexpr int TILE_BYTES = 16 * D * 2;
constexpr int WARP_BYTES = 2 * TILE_BYTES;

// Extra padding reduces shared-memory conflicts during final merge.
constexpr int PARTIAL_STRIDE = 132;

__device__ __forceinline__
u32 pack_bf16(float low, float high) {
    u32 a = static_cast<u32>(
        __bfloat16_as_ushort(__float2bfloat16_rn(low)));
    u32 b = static_cast<u32>(
        __bfloat16_as_ushort(__float2bfloat16_rn(high)));
    return a | (b << 16);
}

__device__ __forceinline__
float group_max(float x) {
#pragma unroll
    for (int d = 4; d <= 16; d <<= 1) {
        x = fmaxf(x, __shfl_xor_sync(FULL, x, d));
    }
    return x;
}

__device__ __forceinline__
float group_sum(float x) {
#pragma unroll
    for (int d = 4; d <= 16; d <<= 1) {
        x += __shfl_xor_sync(FULL, x, d);
    }
    return x;
}

__device__ __forceinline__
void mma_16x8x16(
    float4& c,
    const uint4& a,
    u32 b0,
    u32 b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},"
        "{%4,%5,%6,%7},"
        "{%8,%9},"
        "{%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
          "r"(b0), "r"(b1)
    );
}

// Return byte offset of one 16-byte vector in a swizzled tile.
// Logical tile layout is [16][128] BF16.
// Each row contains 16 vectors of 8 BF16 elements.
__device__ __forceinline__
u32 tile_offset(int row, int vec) {
    int swizzle = (row & 7) ^ (row >> 3);
    return static_cast<u32>(
        (row * 16 + (vec ^ swizzle)) * 16);
}

__device__ __forceinline__
void copy16_async(u32 dst, const u16* src) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;"
        :
        : "r"(dst), "l"(src)
        : "memory"
    );
}

__device__ __forceinline__
void commit_async() {
    asm volatile(
        "cp.async.commit_group;"
        :
        :
        : "memory"
    );
}

__device__ __forceinline__
void wait_one() {
    asm volatile(
        "cp.async.wait_group 1;"
        :
        :
        : "memory"
    );
}

__device__ __forceinline__
void wait_all() {
    asm volatile(
        "cp.async.wait_group 0;"
        :
        :
        : "memory"
    );
}

// One warp cooperatively copies 4096 bytes.
// The copy is committed separately for K and V.
__device__ __forceinline__
void issue_tile(
    u32 dst,
    const u16* src,
    i64 token_stride,
    int lane
) {
    int vec = lane & 15;
    int parity = lane >> 4;

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int row = 2 * i + parity;
        const u16* p =
            src + static_cast<i64>(row) * token_stride
                + vec * 8;
        copy16_async(dst + tile_offset(row, vec), p);
    }
}

// Load an A fragment of K.
//
// Logical MMA rows 0..7 contain even token numbers.
// Logical MMA rows 8..15 contain odd token numbers.
//
// This makes each pair of vertical MMA outputs correspond
// to adjacent tokens, simplifying the following P fragment.
__device__ __forceinline__
uint4 load_k_fragment(u32 base, int d16, int lane) {
    int row = 2 * (lane & 7) + ((lane >> 3) & 1);
    int vec = 2 * d16 + (lane >> 4);

    u32 addr = base + tile_offset(row, vec);
    uint4 a;

    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
        "{%0,%1,%2,%3}, [%4];"
        : "=r"(a.x), "=r"(a.y),
          "=r"(a.z), "=r"(a.w)
        : "r"(addr)
        : "memory"
    );

    return a;
}

// Load A = V^T, shape [16 output dimensions, 16 tokens].
//
// Each 8x8 tile is transposed during the shared-memory load.
__device__ __forceinline__
uint4 load_vt_fragment(u32 base, int d16, int lane) {
    int row = (lane & 7) + 8 * (lane >> 4);
    int vec = 2 * d16 + ((lane >> 3) & 1);

    u32 addr = base + tile_offset(row, vec);
    uint4 a;

    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
        "{%0,%1,%2,%3}, [%4];"
        : "=r"(a.x), "=r"(a.y),
          "=r"(a.z), "=r"(a.w)
        : "r"(addr)
        : "memory"
    );

    return a;
}

// Convert the score accumulator layout to a B fragment for V^T P.
//
// e holds the two adjacent-token probabilities of an even head.
// o holds the equivalent pair for the neighboring odd head.
__device__ __forceinline__
void probability_fragment(
    float p0,
    float p1,
    float p2,
    float p3,
    int lane,
    u32& b0,
    u32& b1
) {
    u32 e = pack_bf16(p0, p2);
    u32 o = pack_bf16(p1, p3);

    // Destination MMA-B lane owns head lane/4.
    // It needs token pairs 2*(lane%4) and 2*(lane%4)+8.
    int src = 4 * (lane & 3) + (lane >> 3);

    u32 e0 = __shfl_sync(FULL, e, src);
    u32 o0 = __shfl_sync(FULL, o, src);
    u32 e1 = __shfl_sync(FULL, e, src + 16);
    u32 o1 = __shfl_sync(FULL, o, src + 16);

    bool odd = (lane & 4) != 0;
    b0 = odd ? o0 : e0;
    b1 = odd ? o1 : e1;
}

// Tile index addresses 16 consecutive tokens.
// Every 16-token tile lies within one 64-token page.
__device__ __forceinline__
i64 cache_offset(
    const int* pages,
    int tile,
    int kv_head,
    i64 page_stride,
    i64 token_stride,
    i64 head_stride
) {
    int page = pages[tile >> 2];
    int token = (tile & 3) * 16;

    return static_cast<i64>(page) * page_stride
         + static_cast<i64>(token) * token_stride
         + static_cast<i64>(kv_head) * head_stride;
}

template<int WARPS>
__global__ __launch_bounds__(WARPS * 32, 2)
void gqaK(
    const u16* __restrict__ q,
    const u16* __restrict__ k,
    const u16* __restrict__ v,
    const int* __restrict__ page_table,
    u16* __restrict__ out,
    int page_table_stride,
    i64 page_stride,
    i64 token_stride,
    i64 head_stride,
    float scale
) {
    static_assert(WARPS == 4 || WARPS == 8,
                  "Supported CTA sizes are four and eight warps");

    static_assert(TILES % WARPS == 0,
                  "Each warp must own an equal number of tiles");

    constexpr int ITERATIONS = TILES / WARPS;

    extern __shared__ __align__(16) unsigned char smem[];

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    int b = blockIdx.x / HKV;
    int kh = blockIdx.x % HKV;

    const int* pages =
        page_table + static_cast<i64>(b) * page_table_stride;

    u32 warp_smem = static_cast<u32>(
        __cvta_generic_to_shared(smem + warp * WARP_BYTES));

    u32 ks = warp_smem;
    u32 vs = warp_smem + TILE_BYTES;

    // Start both input streams.
    i64 first = cache_offset(
        pages, warp, kh,
        page_stride, token_stride, head_stride);

    issue_tile(ks, k + first, token_stride, lane);
    commit_async();

    issue_tile(vs, v + first, token_stride, lane);
    commit_async();

    // Query is the B operand of K Q^T.
    // The eighth column is zero padding.
    int qh_in_group = lane >> 2;
    int qh = kh * GROUP + qh_in_group;

    const u16* qp = q;
    if (qh_in_group < GROUP) {
        qp = q + (static_cast<i64>(b) * HQ + qh) * D;
    }

    u32 qr[16];

#pragma unroll
    for (int d = 0; d < 8; ++d) {
        int offset = d * 16 + 2 * (lane & 3);

        qr[2 * d] = 0;
        qr[2 * d + 1] = 0;

        if (qh_in_group < GROUP) {
            qr[2 * d] =
                *reinterpret_cast<const u32*>(qp + offset);

            qr[2 * d + 1] =
                *reinterpret_cast<const u32*>(qp + offset + 8);
        }
    }

    float4 acc[8];

#pragma unroll
    for (int d = 0; d < 8; ++d) {
        acc[d] = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    // MMA output columns owned by this lane.
    int h0 = 2 * (lane & 3);
    int h1 = h0 + 1;

    float m0 = -CUDART_INF_F;
    float m1 = -CUDART_INF_F;

    // Each lane owns part of the denominator.
    // The group reduction can be postponed until the end.
    float z0 = 0.f;
    float z1 = 0.f;

#pragma unroll 1
    for (int it = 0; it < ITERATIONS; ++it) {
        bool more = (it + 1 < ITERATIONS);

        i64 next = 0;

        if (more) {
            int tile = (it + 1) * WARPS + warp;
            next = cache_offset(
                pages, tile, kh,
                page_stride, token_stride, head_stride);
        }

        // K is the older outstanding async group.
        wait_one();
        __syncwarp();

        float4 score = make_float4(0.f, 0.f, 0.f, 0.f);

#pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint4 a = load_k_fragment(ks, d, lane);
            mma_16x8x16(
                score, a, qr[2 * d], qr[2 * d + 1]);
        }

        // All lanes have finished consuming this K tile.
        __syncwarp();

        if (more) {
            issue_tile(ks, k + next, token_stride, lane);
            commit_async();
        }

        score.x *= scale;
        score.y *= scale;
        score.z *= scale;
        score.w *= scale;

        float tile_m0 = group_max(fmaxf(score.x, score.z));
        float tile_m1 = group_max(fmaxf(score.y, score.w));

        float new_m0 = fmaxf(m0, tile_m0);
        float new_m1 = fmaxf(m1, tile_m1);

        float a0 = __expf(m0 - new_m0);
        float a1 = __expf(m1 - new_m1);

        float p0 = __expf(score.x - new_m0);
        float p1 = __expf(score.y - new_m1);
        float p2 = __expf(score.z - new_m0);
        float p3 = __expf(score.w - new_m1);

        z0 = z0 * a0 + (p0 + p2);
        z1 = z1 * a1 + (p1 + p3);

        m0 = new_m0;
        m1 = new_m1;

        u32 pb0;
        u32 pb1;

        probability_fragment(
            p0, p1, p2, p3, lane, pb0, pb1);

#pragma unroll
        for (int d = 0; d < 8; ++d) {
            acc[d].x *= a0;
            acc[d].y *= a1;
            acc[d].z *= a0;
            acc[d].w *= a1;
        }

        // V is now the oldest group.
        // On the final iteration there is no upcoming K group.
        if (more) {
            wait_one();
        } else {
            wait_all();
        }

        __syncwarp();

#pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint4 a = load_vt_fragment(vs, d, lane);
            mma_16x8x16(acc[d], a, pb0, pb1);
        }

        __syncwarp();

        if (more) {
            issue_tile(vs, v + next, token_stride, lane);
            commit_async();
        }
    }

    wait_all();

    z0 = group_sum(z0);
    z1 = group_sum(z1);

    // Reuse the KV staging space for warp partial outputs.
    __syncthreads();

    float* partial = reinterpret_cast<float*>(smem);

    float* maxima =
        partial + WARPS * 8 * PARTIAL_STRIDE;

    float* denom =
        maxima + WARPS * 8;

    int r = lane >> 2;

    float* dst0 =
        partial + (warp * 8 + h0) * PARTIAL_STRIDE;

    float* dst1 =
        partial + (warp * 8 + h1) * PARTIAL_STRIDE;

#pragma unroll
    for (int d = 0; d < 8; ++d) {
        int base = 16 * d + r;

        dst0[base]     = acc[d].x;
        dst1[base]     = acc[d].y;
        dst0[base + 8] = acc[d].z;
        dst1[base + 8] = acc[d].w;
    }

    if (r == 0) {
        maxima[warp * 8 + h0] = m0;
        maxima[warp * 8 + h1] = m1;

        denom[warp * 8 + h0] = z0;
        denom[warp * 8 + h1] = z1;
    }

    __syncthreads();

    // Merge the warp-local online softmax states.
    // Each output warp owns a complete query head.
    for (int h = warp; h < GROUP; h += WARPS) {
        float max_all = -CUDART_INF_F;

#pragma unroll
        for (int j = 0; j < WARPS; ++j) {
            max_all = fmaxf(
                max_all, maxima[j * 8 + h]);
        }

        float den_all = 0.f;
        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);

#pragma unroll
        for (int j = 0; j < WARPS; ++j) {
            int idx = j * 8 + h;

            float a = __expf(maxima[idx] - max_all);

            den_all += a * denom[idx];

            const float* src =
                partial + idx * PARTIAL_STRIDE + lane * 4;

            float4 t =
                *reinterpret_cast<const float4*>(src);

            sum.x += a * t.x;
            sum.y += a * t.y;
            sum.z += a * t.z;
            sum.w += a * t.w;
        }

        float inv = 1.f / den_all;

        int global_h = kh * GROUP + h;

        u16* op = out
            + (static_cast<i64>(b) * HQ + global_h) * D
            + lane * 4;

        uint2 result = make_uint2(
            pack_bf16(sum.x * inv, sum.y * inv),
            pack_bf16(sum.z * inv, sum.w * inv));

        *reinterpret_cast<uint2*>(op) = result;
    }
}

} // namespace gqa4096

extern "C"
int gqa_prepare(int warps) {
    using namespace gqa4096;

    if (warps == 4) {
        return static_cast<int>(cudaSuccess);
    }

    if (warps == 8) {
        return static_cast<int>(
            cudaFuncSetAttribute(
                gqaK<8>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                8 * WARP_BYTES));
    }

    return -2;
}

extern "C"
int gqa_run(
    void* st,
    const void* q,
    const void* k,
    const void* v,
    const void* page_table,
    void* out,
    int batch,
    int page_table_stride,
    long long page_stride,
    long long token_stride,
    long long head_stride,
    float scale,
    int warps
) {
    using namespace gqa4096;

    if (!q || !k || !v || !page_table || !out) {
        return -2;
    }

    if (batch <= 0 || batch > 0x1fffffff ||
        page_table_stride < 64 ||
        page_stride <= 0 ||
        token_stride <= 0 ||
        head_stride <= 0 ||
        !(scale > 0.f)) {
        return -2;
    }

    if ((page_stride & 7LL) ||
        (token_stride & 7LL) ||
        (head_stride & 7LL)) {
        return -2;
    }

    if ((reinterpret_cast<uintptr_t>(q) & 3u) ||
        (reinterpret_cast<uintptr_t>(k) & 15u) ||
        (reinterpret_cast<uintptr_t>(v) & 15u) ||
        (reinterpret_cast<uintptr_t>(page_table) & 3u) ||
        (reinterpret_cast<uintptr_t>(out) & 7u)) {
        return -2;
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(st);

    dim3 grid(static_cast<unsigned>(batch * HKV));

    if (warps == 4) {
        gqaK<4><<<grid, 128, 4 * WARP_BYTES, stream>>>(
            static_cast<const u16*>(q),
            static_cast<const u16*>(k),
            static_cast<const u16*>(v),
            static_cast<const int*>(page_table),
            static_cast<u16*>(out),
            page_table_stride,
            page_stride,
            token_stride,
            head_stride,
            scale);
    } else if (warps == 8) {
        gqaK<8><<<grid, 256, 8 * WARP_BYTES, stream>>>(
            static_cast<const u16*>(q),
            static_cast<const u16*>(k),
            static_cast<const u16*>(v),
            static_cast<const int*>(page_table),
            static_cast<u16*>(out),
            page_table_stride,
            page_stride,
            token_stride,
            head_stride,
            scale);
    } else {
        return -2;
    }

    return static_cast<int>(cudaGetLastError());
}
```

## 4.1 Why the fragment mappings work

This is the part I would examine most carefully during review.

For the first MMA, the operations are

\[
S_{16\times 8}=K_{16\times128}Q_{8\times128}^{T}.
\]

The K `ldmatrix` addressing permutes the logical rows:

- Rows 0–7 contain actual tokens 0, 2, 4, ..., 14.
- Rows 8–15 contain actual tokens 1, 3, 5, ..., 15.

The MMA operation therefore leaves a lane's `score.x` and `score.z` associated with two adjacent actual tokens for one query head. The same applies to `score.y` and `score.w` for the neighboring query head.

After softmax, `probability_fragment` gathers those pairs into the required B-register layout.

The second operation is

\[
O_{16\times8}\mathrel{+}=V_{16\times16}^{T}P_{16\times8}.
\]

The transposed shared-memory load supplies the V operand. Eight such operations cover all 128 output dimensions.

Each warp processes a disjoint subset of the sequence. The final shared-memory reduction combines the local states through

\[
m=\max_j m_j,
\]

\[
z=\sum_j z_j e^{m_j-m},
\]

\[
O=\frac{\sum_j O_j e^{m_j-m}}{z}.
\]

This is the standard online-softmax merge identity.

## 4.2 Resource and traffic accounting

| Property | Four-warps variant | Eight-warps variant |
|---|---:|---:|
| Threads/CTA | 128 | 256 |
| Dynamic shared memory | 32 KiB | 64 KiB |
| KV tiles/warp | 64 | 32 |
| Tokens/warp | 1024 | 512 |
| CTAs at B32 | 128 | 128 |
| Global partial output | None | None |
| Separate reduction | None | None |

Each CTA reads exactly

\[
4096\times128\times2\times2
=2{,}097{,}152\ \text{logical KV bytes}.
\]

Every associated query head shares those reads.

The implementation issues K and V asynchronous-copy groups separately. It begins loading the next K tile as soon as the current K operand is consumed, while computing softmax and subsequently consuming V. The next V copy begins after the current V operand is consumed.

### Why it might still lose

There are several substantial risks.

1. The warp-local softmax uses relatively many shuffle and exponential operations.
2. Seven useful query heads occupy eight MMA columns.
3. The FP32 output accumulator costs 32 registers per thread before accounting for the queries and other state.
4. Shared-memory traffic and instruction issue may be limiting.
5. The implementation does not use Blackwell-native newer tensor-core programming facilities.
6. The compiler may spill registers or otherwise make the intended residency unattainable.
7. The existing attention kernel may already permit multiple resident CTAs, which would undermine the initial hypothesis.

This implementation is intended to test the resource-footprint hypothesis with a relatively self-contained kernel. I would avoid claiming it is faster until it has passed the following experiments.

## 4.3 Required validation

### Numerical tests

Use an FP32 or FP64 reference with explicitly gathered paged KV.

Test:

- Random page permutations.
- Both `[page,token,head,dim]` and `[page,head,token,dim]` cache layouts.
- All batches from 1 through 64 relevant to the specialization.
- Constant V vectors, where every output should reproduce that vector.
- Zero Q, where the output should equal the mean of V.
- One overwhelmingly dominant attention position.
- Dominant positions at token boundaries 15/16, 63/64 and 4095.
- Distinct query-head patterns to expose fragment permutation errors.
- Adversarially different maxima across warps.
- Repeated CUDA graph replay with changing page-table contents.

The BF16 probability conversion means exact equivalence to every FlashInfer implementation is not expected. Require a numerical envelope comparable to the accepted production backend and evaluate model-level differences.

### Performance tests

Collect:

- Compiler registers, spills and stack usage.
- Predicted active blocks per SM for each variant.
- Actual CTA scheduling, if accessible through lightweight instrumentation.
- Main-kernel time.
- Full-graph time.
- Useful KV bandwidth.
- The differential score \(G_s-1.05G_f\).

Do this at 148, 112, 96, 88 and 72 SMs. Use the same actual page distributions as the decoder.

The most important result is whether the smaller resource footprint removes the B32 slowdown without requiring an additional reduction.

---

# 5. Review of your existing `fragK`

Your supplied implementation is technically interesting. Its measurements give strong evidence against investing heavily in incremental tuning of the current design.

## 5.1 The bottleneck is more complicated than weight staging

A warp computes a \(16\times8\) output fragment through a sequence of K tiles.

Each MMA uses:

- 512 bytes of packed weights per warp.
- Q/X operand loads from shared memory.
- A single dependent chain of four FP32 accumulators.
- Address calculation and control instructions.

The prefetch depth `U` overlaps some global-memory latency. It does not create independent accumulator chains in the current implementation.

**Inferred:** You are likely paying a combination of insufficient independent work, register pressure, instruction throughput, shared-memory operand traffic and reduction overhead.

Your results become progressively worse relative to Lt as SM count decreases.

| Shape, 7B B8 | Frag/Lt at 148 | Frag/Lt at 72 |
|---|---:|---:|
| QKV | 1.33× | 1.88× |
| O | 1.39× | 1.96× |
| Gate/up | 1.31× | 2.06× |
| Down | 1.40× | 2.08× |
| LM head | 2.14× | 3.23× |

This is the opposite scaling behavior from what you need.

## 5.2 The input staging size varies dramatically

For `in=3584`, `KT=224`.

At `S=1`, the allocation is

\[
224\times256=57{,}344\ \text{bytes}.
\]

At `S=4`, it is 14,336 bytes.

For down, `KT=1184`. Even `S=4` consumes

\[
296\times256=75{,}776\ \text{bytes}.
\]

Thus split-K is simultaneously changing:

- CTA count.
- Shared-memory allocation.
- Per-CTA work.
- Input staging and synchronization.
- Atomic overhead.
- Residency possibilities.

It is difficult to attribute a winning split to wave alignment alone.

## 5.3 The atomic reduction is expensive

For every split, each CTA performs 1024 FP32 atomic additions, even at B1.

For a B8 down configuration with 28 output groups and 12 splits, that is

\[
28\times12\times1024=344{,}064
\]

FP32 atomic operations per layer, along with fences, counters and a final read/clear.

At B1, seven of the eight accumulator columns are logically unnecessary.

If revisiting frag, I would first implement a fixed-size staged-X pipeline and a deterministic two-kernel partial reduction for comparison. I would separately vary the number of independent MMA accumulators and the load prefetch depth.

I would not rank that ahead of the proposed attention implementation.

## 5.4 Correctness review of the reduction

The completion-counter protocol merits explicit concurrency testing.

The design uses:

1. Atomic accumulation.
2. Per-thread device fences.
3. CTA synchronization.
4. An atomic completion counter.
5. Final reads and buffer clearing by the last CTA.

I would audit this pattern against the intended CUDA memory-ordering and visibility guarantees, particularly the final ordinary vector loads and reuse of the workspace.

I am not asserting a demonstrated race from the supplied text. The code's correctness assumes initialized workspace, a successful prior execution and exclusive use of `acc` and `cnt` across overlapping launches.

One aborted or failed execution can also leave those buffers unsuitable for subsequent launches.

---

# 6. Where your measurements or interpretation could be wrong

## 6.1 Useful bandwidth is being asked to explain too much

This is my largest objection to the roofline interpretation.

You measure

\[
BW_{\rm useful}=\frac{\text{logical bytes}}{\text{elapsed time}}.
\]

You do not measure

\[
BW_{\rm physical}=\frac{\text{physical HBM transactions}}{\text{elapsed time}}.
\]

Those quantities can diverge substantially.

A kernel at 4 TB/s useful bandwidth might be:

- Physically saturating HBM while rereading data.
- Hitting cache for substantial portions.
- Limited by request generation.
- Limited by tensor-core issue.
- Limited by instruction dependencies.
- Experiencing a scheduling tail.
- Paying substantial reduction or epilogue costs.

Your reported 102% streaming result is direct evidence that the streaming benchmark is not a universal physical ceiling.

**Conclusion:** The useful-byte roofline is a helpful accounting model. It does not establish a physical HBM utilization bottleneck.

---

## 6.2 The streaming benchmark establishes capability under a specific request pattern

P5 is one of the strongest parts of your study.

It shows the following at 72 SMs:

| Request pattern | TB/s |
|---|---:|
| 16 B, one load, one block/SM | 0.65 |
| 16 B, four loads, two blocks/SM | 3.73 |
| 16 B, four loads, four blocks/SM | 6.25 |
| 16 B, four loads, eight blocks/SM | 7.28 |
| 4 B, eight loads, eight blocks/SM | 5.08 |

The defensible statement is:

> At 72 SMs, the GPU can sustain approximately the full measured streaming-read rate when the kernel supplies a sufficiently favorable request pattern.

The stronger statement that decode retains full usable HBM bandwidth at any SM count is unsupported.

Additionally, distinguish launched blocks per SM from simultaneously resident blocks per SM. Inspect register allocation and occupancy for every P5 variant before attributing the result to a specific amount of concurrency.

I would also inspect generated instructions to verify that the intended vector widths and independent loads survived compilation.

---

## 6.3 The B32 wave explanation is plausible, but unproven

The grid has 128 CTAs. A 128-CTA grid requires two residency waves at 112 SMs only if its effective limit is one resident CTA per SM.

The supplied excerpt does not establish that limit for the actual kernel.

Other explanations include:

- Different selected kernels.
- Persistent scheduling.
- Cluster occupancy and placement.
- Different per-SM resource availability.
- Cache effects.
- Memory-level parallelism.
- Grid scheduling with unequal CTA durations.

The nominal two-wave result also does not imply twice the execution time. A partial wave can have substantially different per-CTA bandwidth.

### A stronger causal experiment

Sweep actual supported SM counts densely around the suspected boundary, holding the following fixed:

- Cubin.
- Split count.
- Reduction mode.
- Request lengths.
- Page mapping.
- Launch dimensions.
- Input data.

If possible, repeat with one additional or one fewer base head group through a controlled synthetic workload.

A consistent runtime discontinuity aligned with the actual residency boundary would be much stronger evidence than the current three points.

---

## 6.4 Your attention summary and trace disagree

There are two specific discrepancies.

### Attention at 88 SMs

The supplied trace reports:

- S88: 1526 µs.
- X88: 1610 µs.
- T88: 1542 µs.

The headline uses 1526 µs.

For a comparison against T148 and T112, the matching value is 1542 µs.

The 16 µs difference does not overturn the diagnosis. It matters for a tight 5% threshold.

### Matmul change at 112 SMs

Summing the tuned matmul categories, including reduction and the LM head:

\[
T148=242+212+1160+675+94+160=2543\ \mu s
\]

\[
T112=243+211+1191+678+99+161=2583\ \mu s.
\]

The difference is **40 µs**, versus the stated 23 µs.

Excluding the LM head gives 39 µs.

The qualitative conclusion remains strong: attention dominates the difference at 112.

---

## 6.5 The component breakdown does not reconcile with busy time

For T148, the supplied categories sum to

\[
117+324+242+79+1237+212+1160+675+94+160
=4300\ \mu s.
\]

The reported busy time is 4217 µs, and the span is 4260 µs.

For T112:

\[
108+328+243+75+1623+211+1191+678+99+161
=4717\ \mu s.
\]

The reported busy time is 4631 µs.

Potential explanations include overlapping execution, nonexclusive categories, concurrent streams, double counting or different aggregation methods.

This matters because component reductions may not add linearly to critical-path reductions.

I would require the trace analysis to report separately:

- Sum of kernel durations.
- Union of busy intervals.
- Graph critical-path duration.
- Mutually exclusive component attribution.
- Any overlap between categories.

Until those reconcile, use component estimates to prioritize experiments and full-graph timing to determine success.

---

## 6.6 The isolated Lt search may miss configurations systematically

The current deduplication logic retains only the first occurrence of the nine-field algorithm string.

The descriptor includes `CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET`, but that attribute is absent from the deduplication key.

This has two consequences.

First, the retained descriptor depends on target enumeration order.

Second, the current search cannot establish whether different target descriptors affect execution for identical algorithm attributes.

The `@72` suffix on a winner at 148 SMs establishes where the algorithm originated. It does not establish that exactly 72 SMs executed it.

I would temporarily disable deduplication, include target in every record, and reverse enumeration order in a second run. If the winner or performance changes materially, the original search has an avoidable bias.

Also check:

- Individual heuristic-result status.
- Every algorithm attribute getter's return status.
- Candidate workspace and alignment requirements.
- Actual bias epilogue compatibility.
- Whether every retained descriptor is valid in production capture.

---

## 6.7 The correctness screen is too weak for kernel selection

The current acceptance test is

```python
max_err <= 1.5 * torch_max_err + 1e-6
```

over one input and one weight matrix, following two executions.

That can miss:

- Rare incorrect outputs.
- Head or tile permutations that happen to be small.
- Errors masked by the largest reference discrepancy.
- Incomplete accumulation.
- Nondeterministic reductions.
- Incorrect workspace reuse.
- Stream-dependent behavior.
- Failures in later graph replays.
- Shape-specific alignment or tail errors.

The `bad=15` output deserves investigation. It is the size of the combined rejected-candidate set, so the printed result alone does not establish that exactly 15 skinny implementations failed numerically.

I would retain the FP64 reference and add:

1. Multiple independent weight and activation seeds.
2. Elementwise absolute and relative error distributions.
3. BF16-ULP comparisons where appropriate.
4. Structured basis-vector inputs.
5. Cancellation-heavy and high-dynamic-range cases.
6. Hundreds of graph replays.
7. Validation of every candidate on the actual Green Context stream.
8. Layer-level and token-level model comparisons.

For the final decoder, require identical input tokens and page assignments when measuring competing implementations. Diverging sampled tokens can change the subsequent workload.

---

## 6.8 Graph capture and memory-pool behavior need review

The screen uses one graph pool for several independent candidate graphs, with randomized replay order.

This deserves an explicit audit of graph-private allocation lifetime and sharing requirements.

The Lt and frag candidates operate on preallocated `y`. The timed skinny and stock paths produce returned tensors whose values are discarded by the Python code. The output-storage behavior is therefore different.

I would repeat the final screen with:

- An independent graph pool per candidate or validated safe pool ownership.
- Explicit output retention.
- Consistent output allocation behavior where possible.
- Identical streams for correctness and timing.
- Verification that capture and replay actually execute on the intended Green Context.

The rotating-weight methodology is otherwise a good choice. It addresses a common source of misleading isolated GEMM results.

---

## 6.9 Candidate selection introduces winner's bias

The screen chooses the minimum median among many configurations, using seven retained measurements per candidate.

A large candidate pool increases the chance that some configuration looks unusually good through noise.

This is especially relevant for differences below 1–2%.

I would separate tuning and evaluation:

1. Screen all candidates.
2. Retain approximately the best five per shape and SM count.
3. Remeasure those candidates independently.
4. Freeze the winners.
5. Evaluate the full graph using fresh paired repetitions.

Randomize the order of the physical SM-count measurements as well as the kernel order. The existing screen appears to iterate SM counts in a fixed outer loop, leaving it vulnerable to time-dependent clock and thermal variation.

---

## 6.10 The full-GPU baseline must remain genuinely competitive

Every new kernel must be offered to 148 SMs, as you already recognize.

I would additionally include:

- Full GPU without a Green Context, if applicable to the production baseline.
- A verified 148-SM Green Context.
- Identical memory and clock conditions.
- The same tuning search effort.
- The same correctness criteria.
- The same context lengths, graph capture shapes and request distribution.

A kernel that saves 100 µs at both 72 and 148 SMs worsens the absolute distance from the 5% cutoff by 5 µs.

That effect is small individually, but systematic across many successful optimizations.

---

## 6.11 A single 4096-token point is vulnerable to boundary effects

4096 is simultaneously:

- A multiple of the 64-token page size.
- A power-of-two sequence length.
- A boundary in your supplied split-selection heuristic.
- A convenient division point for many CTA tile sizes.

An excellent result at exactly 4096 may disappear close to it.

Once a candidate passes at 4096, I would test 4032, 4095, 4096, 4097, 4160 and mixed-length batches, using a production-capable kernel for the non-4096 cases.

The custom kernel above intentionally requires exactly 4096 valid tokens. It must have a fallback for all other lengths.

---

# 7. Recommended decision procedure

I would finish the investigation in this order.

### Phase 1 — Establish the actual attention behavior

Log the final attention selection for every relevant SM count and explicitly test the split grid.

The first configurations I would run are 7B B32:

| Physical SMs | First split counts |
|---:|---|
| 148 | 1, 2, 3, 4, 8 |
| 112 | 1, 2, 3, 4, 5, 7 |
| 96 | 1, 2, 3, 4 |
| 88 | **1, 2, 4** |
| 72 | 1, 2, 4, 5 |
| 56 | 1, 2, 3, 4, 7 |

Respect the actual reduction and scratch constraints.

### Phase 2 — Close the B8 gap

Expand gate/up and down tuning, including the descriptor-target issue.

A combined differential improvement of only 1.76 µs/layer is required at 72 SMs.

I would treat this as the most attainable immediate milestone.

### Phase 3 — Obtain the missing B64 and T72 traces

Determine whether B64 at 72 SMs is dominated by attention, projections or another source.

The required 15.17 µs/layer differential saving is large enough that this distinction should determine the next engineering investment.

### Phase 4 — Test the custom attention hypothesis

Use the supplied four- and eight-warp kernels if the existing attention variants leave a substantial B32 deficit.

First establish correct fragment mapping and occupancy. Then optimize throughput.

### Phase 5 — Determine the minimum SM count statistically

For each candidate configuration estimate the paired quantity

\[
D_s=T_s-1.05T_{148}.
\]

I would declare a configuration passing only when the upper confidence bound on \(D_s\) is below zero, using independently collected held-out repetitions and a consistent definition of step time.

Search the available SM counts densely around every transition. Your results already show that performance can be nonmonotonic, so binary search alone is inappropriate.

---

## Bottom line

My confidence ranking is:

| Claim | Assessment |
|---|---|
| 7B B8 can approach the target at 72 SMs with additional tuning | **High** |
| Existing 7B QKV and O selections are good choices at 72–148 SMs | **High** |
| B32 attention is the largest remaining opportunity | **High** |
| B32 split-KV tuning will independently solve the 88-SM target | **Moderate** |
| A one-CTA-per-SM wave boundary explains the entire attention penalty | **Unproven** |
| The existing frag implementation can surpass Lt through minor parameter tuning | **Low** |
| B64 can meet the target at 72 SMs through attention changes alone | **Insufficient evidence** |
| Decode has access to the full physical HBM rate at every tested SM count | **Unsupported by the available counters** |

The most valuable next experiment is **7B B32 at 88 SMs with exactly two verified KV splits, including the complete reduction cost, paired against a newly retuned 148-SM baseline**. It simultaneously tests the proposed wave explanation, the incomplete attention search and the actual 5% optimization objective.