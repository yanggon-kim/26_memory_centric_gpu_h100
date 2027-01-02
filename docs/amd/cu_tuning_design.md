# CU tuning campaign: design and preregistration

Governing assignment: [b200_parity_kernel_tuning.md](b200_parity_kernel_tuning.md) (commit `e3be34dd`). Code: `scripts/amd/cu_tuning/`.
Written 2027-01-01, **before any confirmation data**. What had been seen by then: P0 smokes 643726/643727/643728 (stock and grid arms,
1.5B and 32B, B8), queue and pipe tests 643737/643743/643745. Those are pilots and support no verdict. Changes go in "Amendments".

**Question.** How few CUs keep *tuned* whole-decoder latency within 5% of the best full-GPU implementation, per GPU type?

**Scope (owner, 2027-01-01):** MI300X, MI325X, MI350X. MI210 and MI250 are accessible but excluded by the owner.
Budget ceiling for the campaign: 150 charged units; ask the owner before exceeding it.

## Arms

| Arm | Kernels | CUs |
|---|---|---|
| S_F | stock vLLM | native stream, all CUs, not sharing a hardware pipe with vLLM's async-copy stream |
| N_F | stock vLLM | vLLM's own default stream, as shipped (diagnostic) |
| M_F | stock vLLM | full-count mask (wrapper control) |
| T_F | tuned at F | as S_F |
| S_n, X_n, T_n | stock, T_F's choices, tuned at n | n, balanced mask |
| G_n | stock with the historical compute-unit grid override | n (diagnostic) |

**Why S_F is not simply vLLM's default stream.** With async scheduling, vLLM's output-copy stream holds a pending wait during every step.
A queue sharing its hardware pipe launches short kernels about 15x slower (33.5 vs 2.2 µs, period 4 in queue creation order, job 643745).
In the pilots this changed complete step time by 1.5x (32B) to 4x (1.5B), at random per arm. Every arm therefore gets a stream chosen by
the same contention test, which never looks at decoder time. This makes S_F the *faster*, stricter baseline. N_F is published beside it.

**Restriction.** `hipExtStreamCreateWithCUMask`, one stream per count, graphs captured per variant. Balanced = n/8 CUs on every XCD and
shader engines as even as possible. Placement gate: mask readback equal to the request, and physical markers inside the replayed graph
(entry, interior, exit) and at the eager LM head see exactly the intended CUs.

## Counts

MI300X/MI325X (304): 304, 264, 224, 192, 160, 152, 128, 112, 80. MI350X (256): 256, 224, 192, 160, 128, 96, 64.
Counts must be multiples of 8. Refinement uses the adjacent multiples of 8 around the 5% crossing, tuned with the same budget.

## Workloads, in order

Qwen2.5-Instruct, BF16, TP1, pinned revisions, greedy, EOS ignored, prefix cache off, `max_model_len` 8192 for the 4K/1K cells.
1. 32B B8 L4096, 32B B1 L4096. 2. 14B B8; 7B B1/8/32/64; 1.5B B1/8 at 4096; 1.5B and 7B B1/8 at 1024.
3. Extension: 14B and 32B B1/32/64 at 4096; 16K and 32000 at B1/B8 where KV fits. OOMs are recorded, not replaced.

Timing prompts: token `(i+3j) % 10000`. **Tuning prompts are different** (seeded random, `heldout` corpus), so confirmation prompts are
never used to select. Text for the quality check: WikiText-2 raw test split, first 32 non-overlapping 3840-token segments.

## Search budget (identical at every count, full included)

For each projection shape: stock; wvSplitK sizes (B ≤ 5); up to 12 hipBLASLt solutions for each CU target in {default, every count} and
StreamK mode {0, 2}; the custom skinny GEMM (`sg_lib.hip`) over waves, unroll and workgroups per CU for every count. For attention: stock and
the custom streaming GQA kernel (`at_lib.hip`) over waves {4,8,16}, tiles in flight {1,2,3}, split {1..64}. A candidate must pass an
isolated FP64 check (projection: max error ≤ max(4x stock, 2%) of the output maximum; attention: ≤ max(2x stock, 0.02)).
Screen: captured graph under the real mask, real weights; best six plus stock remeasured three times. Then six whole-decoder
combinations, including stock/stock, four timed trials each; lowest median wins and is frozen in a lock file.
T_F's choices are a candidate for T_n (amendment 1 adds the explicit cross-check run).

## Timing and statistics

Fresh prompts, all prefills finish, 0.3 s settle, 4 decode ticks skipped, 20 timed steps, one trailing output. ≥3 fresh engine starts,
3 warmups per arm, 10 blocks per start, every arm once per block in random order. Batch drift or a missing token aborts the run.
Ratio of medians over paired trials; hierarchical bootstrap (starts, then blocks within start), 10,000 resamples, seed 20261013, pointwise
95% intervals. **Pass** if the unrounded upper bound ≤ 1.05, **fail** if the lower bound > 1.05, else inconclusive; same at 1, 3, 10%.
Boundary count and next lower count are repeated in a second session (≥6 starts; ≥9 if the sessions disagree). Nothing is excluded
for being slow. Exclusions are only runs that abort, and they are listed.

## Gates, reported separately from timing

- **Clock:** pooled in-window graphics *and* memory clock max/min ≤ 1.05 over the pair. Expected to fail where the board is at its power
  cap: in the pilot, 32B B8 on MI300X ran at 750 W, with about 1310 MHz at 304 CUs and 1750 MHz at 152. Clocks cannot be changed here. Such pairs are
  **observational**: they answer "what does this board do at its power cap", not "what do fewer CUs do at equal clock".
- **Sustained check (added because of the above):** the boundary cells are repeated with no settle and 300 steps, when clocks have settled.
- **Exact tokens** against S_F, every trial.
- **Logits**, teacher-forced on S_F's tokens: finite, max |Δ| ≤ 0.5, equal argmax unless the reference top-2 gap ≤ 0.25; also against an
  FP32-matmul control.
- **Natural text through the tuned decode graphs:** 256 forced tokens after 3584 of context, 32 sequences. Margin: paired mean
  ΔNLL (variant − stock), 95% bootstrap interval over sequences inside ±0.01 nat/token. Greedy agreement is reported.

A claim of equivalence needs timing, placement, clock and correctness. Any missing gate is named in the verdict.

## Later phases

P3: round one is the library search, round two the custom kernels; ablations projection-only, attention-only, both, same session.
P4: read/FMA calibration per count, request-generation sweep, per-kernel traces, disjoint-CU bandwidth sensitivity. P5: prefill, serving,
energy (≥3 windows of ≥5 s, ≥5 accumulator updates, ≤10% disagreement with integrated power). P6: synthesis.

## Amendments

**A1 (2027-01-01, before any confirmation data).** Stream selection was unsound in the first tuning jobs (643748, 643749, 643753, 643754, 643756,
643757): HIP may move a pooled native stream to another hardware queue, so a stream tested as clean could stall later (seen at 192 CUs on
MI350X and 224 on MI300X). Now `DEBUG_HIP_DYNAMIC_QUEUES=0` and the output-copy stream owns a dedicated full-mask queue, for every arm. Jobs
643762/643763: over every stream tried on both GPUs the test separated stalled (>30 us per launch, 1.6-4.7x step time) from clean
(about 4 us) without error. Those tuning runs are kept as failed acquisitions; no lock file from them is used. N_F now means vLLM's default stream
with this queue setup.

**A2.** The custom attention kernel issued an agent-scope fence from every wave; it now issues one per workgroup. Same candidate list.

**A3 (2027-01-01 17:25, before any confirmation trial was analyzed).** The stream test accepted a loaded/unloaded ratio up to 4. On MI325X a shared
pipe can cost only 3x (8.0-8.4 us), so two tuning cells at 128 CUs (7B B1, 1.5B B8) ran on a stalled stream. All clean streams on all three types are
below 1.9. The limit is now 2.5. Analysis drops an arm of a start when its *recorded pre-trial test* exceeds 2.5; step times play no part. The two
affected locks are retuned at 128 CUs and reconfirmed. No MI300X or MI350X stream accepted so far is above the new limit.

**A4 (2027-01-01 18:30).** Second session (`gen_s2.py`): for each cell with three starts, the untested multiples of 8 between the smallest passing and
the next lower tested count are tuned with the same budget, then measured with both of those counts in three new starts (6-8), on new engine processes.
The same session adds L (library-only, round one), P (custom and library projections, stock attention) and A (stock projections, chosen attention).
MI325X gets starts 3-5 on every cell first (repair session, A3). The boundary is read from all starts together and per session.

**A5 (2027-01-01 18:35).** Sensitivity job 643870 is invalid and kept: its helper polled host memory from every lane, so the arithmetic control (no
device memory traffic) slowed the victim 30x. The helper now polls from one lane every 50 us. The `arith` level is the acceptance control: if it
slows the victim by more than 5%, memory levels are reported relative to `arith`, and above 20% the cell is NA.

**A6 (2027-01-01 18:50, owner).** The main question becomes: how small can the delay be at about half the CUs (152 of 304, 128 of 256)? The 5% line stays
as a reference, not a target. Kernel work continues as round three, aimed at the dense projections, which carry nearly all of the half-CU delay at B >= 8
(attention carries almost none). Every new kernel also enters the full-GPU search with the same budget. The owner asked for Codex (gpt-6.3-astra) as a second
kernel author; it writes code only, and all GPU runs and checks are done by the campaign's own harness (`kbench.py`, then `tune.py`, then `confirm.py`).

**A7 (2027-01-01 19:10).** Round three kernels enter the tuner as family `ck` (`ckStage`, `ckFlow`, `ckFlowK`): the union of configurations suggested for
any tuned count is offered at every count, full GPU included. Round-three cells are tuned and confirmed at full, 224/192, half and the next lower count
(304,224,152,128 and 256,192,128,96), with the library-only, projection-only and attention-only arms. Two ratios are reported: half against the new full-GPU
best (the penalty), and half against the earlier full-GPU best (what the same hardware did before this work). Runs tagged `r3a` are smoke runs for the
integration, tuned on a first version of the kernels; they are not pooled with the final round-three cohort.

**A8 (2027-01-01 19:50).** Round-three cohort `r3b`, offered families: all earlier ones plus `ckStage`, `ckFlow`, `ckFlowK`, `ckX`, `ckTeam` (built from the
sources committed with this amendment; later kernel versions get new names, so a queued job cannot pick up a changed library). Cells: 32B, 14B, 7B, 1.5B at
B=8 and 7B at B=32 and 64, 4K context; counts as in A7; three fresh starts per cell in the tuning job, each a new process. The full GPU gets the same candidates.
The MI325X v2 repair session is replaced: its B>=8 cells at 4K are covered by `r3b`, the batch-1 and 1K-context cells keep the v2 procedure (starts 3-5).
B=1 has no round-three kernel yet and keeps its round-two results.

**A9 (2027-01-01 20:52).** Final round-three cohort `r3c`: A8 plus `ckTeam2` (B=8, 32, 64) and `ckOne` (B=1, 4), same cells, counts and starts, and on MI350X also the
batch-1 cells (32B, 7B, 1.5B), the only GPU where batch 1 loses at half the CUs. `r3c` is the cohort reported as the result; `r3b` is reported separately and
never pooled with it. The MI350X r3b jobs B and C and the MI325X r3b job had not started and are replaced by `r3c`.

**A10 (2027-01-01 20:55).** Quality, sustained-power/energy, bandwidth-sensitivity and serving runs use the `r3c` choices, at full, 224/192 and half CUs, and replace the held
v1 jobs of the same kind, which never started. Serving takes batch-1 choices from v1 on MI300X and from `r3c` on MI350X. Its prefill budget is 8192 tokens (three starts),
plus one start each at 512 and 2048. An 8 s smoke run with v1 choices checks the serving runner first; it is not evidence.

**A11 (2027-01-01 21:46).** Cohort `r3d`: `r3c` plus `ckBig` (B=32, 64), registered after its isolated kernel result on MI300X and before any full-model data. MI300X: 7B at B=32 and 64, which
becomes the reported result for those two cells (the `r3c` runs of the same cells are kept and reported separately); B=8 stays `r3c`. MI325X: all cells, replacing its `r3c`
job, which had not started. The MI300X quality and serving runs take B=32 choices from `r3d`. MI350X joins only if its own `ckBig` or `ckHalf` result wins.

**A12 (2027-01-01 21:54).** The completed v1 analysis shows 160 CUs (53%, 20 per XCD) beating 152 (50%, 19 per XCD) on MI300X and MI325X in several cells, e.g. 7B B8 4K on MI300X +8.2% against +16.8%. The round-three
counts left 160 out. `r3d` therefore becomes the full round-three cohort for both gfx942 GPUs, all half-CU cells, at 304, 224, 160, 152 and 128 CUs; 160 and 152 are both reported as "about half",
always with the count named. This was fixed before any `r3d` data existed, but after seeing v1, r3b and the first r3c starts. MI300X r3b and r3c stay published as separate cohorts. Quality, sensitivity,
serving (224, 160, 152) and sustained runs (160, 152) use `r3d` choices on MI300X. This replaces A11's split. MI350X is unchanged (`r3c`).

**A13 (2027-01-01 22:51).** MI325X gets the same quality, serving, sensitivity and sustained-energy lanes as MI300X (A12), in one 8-GPU job after its `r3d` run, with `r3d` choices and batch-1 choices from its v2 session.

**A14 (2027-01-01 22:56).** MI350X cohort `r3e`: `r3c` plus `ckHalf` (B=8, gfx950) and `ckBig` (B=32, 64), registered after their isolated results and before any full-model data with them. Cells: 7B, 14B, 32B, 1.5B
at B=8 and 7B at B=32, 64; counts 256, 192, 128, 96; three starts. It becomes the reported MI350X result for these cells; batch 1 stays `r3c`. The MI350X `r3c` jobs A (32B B8) and C (7B B32, B64), 2 and 12
minutes old, are cancelled as superseded and no result from them is used. The other `r3c` cells stay published separately. Quality, sensitivity, sustained and serving runs take `r3e` choices.

**A15 (2027-01-01 23:48).** (1) Kernel development stops after round nine. With 40 GB of weights `ckWide` gains 1-2% on the two largest-M shapes at 152 CUs on MI300X and as much or more at 304, so it cannot lower the delay; it is not
registered. (2) Second session: starts 3, 4, 5 of the six half-CU cells with unchanged locks (`r3d` at 160 and 152; MI350X `r3e` at 192 and 128), in new jobs after the first session. Sessions are
analysed separately and together; a cell whose 5% verdict differs gets three more starts. (3) Extension cohort `ext`, same kernel set, counts full, 160 and 152 (MI350X: 192 and 128), three starts: 7B at 1K, 16K and 32000
tokens for B=1 and 8; 14B at B=1, 32, 64; 32B at B=32, 64. This replaces the mixed-kernel MI325X 1K cells.

**A16 (2027-01-01 23:51).** One 7B B64 start takes about 80 min on MI300X with the ablation arms, so `r3b` C timed out and the `r3d` C job cannot finish B64. MI300X 7B B64 is confirmed in six single-start jobs (starts 0-2 first
session, 3-5 second) with the S and T arms only, using the `r3d` lock. The extension uses S and T arms only and is split so that no job holds more than about 3 h of work. 32B at B=64 is dropped from the
extension (about 2 h per start by extrapolation from 7B).

**A17 (2027-01-02 00:21).** The 7B B8 cells at 16384 and 32000 tokens failed on MI300X and MI350X before any timing ("batch drift"): the runner capped a scheduler step at 32768 tokens, so the eight prompts were prefilled in groups and decode
was not at B=8. The cap becomes B x max length when the maximum length is above 8192; cells at 4096 and below keep the same value as before. The two cells rerun as step `ext2`; the failed roots are kept.

### A18 (added 2027-01-02 03:21, after seeing MI350X window lengths and no energy comparison)

The sustained runs use a fixed step count (1200 for 7B, 300 for 32B). On MI350X the full-GPU arms finish in 4.2 to 4.7 s, below the 5 s minimum, so 644300 has no valid T_F window (and no valid 32B full-GPU window at all).
Its data stay, rejected by the rule. New step `mi350x_r3e_sust2`: same arms, starts and blocks, 1800 and 450 steps. MI300X and MI325X windows are 5.3 s or longer at their measured step times and do not change.

### A19 (added 2027-01-02 03:22): missing store wait in the attention kernel

Found while reading the MI350X sensitivity runs: with a background load, T arms gave changing tokens. Cause: `at_lib.hip` with split > 1 publishes partial results and then increments a counter, and relied on a workgroup-scope fence to order the two.
The disassembly has no `s_waitcnt vmcnt(0)` between the stores and the atomic (gfx942 and gfx950), so the last workgroup can merge stale partials. The Codex projection kernels have the explicit wait.
Every T, X and A arm so far (v1 to r3e, ext) used this kernel; S, L, P, M, N and G arms use the stock attention. Without background load, 7574 of 7601 (arm, start) pairs over all arms repeat their tokens exactly; NLL passes. The effect on time is unknown until measured.

- Fix: one wait per wave before the barrier. `at0_lib.hip` keeps the old kernel for the comparison only.
- Test `racefix.py` (jobs `mi300x_race`, `mi350x_race`; 7B and 32B, B8): old and new kernel in one engine, random blocks (20), 60 steps, with no helper, arithmetic, cache and heavy memory helpers.
  The fix is accepted if the new kernel gives one token sequence at every count and level.
- After acceptance, the reported half-CU cells, quality, serving, sustained and sensitivity runs are repeated with the fixed kernel under the same locks (kernel choices do not change), as tag-suffixed new steps, and the fixed-kernel data are the reported data. The old data stay published as superseded.
- Pending jobs that would use the old kernel are cancelled before they start.

### A20 (added 2027-01-02 03:50, after the first results of the A19 test, before any repeat data)

- A19 result so far (MI300X and MI350X 7B at every count, MI300X 32B full): the new kernel gives one token sequence in 20 of 20 trials at every level. The old one gives up to 18 (MI350X, 128 CUs, arithmetic helper) and 2 (MI300X, 160 and 152).
  Paired cost of the wait without load: 0.00% to +0.35%; the cost at the half count minus the cost at full is at most 0.1 points.
- Reported cohort: tag `r3f` (`gen_fix.py`). Same locks, fixed kernel, arms S and T, starts 3-5 (session one) and 6-8 (session two), each start of MI300X and MI350X in its own job. Cells: 4096 tokens; 7B B1/8/32/64, 32B B1/8, 14B B8, 1.5B B8.
  A cell is reported from all six starts. If the sessions give different 5% verdicts, three more starts are added.
- Serving (now also chunk budgets 256 and 1024), quality, sustained (longer windows, A18) and sensitivity are repeated. Sensitivity is read against the no-helper level as well, because the arithmetic helper is not a stable baseline at 128 CUs on MI350X.
- The MI300X and MI350X extension and the L, P and A ablation arms keep the old kernel; the measured cost bounds the effect. MI325X extension runs with the fixed kernel.
- Running old-kernel jobs whose data this replaces are stopped: 644208-644210, 644278, 644299, 644384; pending 644388 and 644441 are replaced.

### A21 (added 2027-01-02 04:21)

- 644404 (MI350X 14B B32): GPU memory fault in vLLM's stock attention kernel (`_fwd_kernel`) at 00:48, after the warmups of all arms. 644403 (MI350X 14B B64): no output after 00:23, while timing 5120x5120 B64 candidates at 128 CUs; no error text. Both stayed RUNNING until the limit or my cancel.
  Cause unknown for both. No other job of the campaign shows a memory fault. Data kept; no confirmation trial exists in either.
- Second attempt as `mi350x_ext_c2` (tune and three starts) and `mi350x_ext_d2` (three starts, existing lock), fixed attention kernel, one step per start and a time limit per step, so that a hang costs one step. If a fault or hang repeats, the cell is reported as failed with the evidence.
- `stall.py` flags running jobs without new output for 15 minutes.

### A22 (added 2027-01-02 05:20, after seeing MI325X sensitivity starts 0 to 2)

In three of six MI325X sensitivity starts (7B starts 0 and 1, 32B start 2, at 152 and 160 CUs) every helper level slows the decoder, the arithmetic helper most (2 to 3.3 times); the other starts are clean. This is the signature of two queues on one hardware pipe.
`stream_for` only guarantees that the helper and the decoder do not share a pipe with the async-copy stream, not with each other. Rule, applied to all GPUs: reject a (start, count) whose arithmetic level is at least 1.5 times its no-helper level. Rejected starts stay in the data and are listed in `sensitivity.json`.

### A23 (added 2027-01-02 05:51)

Both second attempts of A21 failed at the same point as the first, on other nodes, so the failures are deterministic.
- 14B B32 (644775): the fault comes when the run first replays vLLM's own startup graph (arm N_F, diagnostic only), after the warmups of all other arms. Hypothesis: the startup graph points at memory that was released. Alternative: one of our kernels wrote outside its buffers.
- 14B B64 (644774): hang while screening 5120x5120 B64 candidates at 128 CUs, after the same candidates ran at 256 and 192. Hypothesis: one candidate deadlocks at that count.

`diag14b.py` tests both, with a time limit per step: the startup graph with stock kernels only (a fault there clears our kernels), and every B64 candidate alone with its name printed first. The same job runs 14B B32 start 0 without N_F (`confirm.py --no-native`).
This is a diagnosis, not a third attempt of the same step; no arm that enters a reported number changes.

### A24 (added 2027-01-02 06:17): kernel work reopened at the user's request

Question: why does half the compute cost more on AMD than on the B200 (+3.7 to +7.4% at 72 of 148 SMs), and can better kernels close the gap? This ends the freeze of A15. New kernels form a new cohort (tag r4); r3f stays as published.

Observation: reads alone, without arithmetic, fall from 7.0 to 6.2 TB/s on MI350X (256 to 128 CUs) and from 4.9 to 4.6 on MI300X (304 to 152); the B200 keeps about 7.3 TB/s at 72 SMs.
Hypothesis H1: each outstanding miss holds an L1 line, so a CU cannot have more than 32 KB in flight, and bandwidth per CU is at most 32 KB / loaded latency. Prediction: at few CUs the bandwidth per CU saturates near that value however many waves or loads are used.
Hypothesis H2: a prefetch into L2 that does not hold L1 lines (scalar loads, atomics) raises the reads at half the CUs.
`pf_probe.py` tests both at 16, 64, half, near-half and all CUs. Atomics may mark weight pages dirty, so they are for diagnosis; a production kernel would use scalar loads.

14B B64 on MI350X: the hang is in stock hipBLASLt solution 17547 (5120x5120, B64) at 128 CUs, the first candidate of the diagnosis (644841). It is in none of our locks and no kernel of ours is involved. 14B B32: the startup graph with stock kernels passed, so the fault needs our variants or the higher number of captures; still open.

### A25 (added 2027-01-02 06:20): placement at 152 CUs

152 CUs are 19 per XCD and cannot be split evenly over the shader engines, 160 are 20. Losing 5% of the CUs from 160 to 152 costs 3 to 8 points of delay at 7B, more than the lost compute.
Hypothesis H3: the dispatcher hands workgroups out per shader engine, so with one group per CU and uneven engines some CUs get two groups and others none.
`place_probe.py` records where n groups land on n CUs for every way of spreading the uneven CU, and times reads for each. If a placement of 152 is better, it becomes an arm of cohort r4 (the count stays 152, only the chosen CUs change).

### A26 (added 2027-01-02 06:22): read-limit results and the near-memory probe

MI350X probe (644867), best read at 16 / 64 / 128 / 192 / 256 CUs: 1.09 / 3.77 / 6.47 / 7.33 / 7.23 TB/s.
- H1 supported, not proven: touching 4 bytes of each 128 B line is no faster than reading the line (6.54 against 6.47 at 128), so the limit per CU is the number of lines in flight. That the L1 is the structure that holds them is inferred from its size (32 KB) and the latency, not observed.
- H2 refuted: the scalar path reaches 18 GB/s per CU at 128 CUs, against 50 for vector loads, and prefetching through it cuts reads to 1.9 TB/s. Atomics do not help either (2.2).
- The earlier ceiling (6.20 at 128) was low: a deeper window reads 6.47. So reads alone lose about 12% from 192-256 to 128 CUs.
With a fixed number of lines in flight, bandwidth rises only if latency falls. Hypothesis H4: memory stacks near a die answer faster, and 4 KB pages are spread over the stacks in a fixed pattern.
`loc_probe.py` maps latency per die and page position, tests whether the map repeats in separate memory, and compares reads of near, far and mixed pages. If near pages are clearly faster at half the CUs, a kernel that gives each die its near pages is worth writing.

### A27 (added 2027-01-02 06:48): what the placement probe showed, and the next tests

- **H3 confirmed (MI300X 644871, MI350X 644872).** When the shader engines of a die have unequal numbers of CUs, n groups use fewer than n CUs: 152 groups on 152 CUs (5, 5, 5, 4 per die) land on 144, eight CUs get two groups, in every rotation. Reads with one group per CU then drop to 3.97 TB/s, against 4.99 at 160 and 4.84 at 128 (even). The same happens at 136, 144, 168 and 176, and at 112, 120, 136 and 144 on MI350X. 128 and 192 of MI350X are even and not affected.
- This explains two older facts: the tuner had chosen kernels for 128 groups at 152 CUs for most MI300X projections, and tuning gave nearly the same delay at 128 CUs as at 152 on MI300X and MI325X at B8 to B64.
- So the MI300X and MI325X results at 50% describe an uneven split. 128 CUs (42%) and 160 (53%) are the meaningful neighbours.
- **H4 refuted on MI350X (644876):** near, far and mixed pages read at the same speed, and the page map repeats only weakly (correlation 0.33) between two buffers. Die 0 has about 35% longer idle latency than the others.
- **H1 on MI300X (644868):** 152 CUs 4.87, 160 5.00, 304 5.03 TB/s for the best pattern; line touches equal full reads again.

Next: (a) 152 CUs as six dies of 20 and two of 16, where each die is even (`culib.mixed`), with kernels that hand out work dynamically; (b) `die_probe.py`: whether the slower die 0 finishes its equal share late, which would hold back every evenly partitioned kernel; (c) Codex round 10 (ckPre). If (a) helps, cohort r4 uses that placement at 152 and adds 128 CUs as a reported count.
14B B32 on MI350X: start 0 without N_F completed (644841), so the fault comes from replaying vLLM's startup graph after our variants. The cell is rerun with `--no-native`; N_F is a diagnostic arm and enters no reported delay.

### A28 (added 2027-01-02 07:10): round 10 results and a correction

- Per-die timing under load (644893, 644894): with equal shares the dies finish within 0.2% of each other on MI300X and within 3% at 128 CUs on MI350X (up to 10% at 256). **The "slow die 0" of A27 is withdrawn.** It came from an idle-latency probe whose mask covered one die only; the per-die test shows that such a mask does not confine work to that die. All campaign masks cover every die, so no other result depends on this.
- ckPre (Codex round 10): every output passed the FP64 check. It is the fastest kernel for 27648x5120, 18944x3584, 5120x5120 and 3584x4608 at 128 to 152 CUs on MI300X (27648x5120: 79.4 to 76.6 us at 152), and for six of eight shapes at 128 CUs on MI350X, by 1 to 6%.
- The mixed placement at 152 CUs (152m) gives no gain with the present kernels: the best ones use 128 groups anyway. 128, 152 and 152m are equal within 2% for every shape.
- MI350X, 5120x55296 at 128 CUs: three independent kernels stop at 105 us (5.40 TB/s); the plain read needs 87.5 us.

Next: ckDyn (round 11, dynamic tickets), and an ingredient-removal diagnostic (round 12). Cohort r4 then retunes at full, 160, 152 and 128 (MI300X, MI325X) and at full, 192, 160 and 128 (MI350X) with every kernel offered at every count, the full GPU included.

### A29 (added 2027-01-02 07:35): what limits the half-CU kernels

Ingredient removal on the two dominant 32B shapes (644916 MI350X, 644917 MI300X), with real-size weights in a captured graph:
- **MI300X: reads alone take the same time at 128 CUs as at 304** (5120x55296: 133.3 and 133.4 us; 27648x5120: 64.8 and 69.9). The best kernels need 151.7 at 128 and 140.6 at 304. The hardware therefore does not impose the loss at 42 to 53% of the CUs for these shapes; the kernels do.
- **MI350X: reads alone take 95.9 us at 128 CUs against 83.1 at 256 (+15%)**, and 49.4 against 45.2 for 27648x5120 (+9%). The best kernels need 104.5 and 57.4. With perfect kernels at both counts a projection delay of roughly 9 to 15% would remain.
- The arithmetic (MFMA) is not a limit: removing it saves at most 1 us on MI350X at 128 CUs. Removing the reads of the input vector X saves the most of any single part (2.8 and 5.4 us); all consumer work together 10.1 and 9.1 us.
- The plain-read ceiling used in A26 to A28 (6.47 TB/s, 87.5 us) came from one long launch over 4 GB. Inside a graph, with one launch per projection, the same reads reach 5.9 TB/s (95.9 us). The latter is the relevant bound.
- ckDyn (dynamic tickets) is correct but slower than ckTeam2 and ckPre at 128 to 160 CUs. It wins only for 5120x55296 and the LM head on the full MI300X. It stays in the candidate list for every count.
Next: Codex round 13 (ckLean): less X traffic, no pipeline restart between blocks. Then cohort r4.

### A30 (added 2027-01-02 07:53, before any r4 data): cohort r4

- **Round 13 (ckLean), MI300X (644930, 644931), all outputs correct.** At 128 CUs: 5120x55296 148.4 us (before 151.7), 3584x37888 72.2 (77.0), 5120x5120 16.6 (17.1), LM head 393 (404). At 160: 144.5 (148.5) and 382 (393) for 5120x55296 and the LM head. The full GPU gains less: 139.8 (140.6) and 376 (392). ckPre stays best for the wide-K shapes.
- **Cohort r4:** fresh tuning of 7B B8/B32/B64, 14B B8, 32B B8 and 1.5B B8 at 4096 tokens with every kernel offered at every count, the full GPU included. Counts: full, 160, 152, 128 on MI300X and MI325X; full, 192, 160, 128 on MI350X. Three starts per cell, 10 randomized blocks, arms S and T, no N_F arm.
- Primary result: tuned delay T_n/T_F at 160 and 128 (MI300X, MI325X) and at 128 (MI350X). Also reported: absolute T_n against the r3f value, because a faster full GPU can hide a faster half.
- The statistics and pass rule are unchanged. If a kernel from a later round improves a dominant shape by more than 2%, a further cohort follows; r4 is published either way.

### A31 (added 2027-01-02 08:22): r3f is final; first r4 result

- **r3f statistics are final** on all three GPU types (six starts in two sessions for the 7B B1/B8/B32/B64, 14B B8, 32B B1/B8 and 1.5B B8 cells at 4096 tokens; three starts for the MI325X extension cells). Between the sessions no cell changes from pass to fail or back. Four cells change between inconclusive and pass or fail: MI300X 14B B8 at 152, MI325X 1.5B B8 at 152, MI350X 14B B8 and 32B B8 at 192. The pooled verdict is used and no starts are added. Per-session tables: `session_A.txt`, `session_B.txt`.
- **MI300X 32B B32** has two starts with the attention kernel from before the A19 fix (+9.4% at 160, +14.7% at 152) and one with the fixed kernel (+10.4%, +16.8%). They are not pooled. Two more starts with the fixed kernel run as `ext_g`.
- The other extension cells in `*_cut_ext` were measured with the attention kernel from before the fix, except MI350X 14B B32 (fixed kernel).
- **First r4 cell, MI300X 7B B8, 3 starts:** +5.9% at 160, +7.5% at 152, +8.2% at 128 (r3f: +6.4% and +11.0% at 160 and 152). Tuning data for 32B B8: +1.5%, +3.9%, +3.7%; confirmation is running.
- Attention takes the same time at 128 and 304 CUs for 7B B8 (25.7 us), so the remaining 7B delay is in the projections. Codex round 14 (ckLean2) targets the wide-K and small shapes.

### A32 (added 2027-01-02 08:51): r4 progress and round 15

- **MI300X r4, tuned half against tuned full, at 160 / 152 / 128 CUs:** 32B B8 +1.3 / +3.3 / +3.2% (2 starts so far; r3f +3.4 / +6.4); 1.5B B8 +1.0 / +2.3 / +2.3% (3 starts; r3f +0.8 / +3.1); 7B B8 +5.9 / +7.5 / +8.2% (3 starts; r3f +6.4 / +11.0); 7B B32 +3.6 / +11.0 / +10.5% (1 start; r3f +2.5 / +11.0, no new kernel for this batch size).
- **ckLean on MI350X (644932), all correct:** 5120x55296 101.4 us at 128 (before 104.5), 93.1 at 160, 87.5 at 192; LM head 274 at 128. No gain on the wide-K shapes, where ckTeam2 stays best.
- The r4 output quality check at 160, 152 and 128 CUs runs on 7B and 32B B8 with the same pass rule as before.
- Codex round 15 (ckLeanB) applies the ckLean design to B=32 and B=64, which now have the largest losses.

### A33 (added 2027-01-02 09:12): MI300X r4 at B=8 is complete; B=32 and B=64 need a diagnosis

- **MI300X r4, 3 starts per cell, at 160 / 152 / 128 CUs:** 32B B8 +1.4 / +3.3 / +3.2%; 14B B8 +1.8 / +2.8 / +2.5%; 7B B8 +5.9 / +7.5 / +8.2%; 1.5B B8 +1.0 / +2.3 / +2.3%; 7B B32 +3.6 / +10.8 / +10.6% (intervals in the analysis files when published). B200 at 72 of 148 SMs: 32B +4.0, 14B +3.7, 7B +5.1, 7B B32 +4.8.
- **MI350X r4 so far, at 192 / 160 / 128:** 32B B8 +2.6 / +8.8 / +17.7% (2 starts; r3f +4.7 and +20.0 at 192 and 128); 7B B8 +4.7 / +8.1 / +16.1% (3 starts; r3f +9.4 and +17.7).
- **Where the delay is:** the sum of tuned projection times explains all of it on MI300X (7B B8: +0.38 of +0.42 ms; 32B B8: +1.05 ms against +0.80 ms measured). Attention and the rest of the step do not change with the CU count. On MI350X attention adds 0.24 ms of the 2.4 ms for 32B.
- **ckLean2 (644957, 644958), correct:** 27648x5120 73.8 us at 128 and 73.1 at 304; best or equal for 5120x5120, 5120x7168 and 3584x37888 at 160. It joins the candidates in the next cohort (r5).
- **ckLeanB (644969), correct but rejected on speed:** slower than the existing kernels in every main B32 and B64 case. Round 16 is an ingredient removal study for B32 and B64.

### A34 (added 2027-01-02 09:20): the B=32 and B=64 loss on MI300X is the delivery of X

Ingredient removal (644973), 7B shape 3584x37888, from 304 to 128 CUs:
- Reads of W alone: 65 to 75 us at B=32, 67 to 70 us at B=64. Arithmetic alone: 23 and 44 us at 128 CUs, and it overlaps with the reads.
- The full kernel: 69 to 101 us (B=32) and 87 to 133 us (B=64). Without the reads of X: 81 and 94 us at 128 CUs. X therefore costs 20 and 40 us at 128 CUs, and 0 and 12 us at 304.
- Likely cause: these kernels read 32 or 64 lines of X for every 128 lines of W. Reusing each X window over 1024 or more rows would cut that to 3 to 6%. Codex round 17 (ckWideB) builds this.

### A35 (added 2027-01-02 09:24): r4 quality data for 7B lost and repeated

The raw file `quality_7B_B8.jsonl` of job 644966 was overwritten after the run by a wrong call of `quality_table.py` (the raw file was given as the output path). No number from it was used. The check is repeated unchanged as `mi300x_r4_qual7`. The script now refuses an output path that does not end in `.json`. The 32B file of the same job is not affected.

### A36 (added 2027-01-02 09:36): ckWideB is the first new-design kernel that helps at B=32 and B=64

- **ckWideB (644977, MI300X), all outputs correct,** holds each X window in registers and sweeps it over the rows of a wave. At 128 CUs against the best other kernel: 3584x37888 89.7 (98.5) at B=32 and 114.9 (116.3) at B=64; 18944x3584 47.9 (49.3) and 62.5 (66.7); LM head 328 (383) and 421 (497). At 160 CUs: 76.7 (84.4) for 3584x37888 at B=32. At 304 CUs it wins only the LM head.
- The best configuration is set by how the rows divide among the waves: up to 12% of the wave time is idle. Round 18 removes this by splitting the remaining rows along K inside a group.
- **r4 output quality (MI300X, 7B and 32B at B=8, full, 160, 152, 128 CUs): pass.** Mean loss change at most 0.0012 (limit 0.01). The strict logit gate, which is reported but is not the pass rule, passes 1 or 2 of 4 cases (FP32 control 2 and 3 of 4).
- Next cohort r5: all kernels including ckLean2, ckWideB and round 18, offered at every count.

### A37 (added 2027-01-02 09:43): MI350X results of rounds 14 to 17

- **Ingredient removal at B=32 and B=64 (644974):** same picture as on MI300X. Delivery of X costs 16 us (B=32, r32l8w8p4) and 21 us (B=64, r16l16w8) of the 128-CU time of 3584x37888. W reads alone take 50.7 us at 128 CUs against 43.6 at 256 (+16%) in the B=32 kernel, 58.2 against 51.1 (+14%) in the B=64 kernel.
- **ckWideB (644978), all correct,** at 128 CUs against the best other kernel: 3584x37888 58.9 (64.8) and 67.9 (70.9) at B=32 and B=64; 18944x3584 32.7 (34.5) and 40.0 (41.0); LM head 222.6 (238.6) and 249.4 (278.3). At 256 CUs it also wins the LM head (165.3 against 180.4, 188.9 against 202.3), so the full GPU gains there too.
- **ckLean2 (644959), B=8:** small gains (3584x37888 51.9 against 52.2 at 128; 43.2 against 44.3 at 256). The wide-K shapes do not improve at 128 CUs (27648x5120 57.2 with ckTeam2, 58.1 with ckLean2).
- ckLeanB (644970) is not the fastest on MI350X either, except for 3584x3584 at B=64, where it ties with ckBig.

### A38 (added 2027-01-02 09:53, before any r5 data): round 18 and cohort r5

- **Round 18 (644983, MI300X), all outputs correct.** ckWideB2 (balanced rows) is faster than ckWideB only for the LM head at 160 CUs (297.9 against 306.9 us at B=32, 354.2 against 363.1 at B=64) and about equal for 18944x3584. It loses for 3584x37888. ckLean3 (B=8) does not beat ckPre or ckLean2. All stay in the candidate list.
- **Cohort r5:** fresh tuning and three starts, arms S and T, 4096 tokens, every kernel offered at every count including the full GPU. Cells: 7B B8, B32, B64; 14B B8, B32; 32B B8, B32; MI325X also 1.5B B8. Counts as in r4. Statistics and pass rule unchanged.
- r4 stays published as its own cohort and is not pooled with r5. The r5 result is the headline where both exist.
- **MI325X:** the r4 job (644944, never started) is cancelled and replaced by r5, because the single node is not free before 2027-01-03 and r5 includes the newer kernels.

### A39 (added 2027-01-02 10:01): r4 statistics published; clocks

- r4 statistics (`*_cut_r4/analysis.txt`), three starts per cell except 7B B64 (one so far on each GPU type). MI300X passes the 5% reference at 128 CUs (42%) for 14B, 32B and 1.5B at B=8. 7B at B=8 fails at 160 and below.
- **Clocks on MI300X are not equal between CU counts.** Mean core clock, full against 128 CUs: 1245 and 1300 MHz for 32B B8, 1564 and 1626 for 14B B8, 1766 and 1870 for 7B B8, 1546 and 1744 for 7B B32, 1412 and 1655 for 7B B64. With fewer CUs active the chip runs each CU 4 to 6% faster at B=8 and 13 to 17% faster at B=32 and B=64. This is how the GPU behaves in service (no clock was set), but the delays are not clock-matched, and the clock gate fails on MI300X. On MI350X the clocks are within 1% for B=8 and within 4% for all cells.
- Round 18 on MI350X (644984), all correct: ckWideB stays the best large-matrix kernel at 128 CUs; ckLean3 is the best for 18944x3584 at B=8 (30.8 us against 31.6).

### A40 (added 2027-01-02 10:21, before any r5b data): the full-GPU baseline must be the best known

- **Finding:** in the first start of MI350X 7B B32 in r5 the standard kernels match r4 (6.24 ms), but the tuned full GPU takes 5.20 ms against 5.10 ms in r4. The new tuning picked a worse combination for the full GPU. That makes the r5 delay (+16.2% at 128) look better than it is: against the r4 full GPU it would be about +18%. The step itself did get faster at 128 CUs (6.04 against 6.29 ms).
- **Rule from now on:** for each cell with two tunings (r4 and r5), one selection run (`confirm.py --also`, start 90) measures both choices head to head at every CU count, the full GPU included. `duel.py` keeps the faster one at each count. Three fresh starts (3, 4, 5) then confirm the merged lock: **cohort r5b, which replaces r5 as the headline.** Selection data are not used in the result.
- r5 is published as measured, with this warning. MI325X has only one tuning with the new kernels; its full-GPU time will be compared with r3f before it is used.
