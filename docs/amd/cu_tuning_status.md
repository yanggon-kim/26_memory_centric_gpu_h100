# CU tuning campaign: status

Machine-readable queue: [cu_tuning_queue.json](cu_tuning_queue.json) (rebuild with `python3 scripts/amd/cu_tuning/status.py`).
Design: [cu_tuning_design.md](cu_tuning_design.md). Results will be in `cu_tuning_results.md`.

## GPU types visible to the project

| GPU | Partitions | CUs | State |
|---|---|---|---|
| MI300X | `mi3001x`, `mi3008x` | 304 | P0 done, tuning |
| MI350X | `mi3501x`, `mi3508x` | 256 | P0 done, tuning |
| MI325X | `mi3258x` (one 8-GPU node) | 304 | one job pending, node held by 12 h jobs |
| MI210, MI250 | `devel`, `mi2101x`, `mi2104x`, `mi2508x` | 104 / 104 per die | excluded by the owner (2027-01-01) |

## P0 facts

- Placement: mask readback and physical markers match the intended CUs exactly at every site in replayed graphs (MI300X 304/152, MI350X 256/128;
  jobs 643728, 643727). HIP execution contexts also work; masks are used because they allow balanced placement.
- Backends, both types, B8: every projection goes to hipBLASLt (`wvSplitK` only takes B ≤ 5), attention is vLLM's `paged_attention_rocm`.
- A queue that shares a hardware pipe with vLLM's output-copy stream slows each launch about 15x. All arms avoid such queues (design A1).
- 32B B8 on MI300X runs at the 750 W board limit, so clocks differ between CU counts. The clock gate is expected to fail there.

## Failed or discarded acquisitions (kept under `$WORK/results_amd/`)

| Job | Why |
|---|---|
| 643726 | assertion: 228 CUs is not a multiple of 8 |
| 643748, 643749, 643753, 643754, 643756, 643757 | stream selection unsound (A1); kernel screens usable as pilots only |
| native rows of `read`/`fma` in 643727, 643728 | timed on the wrong stream handle |

## Resume

    cd scripts/amd/cu_tuning && ./submit.sh <name> <partition> <HH:MM:SS> lanes/<file>.txt

## Checkpoint 2027-01-01 18:55

- Half-CU delay is now the main target (A6). Three Codex kernels (`ckWave`, `ckStage`, `ckSlice`) are built and queued for `kbench.py` (jobs 643937-643940).
- MI350X has three starts on 11 cells. MI325X v1 has 10 cells with three starts; its repair session (643915) follows. MI300X has one or two starts on three cells.
- Held on purpose until the new kernels are judged: serving, sustained and second-session jobs, and four MI300X confirmation/quality jobs (queue space).
- Sensitivity helper fixed and checked on both architectures (A5). On MI300X the arithmetic control costs about 8%, so memory levels are read relative to it.
- MI350X streaming reads: 6.17 TB/s at 256 CUs, 5.68 at 128, 4.37 at 96.

## Finding 2027-01-01 19:00: lane-to-address mapping sets the half-CU projection cost

`ckDiag` reads W with the traversal of a projection kernel and no arithmetic (jobs 643944 MI300X, 643945 MI350X; TB/s, best grid and window).

| mapping of one 16-byte vector load | MI300X 304 / 152, 5120x55296 | 27648x5120 | MI350X 256 / 128, 5120x55296 | 27648x5120 |
|---|---|---|---|---|
| one row, 1 KB contiguous | 4.93 / 4.44 | 4.51 / 4.45 | 7.00 / 6.20 | 6.49 / 5.83 |
| 4 rows, 256 B runs | 4.87 / 4.61 | 4.78 / 4.15 | 6.93 / 5.50 | 6.39 / 4.02 |
| 4 rows, neighbouring lanes on different rows | 4.75 / 3.59 | 4.29 / 2.57 | 6.86 / 4.17 | 5.25 / 2.74 |
| 16 rows, neighbouring lanes on different rows | 3.64 / 2.35 | 1.00 / 1.01 | 4.45 / 2.49 | 1.08 / 1.09 |
| best library kernel, with arithmetic | 3.85 / 3.52 | 3.73 / 3.39 | 6.69 / 4.70 | 6.11 / 4.63 |

The MFMA operand layout wants neighbouring lanes on different rows, which is the slow mapping; a full GPU hides it, half the CUs cannot.
Round three therefore loads contiguously and transposes inside the CU. First Codex round (`kb_r1`, jobs 643937-643940): all outputs pass the FP64 check;
`ckStage` beats the library at full CUs on MI300X (5120x55296: 131.0 against 149.3 us) but not at half, and nothing beats it on MI350X.
The `reqgen` sweep is a lower bound on attainable bandwidth: `ckDiag` reads faster at several counts.

## Finding 2027-01-01 19:20: what the remaining projection time is made of

`ckDiagF` removes one piece of the round-three kernels at a time (jobs 643961 MI300X, 643962 MI350X, B=8, us):

| kernel, shape, CUs | complete | no MFMA | no transpose | no X loads | weight read only | best library |
|---|---|---|---|---|---|---|
| F1, 5120x55296, MI300X 152 | 152.8 | 143.2 | 142.2 | 136.3 | 129.6 | 161.3 |
| K32, 27648x5120, MI300X 152 | 86.3 | 84.4 | 77.4 | 70.2 | 63.5 | 84.3 |
| Fpair, 5120x55296, MI350X 128 | 117.3 | 117.9 | 114.4 | 105.5 | 102.6 | 120.0 |
| K16, 27648x5120, MI350X 128 | 77.7 | 78.5 | 77.4 | 58.7 | 57.7 | 61.4 |

Arithmetic is nearly free. Re-reading the activations X for each small group of rows is the largest removable cost, so the next kernels share one X load
among many more rows and split wide matrices over K across workgroups.
Integration smoke (r3a, 7B B8, tuning trials only): MI300X 5.34 ms full and 5.90 ms at 152 CUs (round two confirmed: 5.85 and 6.87); MI350X 3.90 and 4.89 ms.

## Checkpoint 2027-01-01 19:35

- Round four (`ckX`, X shared by 128-256 rows; MI300X jobs 643980, 643982) is correct but does not beat round two at 152 CUs (5120x55296: 160 against 156 us;
  3584x37888: 83 against 75). Lower X traffic alone is not enough. Coarse work blocks per CU and serial stalls are the next suspects, both unproven.
- B=32 and B=64 (jobs 643984, 643985): at 152 CUs `ckX` beats the library on 5120x55296 (184 against 195 us, 252 against 288), the library keeps every wide shape.
- r3a full-model smoke (7B B8, one start each) finished on MI300X and MI350X; see the queue file. MI350X round-four runs wait behind other users' jobs.

## Checkpoint 2027-01-01 19:52

- `ckTeam` (round five, MI300X jobs 643991, 643993; B=8, FP64 check passed): 5120x55296 144.7 us and 27648x5120 79.8 us at 152 CUs (library 164.7 and 84.6).
- Cohort r3b: MI300X A and B running (643998, 644000), C queued; MI325X 644004 after v1; MI350X 643999, 644001, 644003 queued behind other users' jobs.
- v1 three-start cells: MI325X 10, MI350X 13, MI300X 3 (its remaining confirmations are running).

## Checkpoint 2027-01-01 20:25

- MI350X v1 quality (643866; 14B/32B/7B at B=8, 32B/7B at B=1; 32 WikiText-2 sequences each): every arm passes the NLL rule (|mean change| <= 0.0013 nat/token, limit
  0.01), FP32 reference included. The strict logit gate fails for many tuned arms and equally for FP32, so it does not separate kernels from rounding noise.
- r3b tuning trials, half against full: MI300X 32B B8 22.90 / 21.54 ms, 7B B8 5.80 / 5.14, 7B B32 8.94 / 7.64; MI350X 32B B8 18.04 / 14.11.
- Added `energy.py` and `quality_table.py`. Round-six kernel benchmarks are queued on MI300X and MI350X (644033-644038).

## Checkpoint 2027-01-01 20:52

- Round six (`ckTeam2`, `ckOne`; MI300X jobs 644033, 644035, 644037; all outputs pass the FP64 check). B=8 at 152 CUs, us: 5120x55296 140.3 (library 165.4),
  27648x5120 77.5 (84.1), 3584x37888 72.9 (94.7), 18944x3584 40.9 (45.6; `ckFlowK` 38.2). `ckOne` does not help MI300X, where batch 1 loses nothing at half.
- r3b, 7B B8 MI300X, three starts: 5.30 ms full, 5.86 at 152 CUs, +10.6% [9.9, 11.4]; greedy tokens equal stock in 30/30 trials.

## Checkpoint 2027-01-01 21:22

r3b confirmation, half against the full GPU with the same kernels (hierarchical 95% interval; starts):

| cell | GPU | full ms | half ms | delay | starts |
|---|---|---|---|---|---|
| 7B B8 | MI300X | 5.30 | 5.86 | +10.6% [9.9, 11.4] | 3 |
| 14B B8 | MI300X | 11.25 | 11.95 | +6.3% [6.1, 6.7] | 1 |
| 32B B8 | MI300X | 21.65 | 22.88 | +5.7% [5.4, 6.0] | 1 |
| 7B B32 | MI300X | 7.69 | 8.92 | +16.0% [15.7, 16.9] | 1 |
| 32B B8 | MI350X | 14.02 | 17.99 | +28.3% [27.7, 28.6] | 3 |

r3c runs on MI300X (A, B). Round seven (`ckBig`, B=32/64) is queued for `kbench.py` (644152, 644153) and is not in r3c.

- Round six on MI350X (644034, 644036, 644038; all outputs pass). At 128 CUs, B=8: 5120x55296 112.6 us (library 120.7), 27648x5120 57.8 (61.5), 3584x37888 57.1 (58.8),
  18944x3584 31.3 (34.3). No useful gain at B=1, and the library wins 7 of 8 wide cells at B=32/64. Codex round eight targets MI350X at 128 CUs (`ckHalf`).

## Checkpoint 2027-01-01 21:46

- Round seven (`ckBig`, MI300X job 644152, outputs pass). B=32 at 152 CUs, us, library -> ckBig: 3584x37888 100.3 -> 88.9, 18944x3584 58.6 -> 54.8, 3584x4608 22.6 -> 15.0,
  3584x3584 17.4 -> 11.4, 5120x55296 191.1 -> 178.2; the library keeps 27648x5120 (88.0 against 91.7). B=64: ckBig wins 5120x55296 (257.8 against 288.7), 27648x5120 (120.3 against 128.1)
  and both small shapes (26.7 against 31.5, 16.9 against 21.9); the library keeps the two 7B wide shapes (108.1, 69.7).
- r3c, 7B B8 MI350X, one start: 3.86 ms full, 4.67 at 128 CUs, +21.1% [20.4, 21.4]. Round eight (`ckHalf`) queued as 644177.

## Checkpoint 2027-01-01 21:53

- Serving runner smoke (MI300X 644122) finished in 7 min without error, all four loads and six arms; not evidence. The real serving runs stay queued.
- r3c, half against full with the same kernels: 7B B8 MI300X +9.4% [8.9, 9.9] (1 start; greedy tokens differ from stock, quality run queued), 7B B8 MI350X +21.0% [20.5, 21.3] (2 starts).
- r3b, 2 starts, MI300X: 14B B8 +7.2% [6.2, 7.8], 32B B8 +6.1% [5.5, 6.7], 7B B32 +16.4% [15.9, 16.8].
- All MI300X v1 confirmation jobs are finished (643809, 643815 last).

## Checkpoint 2027-01-01 21:54

- Full analysis (10,000 bootstrap draws, devel job 644198) of v1: MI300X 13 cells and MI350X 13 cells, all with three starts; published in `results_published/amd_20270101_*_cut_v1/`.
  MI325X v1 is still running (7B B64 at two starts, some refinement counts at one or two).
- A12: 160 CUs added for gfx942, cohort `r3d` widened, MI300X follow-up jobs replaced before they started.

## Checkpoint 2027-01-01 22:23

- MI325X v1 (643800) COMPLETED, 05:17:20; analysis in `results_published/amd_20270101_mi325x_cut_v1/`. MI325X r3d (644206) running.
- MI300X r3b, three starts, 152 CUs against full: 1.5B B8 +3.7% [3.5, 3.8], 32B B8 +6.2% [5.6, 6.7], 14B B8 +7.4% [6.2, 7.9], 7B B8 +10.6% [9.9, 11.4], 7B B32 +16.1% [15.5, 16.8].
  Published; 7B B64 (644002) is still running and is missing from that analysis.
- r3c: round-six kernels do not improve 32B or 7B B8 on MI300X in the full model (+6.6%, one start; +10.0%, three starts). In-model the 5120x55296 best is 149 us against 140 isolated.
  `mi300x_env1` / `mi350x_env1` (644225, 644226) repeat the isolated benchmark with 40 GB of weights and with a 512-byte offset.
- r3d, tuning only, 7B B8 MI300X: 5.24 ms full, 5.56 at 160 CUs (+6.1%).

## Checkpoint 2027-01-01 22:51

Delay against the full GPU with the same kernels:

| cell | GPU | cohort | 53% (160) | 50% | 42% (128; MI350X: 96 = 38%) | starts |
|---|---|---|---|---|---|---|
| 1.5B B8 | MI325X | r3d | +3.0% [2.5, 3.3] | +6.7% [6.2, 7.0] | +5.4% [5.1, 6.0] | 3 |
| 7B B8 | MI325X | r3d | +7.7% [6.8, 8.1] | +12.2% [11.0, 12.5] | +12.6% [11.5, 13.0] | 1 |
| 7B B8 | MI300X | r3d | +5.6% [4.3, 6.2] | +10.3% [9.0, 10.9] | +11.0% [9.7, 11.5] | 1 |
| 14B B8 | MI300X | r3c | - | +5.4% [5.1, 6.1] | +3.7% [3.3, 4.1] | 1 |
| 32B B8 | MI300X | r3c | - | +6.6% [6.5, 7.1] | +7.4% [7.1, 7.7] | 2 |
| 7B B32 | MI300X | r3c | - | +15.0% [14.3, 15.4] | +15.2% [14.7, 15.8] | 1 |
| 1.5B B8 | MI350X | r3c | - | +6.1% [5.3, 6.4] | +14.1% [13.2, 14.5] | 2 |
| 7B B8 | MI350X | r3c | - | +20.7% [20.5, 21.3] | +42.3% [41.9, 43.1] | 3 |
| 14B B8 | MI350X | r3c | - | +24.2% [24.0, 24.5] | +51.4% [50.9, 52.0] | 3 |

## Checkpoint 2027-01-01 22:56

- Round eight (`ckHalf`, MI350X 644177, outputs pass), B=8 at 128 CUs, us, library / best earlier / ckHalf: 5120x55296 121.1 / 112 / 105.0; 27648x5120 61.5 / 57.8 / 60.0; 3584x37888 58.7 / 57.1 / 52.5;
  18944x3584 34.2 / 31.3 / 32.5; 5120x7168 19.8 / - / 17.5; 5120x5120 18.7 / - / 13.8; 3584x4608 13.8 / - / 10.4; 3584x3584 9.4 / - / 8.8.
- Round seven (`ckBig`, MI350X 644153, outputs pass), B=32 at 128 CUs: wins 27648x5120 (63.3 against 68.6), 18944x3584 (34.6 against 36.7) and both small shapes; library keeps 5120x55296 and 3584x37888.
  B=64: wins 3584x4608 only (16.7 against 19.2).
- Isolated against in-model kernel time (`mi350x_env1`, 644226, all four steps rc 0): on MI350X, 40 GB of weights instead of 3 GB changes the best time by at most 1.3%, a 512-byte offset by at most 1%. Neither explains
  the 4% gap of 5120x55296 at 128 CUs (112.4 isolated, 116.8 in the 32B model). 7B shapes match (57.1 and 57.2). On MI300X the library also runs slower inside 32B (173-175 against 165 us at 152 CUs,
  164-167 against 148-150 at 304), so the gap is not specific to our kernels. The MI300X test (644225) is queued.
- Round six on 32B MI300X: in-model 5120x55296 at 152 CUs went from 153.5 to 149.4 us, about 0.26 ms per step. Stock was also 1.3% slower in that run (25.15 against 24.83 ms), which is as large as the gain.

## Checkpoint 2027-01-01 23:22

Delay against the full GPU with the same kernels (95% interval, starts):

| cell | GPU | cohort | 53% (160) | 50% | starts |
|---|---|---|---|---|---|
| 7B B8 | MI300X | r3d | +5.5% [3.8, 5.9] | +10.4% [8.6, 10.8] | 3 |
| 7B B8 | MI325X | r3d | +8.0% [7.2, 8.4] | +12.1% [11.5, 12.4] | 3 |
| 14B B8 | MI325X | r3d | +2.0% [1.6, 2.5] | +8.7% [8.6, 9.8] | 1 |
| 7B B32 | MI325X | r3d | +6.6% [5.4, 7.2] | +16.4% [15.6, 17.2] | 1 |
| 7B B8 | MI350X | r3e | - | +17.9% [17.5, 18.1] | 2 |
| 14B B8 | MI350X | r3e | - | +17.6% [17.1, 17.9] | 1 |
| 32B B1 | MI350X | r3c | - | +14.4% [14.3, 14.7] | 2 |

- Tuning only: 7B B32 MI300X r3d 7.63 ms full, 7.67 at 160 CUs (+0.6%), 8.29 at 152 (+8.7%); its full-GPU time is 2.8% slower than in r3c (7.42), so part of the lower delay is not a faster half. 7B B32 MI350X r3e
  5.24 full, 6.25 at 128 (+19.2%).
- Round nine (`ckWide`), MI350X 644318, 128 CUs: 27648x5120 56.9 us (ckTeam2 57.8), 18944x3584 31.5 (31.3). Too small for another full-model cohort; not registered. MI300X test 644317 queued.
- Caution: the MI325X v2 cells at 1K context retuned only the repaired counts (192, 112) and did so with the newer kernels, while the full GPU and other counts keep v1 choices. Their delays at 192 and 112 mix kernel
  sets (they come out negative or near zero) and must not be reported as CU-scaling results.

## Checkpoint 2027-01-01 23:38

- `mi300x_env1` (644225, four steps rc 0), best custom / library, us, 3 GB -> 40 GB of distinct weights, offset 0: 5120x55296 at 304 CUs 134.3 -> 145.9 / 152.3 -> 163.2, at 152 CUs 144.9 -> 154.2 / 171.1 -> 180.4;
  27648x5120 at 304 69.9 -> 74.7 / 78.3 -> 85.0, at 152 80.2 -> 84.6 / 88.9 -> 95.5. Every kernel is 5-9% slower with model-sized weights, the full GPU at least as much as half. This matches the in-model gap on MI300X
  (address translation reach is a plausible cause, not tested). A 512-byte offset costs our kernels 11% on 5120x55296 at 152 CUs with 3 GB and nothing with 40 GB. Nodes differ by about 3% on the same test.
- `kbench.py` now defaults to 40 GB. Earlier MI300X isolated numbers (rounds two to eight) are for 3 GB and are only comparable with each other.

## Checkpoint 2027-01-01 23:48

Final cohorts, 50% of the CUs against full: MI300X r3d 1.5B B8 +4.0% [3.2, 4.3] (3 starts; 160 CUs +2.0%), 7B B8 +10.4% (3; 160: +5.5%), 7B B32 +9.2% [8.5, 9.5] (1; 160: +1.1%). MI350X r3e 1.5B B8 +1.0% [-0.9, 2.1] (3),
7B B8 +17.7% [17.1, 18.0] (3), 14B B8 +18.1% [17.6, 18.9] (3), 32B B8 +20.1% [19.8, 20.3] (1), 7B B32 +22.2% [21.3, 23.4] (1).

## Checkpoint 2027-01-01 23:51

- FAILED: 644002 `mi300x_r3b_C` TIMEOUT after 03:45:08, in the first 7B B64 confirmation start (9 of 10 blocks; no `done` record, not used). Its three 7B B32 starts are complete and published. Handled by A16.
- MI300X r3c A and B complete: 32B B8 +6.5% [6.0, 7.0], 14B B8 +5.2% [4.8, 5.7] at 152 CUs, three starts. MI325X r3d: 14B B8 +1.9% at 160, +9.1% [8.6, 10.5] at 152 (3); 32B B8 +6.4% / +8.8% (1).

- 2027-01-01 23:52: MI300X `ext_a` runs as 644375, the version with all arms (it started before it could be replaced); duplicate 644393 cancelled before starting. 644119 `mi300x_r3c_C` cancelled after its three 7B B32
  starts: its 7B B64 part is superseded by `r3d` and could not have finished within the limit.

## Checkpoint 2027-01-02 00:21

- FAILED steps: 7B B8 at 16384 (644375, 644401) and 32000 tokens (644394, 644402), cause and fix in A17. The other cells of these jobs continue.
- 50% of the CUs against full: MI300X r3d 14B B8 +5.4% [4.2, 6.9] (1; 160: +1.9%), 7B B32 +9.4% [8.9, 10.1] (2; 160: +1.2%). MI325X r3d 7B B64 +20.1% (1; 160: +11.9%), 7B B32 +16.8% (2; 160: +6.5%).
  MI350X r3e 32B B8 +20.2% [20.0, 20.5] (2), 7B B32 +21.5% [20.8, 22.8] (3). Extension, 7B B1 at 16K and 32000 tokens: MI300X +1.7% and +1.6%, MI350X +11.8% and +11.8%.

## Checkpoint 2027-01-02 00:51

- No new failures. Extension a and b finished on MI300X and MI350X except the two long-prompt B8 cells (rerun as `ext2`, 644439 and 644440, queued).
- 50% against full: MI350X r3e 32B B8 +20.3% [20.1, 20.6] (3). MI300X r3d 32B B8 +5.9% [5.1, 6.4] (1; 160: +2.4%), 14B B8 +4.9% [4.3, 6.7] (2; 160: +1.3%). MI325X r3d 32B B8 +8.7% [8.5, 9.0] (2; 160: +6.4%), 7B B32 +16.8%
  [16.1, 17.5] (3; 160: +6.2%). B1, three starts: 14B +0.2% MI300X, +13.9% MI350X; 7B at 1K, 16K and 32000 tokens +1.9%, +1.7%, +1.2% on MI300X and
  +13.7%, +11.8%, +11.8% on MI350X.

## Checkpoint 2027-01-02 01:21

- No new failures. MI300X r3d 14B B8 complete: +4.7% [4.4, 6.4] at 152, +1.3% at 160 (3 starts). MI300X r3d 7B B32 complete: +9.5% [9.1, 10.0], +1.5% at 160 (3). MI325X r3d 32B B8 complete: +8.8% [8.5, 8.9], +6.3% at 160 (3).
- MI350X r3e 7B B64 +26.9% [25.7, 28.1] (1), against +25.3% in v1: half 8.48 ms (v1 8.56), full 6.68 (6.83). MI350X ext 32B B32 +25.6% [25.4, 26.0] (1).
- MI300X long-prompt rerun (`ext2`, 644439) passed the point where it failed before.
- `plot_half.py` and `report.py` produce the result figure and table from `analyze.py` output.

## Checkpoint 2027-01-02 01:51

- No new failures. 644203 `mi300x_r3d_C` will reach its limit at about 02:15 in 7B B64 start 0. Its tuning lock and 7B B32 starts are complete; B64 is confirmed in 644411-644416 (A16), which start when it ends.
- 50% against full: MI300X r3d 32B B8 +6.2% [5.3, 6.6] (2; 160: +3.3%); ext 14B B32 +8.0% (2; 160: +4.3%); 7B B8 at 16384 tokens +7.1% (1; 160: +3.3%). MI325X r3d 7B B64 +20.4% (2; 160: +12.1%).
  MI350X r3e 7B B64 +27.5% (2); ext 32B B32 +26.0% (2); 7B B8 at 16384 tokens +17.8% (1).
- Prefill (`prefill.py`; stock kernels, CU mask only, from the same trials), time at 50% of the CUs over full, across the finished cells at 4096 tokens: MI300X 1.56-1.74, MI325X 1.68-2.12, MI350X 1.42-1.47 (B32 32B: 1.39).
  At 160 CUs 1.43-1.54 on MI300X. Prefill is compute-bound, so the decode result does not carry over to it. This is the strongest counterexample to running a whole server on half the CUs.

## Checkpoint 2027-01-02 02:22

- TIMEOUT as expected: 644203 `mi300x_r3d_C`, 03:55:11, in 7B B64 start 0 (unused). B64 runs as 644411 onwards.
- MI350X r3e is complete (six cells, three starts) and published with r3c, r3b and MI300X r3c in `results_published/amd_20270102_*`. 50% against full: 7B B64 +28.0% [26.6, 29.4], ext 32B B32 +26.1% [25.6, 26.5], ext 7B B8 at 1K
  +18.3% and at 16384 tokens +17.9%. At 75% of the CUs (192) every MI350X cell is between -2.3% and +9.7%.
- MI300X ext: 14B B64 +11.3% (1; 160: +9.2%), 32B B32 +14.9% (1; 160: +9.6%), 7B B8 at 16384 tokens +6.4% [5.2, 7.3] (3; 160: +2.8%).
- MI350X quality run started (644298).

## Checkpoint 2027-01-02 02:52

- MI325X r3d complete (644206, 04:31:47) and published in `results_published/amd_20270102_mi325x_cut_r3d`. 7B B64 +20.7% [20.0, 21.6] at 152, +12.2% at 160 (3). Its B8 cells at 1024 tokens use round-one choices and are not results; ext replaces them.
- MI300X r3d 32B B8 complete: +6.0% [5.6, 6.6] at 152, +3.1% at 160 (3). 7B B64 +12.8% at 152, +7.3% at 160 (1).
- MI350X quality (644298), final kernels: NLL check passes for 7B B8, 7B B32, 14B B8 and 32B B8 at 256, 192 and 128 CUs; |change in mean NLL| at most 0.0006, top-1 agreement with stock 98.8-99.1%, the same as the FP32 reference arm
  (98.9-99.0%). Strict token identity with stock fails (0/4 to 2/4 batches), also for FP32.
- MI350X serving (644299), sustained (644300) and sensitivity (644301) are running; numbers are reported when the jobs end.
- MI325X follow-ups (644278, 644388, 644441) wait for a 12 h job of another user on the only MI325X node; estimated start 14:50 today.

## Checkpoint 2027-01-02 03:23

- Correctness bug in the attention kernel found and fixed (A19). Test jobs: 644665 (MI300X), 644666 (MI350X). Cancelled before start, to be resubmitted with the fix: 644408-644410, 644400, 644386, 644664.
  MI325X 644278, 644388 and 644441 (earliest start 14:50) still point at the old release and must be replaced when the fix is accepted.
- Finished with the old kernel: MI300X ext 14B B32 +7.7% at 152, +4.1% at 160 (3); 14B B64 +11.2%, +9.3% (3); 7B B8 1K +12.9%, +5.0% (3); 32B B32 +14.7%, +9.4% (2 at the time of reading); 7B B64 +13.0%, +7.3% (5).
  MI350X ext 7B B8 at 32000 tokens +18.5% (3); second session 32B B8 +20.1% (1).
- MI350X serving, 7B, chunk budget 8192, T_128 against T_256 on the same traces: tokens/s 0.98 at low load, 0.86 at 0.8, 0.57 at overload; median TPOT 1.41, 2.11 and 2.21 times.
- MI350X energy (644300): no valid full-GPU window for T_F (A18); longer windows are part of the repeat.

## Checkpoint 2027-01-02 03:51

- A19 test: the fixed attention kernel gives one token sequence at every count and level measured so far; cost 0.00% to +0.35%. 32B parts of 644665 and 644666 are still running.
- Repeat cohort r3f submitted (A20). MI325X: 644697 (session one and follow-ups), 644698 (session two and extension). MI300X: 644699-644708, serving split into two jobs to stay inside the limit, 644719 (last 32B B32 start). MI350X: 644709-644718.
- Old-kernel jobs stopped or replaced: 644208, 644209, 644210, 644278, 644299, 644384, 644388, 644441.

## Checkpoint 2027-01-02 04:21

- A19 test complete for MI350X (644666): one token sequence for the fixed kernel in all cells, cost 0.00% to +0.35%; the old kernel varies at 128 and 192 CUs (7B) and at 128 (32B). MI300X 32B at 152 is still running (644665).
- r3f session one on MI325X (644697, three starts, fixed kernel), 152 and 160 CUs: 7B B8 +12.1%, +7.3%; 14B B8 +10.7%, +2.2%; 32B B8 +8.6%, +6.5%; 1.5B B8 +7.0%, +3.0%; 7B B32 +18.8%, +6.5%; 7B B64 +20.3%, +12.1%; B1 7B +1.3%, 0.0%; B1 32B +0.6%, -0.4%.
  Against r3d the 152 values move by -0.4 to +2.0 points. Follow-ups run in the same job.
- MI350X ext 14B B32 (644404) and 14B B64 (644403) died at 00:48 and 00:23 and were reported as running until now. Second attempts 644774 (B64) and 644775 (B32), A21.
- MI300X ext2 complete (644439): 7B B8 at 32000 tokens +5.7% [5.1, 6.0] at 152, +2.9% at 160 (3).

## Checkpoint 2027-01-02 04:50

- No failures, no stalls. A19 test complete on MI300X: 32B shows no variation with either kernel, cost 0.00%.
- r3f quality complete on all three GPUs: NLL check passes in 44 of 44 tuned (cell, count) pairs, |change in mean NLL| at most 0.0011, top-1 agreement with stock 98.7-99.2% (FP32 reference 98.8-99.1%). Files: `quality.json` in the r3f publication directories.
- r3f session one: MI300X 152 / 160 CUs, three starts: 7B B8 +10.8 / +6.7%, 14B B8 +4.6 / +1.2%, 32B B8 +6.5 / +3.4%, 7B B32 +10.6 / +1.9%, 7B B64 +13.5 / +7.9%.
  MI350X 128 / 192 CUs, three starts: 7B B8 +17.8 / +9.6%, 14B B8 +18.2 / +6.0%, 32B B8 +19.8 / +4.6%, 7B B32 +21.5 / +5.1%, 7B B64 +26.3 / +9.2%; two starts: 1.5B B8 +4.1 / +1.0%, 7B B1 +12.0 / +0.8%.
- r3f serving on MI325X (7B, budget 8192, three starts, six runs per arm), T_152 against T_304: tokens/s 0.97, 0.69 and 0.57 at loads 0.4, 0.8 and 1.2; median TPOT 1.45, 3.51 and 1.90 times. T_160: 0.98, 0.86, 0.63. T_224: 0.99, 0.95, 0.72.
  Chunk budgets 256 to 2048 (one start) do not change the picture: at overload T_152 keeps 0.51 to 0.58 of the full throughput.

## Checkpoint 2027-01-02 05:20

- No failures, no stalls. Session one is complete on all GPUs; session two is running on MI300X and MI350X.
- r3f session one, 50% of the CUs, three starts, cells not yet listed: MI300X 1.5B B8 +3.2% (160: +0.8%), 7B B1 +1.0%, 32B B1 -1.0%; MI350X 1.5B B8 +2.6%, 7B B1 +12.6%, 32B B1 +15.3%.
- Energy (r3f sustained, 9 windows per arm; MI300X 7B 6 so far), J per token, tuned half against tuned full: MI325X 32B +7.3%, 7B +3.3%; MI350X 32B +10.7%, 7B +5.1%; MI300X 32B +7.0%, 7B +11.3%.
  Against stock full: MI325X -10.7%, -10.0%; MI350X +5.9%, -0.2%; MI300X -6.9%, -9.0%. MI300X draws 749 W (the 750 W limit) in every tuned arm, so half the CUs does not lower power there.
- Sensitivity: three MI325X starts rejected for pipe sharing (A22).

## Checkpoint 2027-01-02 05:51

- FAILED twice at the same point: MI350X ext 14B B32 and 14B B64 (644775, 644774, cancelled after `stall.py` flagged them). Diagnosis job `mi350x_14b_diag` (A23).
- r3f with six starts (both sessions): MI350X at 128 / 192 CUs: 7B B8 +17.7 / +9.4%, 14B B8 +18.5 / +5.6%, 32B B8 +20.0 / +4.7%, 7B B32 +21.8 / +5.3%, 7B B64 +25.9 / +8.7%. MI300X at 152 / 160: 32B B8 +6.4 / +3.4%, 7B B32 +11.0 / +2.5%, 7B B64 +13.4 / +7.7%.
- Ext: MI300X 32B B32 third start +16.8% at 152, +10.4% at 160 (fixed kernel; the first two starts with the old kernel gave +14.7 and +9.4%). MI325X, fixed kernel: 7B B8 at 1024 tokens +13.4 / +6.8% (3), 7B B1 at 1024 tokens +2.6%, at 16384 tokens +3.3% (3), 14B B1 +1.1% (2).

## Kernel work reopened (2027-01-02 06:19, design A24)

- User request: explain why half the compute costs more than on the B200 and close the gap at 50 to 53% of the CUs.
- Running: read-limit and L2-prefetch probes (644867 MI350X, 644868 MI300X); Codex round 10 (`ckPre.hip`, brief in `$WORK/codex_kern/ROUND10.md`).
- Then: benchmark ckPre with `bench_codex.sh r10`, retune the half and near-half counts in the full model (cohort r4), confirm.

## Checkpoint 2027-01-02 06:50

- 152 CUs on MI300X/MI325X are an uneven split (A27); 128 CUs give nearly the same tuned delay. `CUT_MIXED=1` selects the placement with six dies of 20 and two of 16.
- QUEUED: 644889/890 (MI300X) and 644891/892 (MI350X) kernel benchmarks of ckPre; 644893/894 per-die timing; 644895 MI350X 14B B32 without N_F.
- RUNNING: serving (MI300X, MI350X), MI325X extension and session two; Codex round 11 (dynamic work sharing, `ckDyn.hip`).
- NOT RUN AGAIN: MI350X 14B B64 (stock hipBLASLt solution 17547 hangs at 128 CUs while screening).

## Checkpoint 2027-01-02 07:20

- PUBLISHED: r3f serving (MI300X budget 8192, 3 starts; MI350X all budgets, 644713) and bandwidth sensitivity (MI300X, MI350X). 644705 (MI300X sensitivity) hit the 2 h limit during its last step: 32B at 152 CUs has two starts, all other points three.
- Serving at half the CUs (MI300X 7B, tuned 152 against tuned 304): output rate 0.98 / 0.88 / 0.62 at loads 0.4 / 0.8 / 1.2, time per output token 1.32 / 2.18 / 1.82 times.
- QUEUED: ckDyn benchmarks (644907 to 644909), ckDiagP ingredient removal. RUNNING: MI300X serving budgets (644721), MI325X extension and session two (644698), MI350X 14B B32 without N_F (644895; start 0: +11.6% at 192, +24.9% at 128).
- NEXT: production kernel from the diagnosis, then cohort r4 (A28).
