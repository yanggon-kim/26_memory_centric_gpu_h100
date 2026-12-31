You are an independent expert reviewer of GPU kernels. Answer from the text below only; do not run commands or read files.

# Task
We measure LLM decode (Qwen2.5 BF16, vLLM 0.36, full-decode CUDA graphs) on an NVIDIA B200 (Blackwell, sm_100, 148 SMs) while a CUDA Green Context limits decode to s SMs. Goal: find the smallest s whose decode step time stays within 5% of the best FULL-GPU configuration. HBM bandwidth stays about 7.3 TB/s at any s. Kernels are selected separately for each s. Any new kernel is ALSO offered to the full GPU, so only gains that are larger at small s help the goal (gains at all s still speed up decode).

1. For each kernel class below (QKV, O, gate/up, down, LM head, attention, the small norm/activation/rope kernels), say whether our chosen kernel is likely the best for reduced SMs, and why or why not.
2. Give a ranked list of at most 8 concrete candidates we can test. For each: mechanism, which shapes / batch / SM counts, expected gain in microseconds per layer with the arithmetic, implementation effort, correctness risk, and the exact experiment that would falsify it. Prefer parameter changes to existing kernels first, then custom kernels.
3. For the top custom-kernel candidate, write complete compilable CUDA C++ for sm_100 with the same C interface style as our `fragK` / `frag_run`. State its assumptions. No undocumented instructions unless you say how to verify them.
4. Attack our main claims: where could the measurements or the interpretation be wrong?
Mark clearly what you know from documentation, what you infer, and what you guess. Do not invent measurements.

# Key facts
- Baseline to beat, 7B B8 4K: T(148)=3.334 ms, T(88)=3.462, T(72)=3.550. 7B B32: T(148)=4.215, T(112)=4.624, T(88)=4.601, T(72)=4.651. 7B B64: 5.503 / 5.759 / 5.765 / 6.203. 28 layers.
- Attention launches one CTA per (request, KV head), times KV splits. splits = max(1, floor(sm_target / (B*kv_heads))), sm_target is our knob; we tried 40..222 only. 7B has 4 KV heads, 28 query heads, head dim 128; 14B/32B have 8 KV heads. Paged KV, 64 tokens per page. Splits <=16 use a cluster (CGA) shared-memory reduction if all clusters fit in one wave, else a global-memory reduction.
- 7B B32 trace: attention 1237 us at 148 SMs, 1623 at 112, 1526 at 88 (grid 1x4x32 = 128 CTAs, so 1 wave at 148 and 2 waves at 72-112). Matmuls changed by only 23 us at 112. We plan to test sm_target of 256/384/512+ (2-16 splits) for all SM counts.
- Streaming reads (16-byte loads, 4 outstanding per thread, 256 threads per block): 72 SMs reach 7.28 TB/s with 8 blocks/SM, 6.25 with 4, 3.73 with 2.

# Per-kernel useful TB/s and grids
# P3 roofline (useful-byte proxy) and step breakdown

HBM counters were denied: physical HBM bytes, utilization and read amplification are **NA**. Bytes are logical (each weight once per step, past KV read once).
Kernel times come from an instrumented trace; they are not the P2 timings.

## Measured ceilings

| SMs | BF16 GEMM TFLOP/s | best HBM read TB/s | ridge FLOP/B |
|--:|--:|--:|--:|
| 148 | 1533 | 7.29 | 210 |
| 112 | 1361 | 7.35 | 185 |
| 96 | 1275 | 7.35 | 173 |
| 88 | 1129 | 7.28 | 155 |
| 72 | 907 | 7.31 | 124 |
| 56 | 778 | 7.13 | 109 |

## 7B B8/4096: useful TB/s per component (share of that SM count's best streaming rate)

Logical bytes per step 16.02 GB. Ideal time uses max(FLOP/C_s, bytes/BW_s) per component.

| variant | qkv | o | gate_up | down | lm_head | attention | busy us | matmul+attention us | ideal us |
|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| S148 | 2.74 (38%) | 2.58 (35%) | 5.96 (82%) | 4.82 (66%) | 6.08 (83%) | 4.09 (56%) | 3694 | 3319 | 2198 |
| T148 | 3.90 (53%) | 3.27 (45%) | 6.63 (91%) | 5.26 (72%) | 7.01 (96%) | 4.15 (57%) | 3360 | 2935 | 2198 |
| S112 | 2.34 (32%) | 2.67 (36%) | 5.72 (78%) | 4.55 (62%) | 6.36 (87%) | 2.88 (39%) | 4018 | 3656 | 2181 |
| X112 | 3.88 (53%) | 3.28 (45%) | 6.26 (85%) | 5.20 (71%) | 6.84 (93%) | 3.84 (52%) | 3459 | 3053 | 2181 |
| T112 | 3.89 (53%) | 3.29 (45%) | 6.57 (89%) | 5.20 (71%) | 7.07 (96%) | 3.87 (53%) | 3399 | 2985 | 2181 |
| S96 | 2.35 (32%) | 1.95 (27%) | 5.88 (80%) | 4.47 (61%) | 6.11 (83%) | 2.83 (39%) | 4108 | 3748 | 2178 |
| X96 | 3.91 (53%) | 3.29 (45%) | 6.03 (82%) | 4.30 (58%) | 6.66 (91%) | 3.81 (52%) | 3665 | 3257 | 2178 |
| T96 | 3.90 (53%) | 3.28 (45%) | 6.16 (84%) | 5.10 (69%) | 6.93 (94%) | 3.81 (52%) | 3495 | 3087 | 2178 |
| S72 | 2.33 (32%) | 1.92 (26%) | 4.93 (67%) | 4.16 (57%) | 5.99 (82%) | 2.79 (38%) | 4444 | 4084 | 2192 |
| X72 | 3.87 (53%) | 3.31 (45%) | 5.64 (77%) | 4.43 (61%) | 6.10 (84%) | 2.60 (36%) | 3966 | 3564 | 2192 |
| T72 | 3.88 (53%) | 3.28 (45%) | 6.04 (83%) | 4.86 (66%) | 6.66 (91%) | 3.65 (50%) | 3582 | 3177 | 2192 |
| S56 | 1.92 (27%) | 1.92 (27%) | 5.17 (73%) | 3.76 (53%) | 5.33 (75%) | 2.10 (30%) | 4794 | 4436 | 2248 |
| X56 | 2.45 (34%) | 3.32 (47%) | 5.09 (71%) | 4.43 (62%) | 5.31 (75%) | 2.60 (36%) | 4261 | 3875 | 2248 |
| T56 | 2.63 (37%) | 3.22 (45%) | 5.79 (81%) | 4.76 (67%) | 6.25 (88%) | 2.77 (39%) | 3886 | 3540 | 2248 |

## 7B B1/4096: useful TB/s per component (share of that SM count's best streaming rate)

Logical bytes per step 14.38 GB. Ideal time uses max(FLOP/C_s, bytes/BW_s) per component.

| variant | qkv | o | gate_up | down | lm_head | attention | busy us | matmul+attention us | ideal us |
|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| S148 | 2.86 (39%) | 3.28 (45%) | 5.96 (82%) | 4.84 (66%) | 6.27 (86%) | 0.95 (13%) | 3334 | 3025 | 1972 |
| T148 | 3.96 (54%) | 4.66 (64%) | 7.10 (97%) | 6.59 (90%) | 7.41 (102%) | 1.02 (14%) | 2798 | 2415 | 1972 |
| S112 | 2.38 (32%) | 3.41 (46%) | 5.72 (78%) | 4.68 (64%) | 6.39 (87%) | 0.78 (11%) | 3524 | 3215 | 1957 |
| X112 | 3.93 (54%) | 5.02 (68%) | 7.08 (96%) | 6.28 (85%) | 7.42 (101%) | 0.84 (11%) | 2875 | 2484 | 1957 |
| T112 | 3.93 (54%) | 5.04 (69%) | 7.05 (96%) | 6.26 (85%) | 7.42 (101%) | 0.84 (11%) | 2878 | 2491 | 1957 |
| S96 | 2.44 (33%) | 3.40 (46%) | 5.92 (81%) | 4.58 (62%) | 6.34 (86%) | 0.77 (11%) | 3489 | 3180 | 1955 |
| X96 | 3.93 (53%) | 4.89 (67%) | 7.06 (96%) | 5.96 (81%) | 7.40 (101%) | 0.84 (11%) | 2915 | 2525 | 1955 |
| T96 | 3.93 (53%) | 4.89 (66%) | 7.02 (95%) | 6.02 (82%) | 7.40 (101%) | 0.84 (11%) | 2914 | 2525 | 1955 |
| S72 | 2.41 (33%) | 3.41 (47%) | 4.94 (68%) | 4.28 (59%) | 6.00 (82%) | 0.78 (11%) | 3817 | 3506 | 1967 |
| X72 | 3.94 (54%) | 4.41 (60%) | 6.48 (89%) | 5.16 (71%) | 6.78 (93%) | 0.84 (12%) | 3138 | 2748 | 1967 |
| T72 | 3.93 (54%) | 4.41 (60%) | 6.48 (89%) | 5.36 (73%) | 6.78 (93%) | 0.84 (12%) | 3110 | 2720 | 1967 |
| S56 | 1.97 (28%) | 3.34 (47%) | 5.20 (73%) | 3.88 (54%) | 5.57 (78%) | 0.53 (7%) | 4065 | 3768 | 2017 |
| X56 | 2.49 (35%) | 3.87 (54%) | 5.32 (75%) | 4.33 (61%) | 5.50 (77%) | 0.86 (12%) | 3721 | 3338 | 2017 |
| T56 | 2.67 (38%) | 3.85 (54%) | 5.84 (82%) | 4.89 (69%) | 6.32 (89%) | 0.84 (12%) | 3358 | 3065 | 2017 |

## 1.5B B8/4096: useful TB/s per component (share of that SM count's best streaming rate)

Logical bytes per step 4.03 GB. Ideal time uses max(FLOP/C_s, bytes/BW_s) per component.

| variant | qkv | o | gate_up | down | lm_head | attention | busy us | matmul+attention us | ideal us |
|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| S148 | 1.05 (14%) | 0.93 (13%) | 4.82 (66%) | 2.65 (36%) | 6.00 (82%) | 2.53 (35%) | 1718 | 1370 | 552 |
| T148 | 1.38 (19%) | 1.03 (14%) | 5.09 (70%) | 2.71 (37%) | 6.82 (94%) | 2.83 (39%) | 1585 | 1243 | 552 |
| S112 | 0.77 (11%) | 0.92 (13%) | 4.17 (57%) | 2.63 (36%) | 6.26 (85%) | 1.89 (26%) | 1956 | 1607 | 548 |
| X112 | 1.38 (19%) | 1.03 (14%) | 4.84 (66%) | 2.64 (36%) | 6.75 (92%) | 2.59 (35%) | 1651 | 1298 | 548 |
| T112 | 1.39 (19%) | 1.03 (14%) | 5.00 (68%) | 2.67 (36%) | 6.79 (92%) | 2.75 (37%) | 1622 | 1262 | 548 |
| S96 | 0.77 (10%) | 0.90 (12%) | 4.25 (58%) | 2.59 (35%) | 6.00 (82%) | 1.91 (26%) | 1955 | 1606 | 547 |
| X96 | 1.38 (19%) | 1.03 (14%) | 4.89 (67%) | 2.61 (35%) | 6.63 (90%) | 2.59 (35%) | 1650 | 1300 | 547 |
| T96 | 1.38 (19%) | 1.03 (14%) | 4.98 (68%) | 2.61 (36%) | 6.77 (92%) | 2.73 (37%) | 1617 | 1273 | 547 |
| S72 | 0.76 (10%) | 0.60 (8%) | 4.31 (59%) | 2.00 (27%) | 5.97 (82%) | 1.73 (24%) | 2164 | 1814 | 551 |
| X72 | 1.39 (19%) | 1.05 (14%) | 4.55 (62%) | 2.01 (28%) | 5.97 (82%) | 1.71 (23%) | 1946 | 1601 | 551 |
| T72 | 1.38 (19%) | 1.03 (14%) | 4.79 (66%) | 2.60 (36%) | 6.62 (91%) | 2.75 (38%) | 1641 | 1286 | 551 |
| S56 | 0.57 (8%) | 0.59 (8%) | 3.56 (50%) | 2.00 (28%) | 5.35 (75%) | 1.44 (20%) | 2447 | 2094 | 565 |
| X56 | 1.40 (20%) | 1.05 (15%) | 4.09 (57%) | 2.00 (28%) | 5.11 (72%) | 1.66 (23%) | 2024 | 1672 | 565 |
| T56 | 1.39 (20%) | 1.03 (14%) | 4.09 (57%) | 2.56 (36%) | 6.27 (88%) | 2.39 (33%) | 1761 | 1401 | 565 |

## 1.5B B1/4096: useful TB/s per component (share of that SM count's best streaming rate)

Logical bytes per step 3.20 GB. Ideal time uses max(FLOP/C_s, bytes/BW_s) per component.

| variant | qkv | o | gate_up | down | lm_head | attention | busy us | matmul+attention us | ideal us |
|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| S148 | 0.98 (13%) | 0.88 (12%) | 5.05 (69%) | 2.73 (37%) | 6.20 (85%) | 0.48 (7%) | 1566 | 1234 | 440 |
| T148 | 1.37 (19%) | 1.77 (24%) | 5.83 (80%) | 2.71 (37%) | 7.20 (99%) | 0.49 (7%) | 1368 | 1056 | 440 |
| S112 | 0.74 (10%) | 0.91 (12%) | 4.29 (58%) | 2.70 (37%) | 6.39 (87%) | 0.41 (6%) | 1729 | 1386 | 436 |
| X112 | 1.38 (19%) | 1.81 (25%) | 5.80 (79%) | 2.71 (37%) | 7.19 (98%) | 0.42 (6%) | 1416 | 1095 | 436 |
| T112 | 1.38 (19%) | 1.83 (25%) | 5.80 (79%) | 2.72 (37%) | 7.20 (98%) | 0.42 (6%) | 1419 | 1095 | 436 |
| S96 | 0.76 (10%) | 0.93 (13%) | 4.39 (60%) | 2.66 (36%) | 6.14 (84%) | 0.41 (6%) | 1721 | 1381 | 436 |
| X96 | 1.38 (19%) | 1.83 (25%) | 5.50 (75%) | 2.70 (37%) | 6.87 (93%) | 0.42 (6%) | 1435 | 1114 | 436 |
| T96 | 1.38 (19%) | 1.84 (25%) | 5.50 (75%) | 2.71 (37%) | 6.87 (93%) | 0.42 (6%) | 1434 | 1111 | 436 |
| S72 | 0.76 (10%) | 0.62 (8%) | 4.41 (60%) | 2.05 (28%) | 6.15 (84%) | 0.41 (6%) | 1885 | 1538 | 438 |
| X72 | 1.38 (19%) | 1.72 (23%) | 4.68 (64%) | 2.68 (37%) | 5.51 (75%) | 0.42 (6%) | 1507 | 1184 | 438 |
| T72 | 1.38 (19%) | 1.81 (25%) | 4.98 (68%) | 2.62 (36%) | 6.74 (92%) | 0.40 (6%) | 1480 | 1163 | 438 |
| S56 | 0.56 (8%) | 0.60 (8%) | 3.62 (51%) | 2.05 (29%) | 5.46 (77%) | 0.41 (6%) | 2039 | 1711 | 450 |
| X56 | 1.40 (20%) | 1.66 (23%) | 3.84 (54%) | 2.01 (28%) | 4.40 (62%) | 0.42 (6%) | 1697 | 1378 | 450 |
| T56 | 1.38 (19%) | 1.75 (25%) | 4.23 (59%) | 2.64 (37%) | 6.47 (91%) | 0.40 (6%) | 1552 | 1223 | 450 |
# P5 request-pattern diagnosis

Same 4 GiB address set and useful bytes in every row; only the way requests are issued changes. TB/s.

| pattern | 148 SMs | 112 SMs | 96 SMs | 88 SMs | 72 SMs | 56 SMs | 72 vs 148 |
|--|--:|--:|--:|--:|--:|--:|--:|
| 16 B, 1 load in flight, 1 block/SM | 1.33 | 1.01 | 0.87 | 0.80 | 0.65 | 0.51 | -51% |
| 16 B, 4 loads, 2 blocks/SM | 6.32 | 5.31 | 4.78 | 4.45 | 3.73 | 3.01 | -41% |
| 16 B, 4 loads, 4 blocks/SM | 7.27 | 7.08 | 6.91 | 6.70 | 6.25 | 5.32 | -14% |
| 16 B, 4 loads, 4 blocks/SM, scattered | 6.91 | 6.56 | 6.20 | 5.90 | 5.14 | 4.19 | -26% |
| 16 B, 4 loads, 8 blocks/SM | 7.18 | 7.35 | 7.35 | 7.28 | 7.28 | 7.08 | +1% |
| 4 B, 8 loads, 8 blocks/SM | 6.52 | 6.16 | 5.87 | 5.67 | 5.08 | 4.35 | -22% |
| dependent pointer chase (line bytes) | 4.77 | 4.79 | 4.11 | 3.77 | 3.08 | 3.58 | -35% |


# Isolated kernel screens (us per launch, best of each family)
7B B8 qkv      sm148 stock    9.41us (3.51 TB/s) | lt    8.03 lt:66.10.1.0.0.1.35.0.0@72#0 | frag   10.66 S24U4 (3.10 TB/s) | skinny     nan - bad=0
7B B8 qkv      sm112 stock   11.66us (2.83 TB/s) | lt    7.96 lt:66.10.1.0.0.1.35.0.0@72#0 | frag   11.58 S18U4 (2.85 TB/s) | skinny     nan - bad=0
7B B8 qkv      sm 96 stock   11.72us (2.82 TB/s) | lt    7.96 lt:66.10.1.0.0.1.35.0.0@72#0 | frag   12.16 S16U4 (2.72 TB/s) | skinny     nan - bad=0
7B B8 qkv      sm 88 stock   12.06us (2.74 TB/s) | lt    7.96 lt:66.10.1.0.0.1.35.0.0@72#0 | frag   14.34 S12U4 (2.30 TB/s) | skinny     nan - bad=0
7B B8 qkv      sm 72 stock   12.15us (2.72 TB/s) | lt    7.97 lt:66.10.1.0.0.1.35.0.0@72#0 | frag   15.01 S12U4 (2.20 TB/s) | skinny     nan - bad=0
7B B8 qkv      sm 56 stock   15.08us (2.19 TB/s) | lt   10.41 lt:66.486.3.2.0.1.35.0.0@56#4 | frag   17.22 S9U4 (1.92 TB/s) | skinny     nan - bad=0
7B B8 o        sm148 stock   10.14us (2.53 TB/s) | lt    7.07 lt:66.10.1.0.0.1.35.0.0@56#0 | frag    9.80 S24U4 (2.62 TB/s) | skinny   11.35 b128o2v4u2 bad=15
7B B8 o        sm112 stock    9.16us (2.80 TB/s) | lt    7.05 lt:66.10.1.0.0.1.35.0.0@56#0 | frag    9.70 S24U4 (2.65 TB/s) | skinny   13.59 b128o2v4u2 bad=15
7B B8 o        sm 96 stock   12.60us (2.04 TB/s) | lt    7.17 lt:66.10.1.0.0.1.35.0.0@56#0 | frag   10.98 S18U4 (2.34 TB/s) | skinny   15.43 b128o2v4u2 bad=15
7B B8 o        sm 88 stock   12.63us (2.03 TB/s) | lt    7.18 lt:66.10.1.0.0.1.35.0.0@56#0 | frag   11.23 S18U4 (2.29 TB/s) | skinny   16.60 b128o2v4u2 bad=15
7B B8 o        sm 72 stock   12.57us (2.04 TB/s) | lt    7.13 lt:66.10.1.0.0.1.35.0.0@56#0 | frag   13.94 S24U8 (1.84 TB/s) | skinny   19.72 b128o2v4u2 bad=15
7B B8 o        sm 56 stock   12.74us (2.02 TB/s) | lt    7.13 lt:66.10.1.0.0.1.35.0.0@56#0 | frag   14.33 S12U4 (1.79 TB/s) | skinny   24.27 b128o4v4u2 bad=15
7B B8 gate_up  sm148 stock   46.72us (5.81 TB/s) | lt   41.83 lt:66.10.1.0.0.1.35.0.0@0#2 | frag   54.94 S3U4 (4.94 TB/s) | skinny   92.19 b128o4v4u2 bad=15
7B B8 gate_up  sm112 stock   48.54us (5.60 TB/s) | lt   42.31 lt:66.393.1.0.0.1.35.0.0@0#1 | frag   68.26 S2U4 (3.98 TB/s) | skinny  117.83 b128o4v4u2 bad=15
7B B8 gate_up  sm 96 stock   46.71us (5.81 TB/s) | lt   44.81 lt:66.393.1.0.0.1.35.0.0@0#1 | frag   79.35 S5U4 (3.42 TB/s) | skinny  135.91 b128o4v4u2 bad=15
7B B8 gate_up  sm 88 stock   46.68us (5.82 TB/s) | lt   43.71 lt:66.393.1.0.0.1.35.0.0@0#1 | frag   80.06 S5U4 (3.39 TB/s) | skinny  147.08 b128o4v4u2 bad=15
7B B8 gate_up  sm 72 stock   55.87us (4.86 TB/s) | lt   46.07 lt:66.448.1.0.0.1.35.0.0@56#5 | frag   94.85 S4U4 (2.86 TB/s) | skinny  177.69 b128o4v4u2 bad=15
7B B8 gate_up  sm 56 stock   52.93us (5.13 TB/s) | lt   47.71 lt:66.393.1.0.0.1.35.0.0@0#1 | frag  119.84 S2U4 (2.27 TB/s) | skinny  226.30 b128o4v4u2 bad=15
7B B8 down     sm148 stock   26.77us (5.07 TB/s) | lt   24.41 lt:66.393.4.2.0.1.35.0.0@112#2 | frag   34.19 S24U4 (3.97 TB/s) | skinny   45.48 b128o2v4u2 bad=15
7B B8 down     sm112 stock   28.14us (4.83 TB/s) | lt   24.51 lt:66.393.4.2.0.1.35.0.0@112#2 | frag   34.27 S24U4 (3.96 TB/s) | skinny   48.81 b128o4v4u2 bad=15
7B B8 down     sm 96 stock   28.83us (4.71 TB/s) | lt   25.43 lt:66.448.5.2.0.3.35.0.0@96#2 | frag   40.34 S18U4 (3.37 TB/s) | skinny   61.25 b128o4v4u2 bad=15
7B B8 down     sm 88 stock   29.79us (4.56 TB/s) | lt   25.74 lt:66.393.3.2.0.1.35.0.0@88#1 | frag   40.39 S18U4 (3.36 TB/s) | skinny   61.97 b128o4v4u2 bad=15
7B B8 down     sm 72 stock   31.57us (4.30 TB/s) | lt   26.64 lt:66.486.5.2.0.1.35.0.0@72#4 | frag   55.41 S12U4 (2.45 TB/s) | skinny   74.89 b128o4v4u2 bad=15
7B B8 down     sm 56 stock   35.00us (3.88 TB/s) | lt   27.28 lt:66.486.4.2.0.1.35.0.0@56#3 | frag   55.65 S12U4 (2.44 TB/s) | skinny   89.16 b128o4v4u2 bad=15
7B B8 lm_head  sm148 stock  179.51us (6.07 TB/s) | lt  156.23 lt:66.10.1.0.0.1.35.0.0@56#1 | frag  333.79 S1U8 (3.27 TB/s) | skinny  347.78 b128o4v4u2 bad=15
7B B8 lm_head  sm112 stock  171.38us (6.36 TB/s) | lt  154.87 lt:66.393.1.0.0.1.35.0.0@56#2 | frag  335.34 S1U8 (3.25 TB/s) | skinny  454.34 b128o4v4u2 bad=15
7B B8 lm_head  sm 96 stock  179.91us (6.06 TB/s) | lt  157.64 lt:66.393.1.0.0.1.35.0.0@56#2 | frag  430.75 S1U8 (2.53 TB/s) | skinny  528.22 b128o4v4u2 bad=15
7B B8 lm_head  sm 88 stock  174.61us (6.24 TB/s) | lt  158.61 lt:66.393.1.0.0.1.35.0.0@56#2 | frag  432.00 S1U8 (2.52 TB/s) | skinny  572.70 b128o4v4u2 bad=15
7B B8 lm_head  sm 72 stock  181.90us (5.99 TB/s) | lt  164.15 lt:66.393.1.0.0.1.35.0.0@56#2 | frag  529.78 S1U8 (2.06 TB/s) | skinny  697.78 b128o4v4u2 bad=15
7B B8 lm_head  sm 56 stock  205.39us (5.31 TB/s) | lt  175.75 lt:66.393.1.0.0.1.35.0.0@56#2 | frag  631.86 S1U8 (1.73 TB/s) | skinny  893.91 b128o4v4u2 bad=15
7B B1 qkv      sm148 stock    9.56us (3.45 TB/s) | lt    7.90 lt:66.10.1.0.0.1.35.0.0@72#0 | frag   10.42 S24U4 (3.17 TB/s) | skinny     nan - bad=0
7B B1 qkv      sm112 stock   11.54us (2.86 TB/s) | lt    7.95 lt:66.10.1.0.0.1.35.0.0@72#0 | frag   11.40 S18U4 (2.90 TB/s) | skinny     nan - bad=0
7B B1 qkv      sm 96 stock   11.55us (2.86 TB/s) | lt    7.95 lt:66.10.1.0.0.1.35.0.0@72#0 | frag   12.14 S16U4 (2.72 TB/s) | skinny     nan - bad=0
7B B1 qkv      sm 88 stock   11.84us (2.79 TB/s) | lt    7.94 lt:66.10.1.0.0.1.35.0.0@72#0 | frag   14.16 S12U4 (2.33 TB/s) | skinny     nan - bad=0
7B B1 qkv      sm 72 stock   11.99us (2.76 TB/s) | lt    7.96 lt:66.10.1.0.0.1.35.0.0@72#0 | frag   14.75 S12U4 (2.24 TB/s) | skinny     nan - bad=0
7B B1 qkv      sm 56 stock   14.90us (2.22 TB/s) | lt   10.32 lt:66.486.3.2.0.1.35.0.0@56#4 | frag   16.89 S9U4 (1.96 TB/s) | skinny     nan - bad=0
7B B1 o        sm148 stock    7.04us (3.65 TB/s) | lt    7.00 lt:66.10.1.0.0.1.35.0.0@56#0 | frag    9.56 S32U8 (2.69 TB/s) | skinny    5.24 b128o2v4u2 bad=15
7B B1 o        sm112 stock    7.03us (3.66 TB/s) | lt    6.99 lt:66.10.1.0.0.1.35.0.0@56#0 | frag    9.70 S24U4 (2.65 TB/s) | skinny    5.26 b128o2v4u2 bad=15
7B B1 o        sm 96 stock    7.17us (3.58 TB/s) | lt    7.18 lt:66.10.1.0.0.1.35.0.0@56#0 | frag   10.87 S18U4 (2.36 TB/s) | skinny    5.27 b128o2v4u2 bad=15
7B B1 o        sm 88 stock    7.19us (3.57 TB/s) | lt    7.20 lt:66.10.1.0.0.1.35.0.0@56#0 | frag   11.15 S18U4 (2.30 TB/s) | skinny    5.36 b128o2v4u2 bad=15
7B B1 o        sm 72 stock    7.18us (3.58 TB/s) | lt    7.20 lt:66.312.1.0.0.3.35.0.0@0#0 | frag   13.74 S24U8 (1.87 TB/s) | skinny    5.63 b128o2v4u2 bad=15
7B B1 o        sm 56 stock    7.23us (3.56 TB/s) | lt    7.18 lt:66.10.1.0.0.1.35.0.0@56#0 | frag   14.23 S12U4 (1.80 TB/s) | skinny    6.30 b128o2v4u2 bad=15
7B B1 gate_up  sm148 stock   46.46us (5.85 TB/s) | lt   43.87 lt:66.393.1.0.0.1.35.0.0@0#1 | frag   53.72 S3U4 (5.06 TB/s) | skinny   39.18 b128o2v4u2 bad=15
7B B1 gate_up  sm112 stock   47.54us (5.71 TB/s) | lt   42.33 lt:66.393.1.0.0.1.35.0.0@0#1 | frag   66.90 S2U4 (4.06 TB/s) | skinny   39.38 b128o4v4u2 bad=15
7B B1 gate_up  sm 96 stock   46.31us (5.86 TB/s) | lt   43.55 lt:66.393.1.0.0.1.35.0.0@0#1 | frag   77.88 S5U4 (3.49 TB/s) | skinny   39.46 b128o4v4u2 bad=15
7B B1 gate_up  sm 88 stock   46.70us (5.82 TB/s) | lt   43.75 lt:66.393.1.0.0.1.35.0.0@0#1 | frag   78.57 S5U4 (3.46 TB/s) | skinny   39.67 b128o2v4u2 bad=15
7B B1 gate_up  sm 72 stock   55.38us (4.90 TB/s) | lt   45.14 lt:66.448.1.0.0.1.35.0.0@72#0 | frag   93.11 S4U4 (2.92 TB/s) | skinny   41.44 b128o2v4u2 bad=15
7B B1 gate_up  sm 56 stock   52.80us (5.14 TB/s) | lt   47.23 lt:66.393.1.0.0.1.35.0.0@0#1 | frag  118.08 S2U4 (2.30 TB/s) | skinny   49.88 b128o2v4u2 bad=15
7B B1 down     sm148 stock   26.83us (5.06 TB/s) | lt   24.73 lt:66.394.4.2.0.1.35.0.0@112#4 | frag   32.49 S24U4 (4.18 TB/s) | skinny   20.86 b128o1v4u2 bad=15
7B B1 down     sm112 stock   27.30us (4.97 TB/s) | lt   24.09 lt:66.393.4.2.0.1.35.0.0@112#2 | frag   32.64 S24U4 (4.16 TB/s) | skinny   21.86 b128o1v4u2 bad=15
7B B1 down     sm 96 stock   28.25us (4.81 TB/s) | lt   24.74 lt:66.448.5.2.0.3.35.0.0@96#2 | frag   39.54 S18U4 (3.43 TB/s) | skinny   22.57 b128o2v4u2 bad=15
7B B1 down     sm 88 stock   28.99us (4.68 TB/s) | lt   25.05 lt:66.393.3.2.0.1.35.0.0@88#1 | frag   39.65 S18U4 (3.42 TB/s) | skinny   23.25 b128o2v4u2 bad=15
7B B1 down     sm 72 stock   30.61us (4.44 TB/s) | lt   25.97 lt:66.486.5.2.0.1.35.0.0@72#4 | frag   53.96 S12U4 (2.52 TB/s) | skinny   25.23 b128o2v4u2 bad=15
7B B1 down     sm 56 stock   33.79us (4.02 TB/s) | lt   26.63 lt:66.486.4.2.0.1.35.0.0@56#3 | frag   54.65 S12U4 (2.48 TB/s) | skinny   29.32 b128o2v4u2 bad=15
7B B1 lm_head  sm148 stock  170.64us (6.39 TB/s) | lt  159.26 lt:66.393.1.0.0.1.35.0.0@96#0 | frag  328.09 S1U8 (3.32 TB/s) | skinny  147.64 b128o2v4u2 bad=15
7B B1 lm_head  sm112 stock  167.13us (6.52 TB/s) | lt  155.82 lt:66.393.1.0.0.1.35.0.0@96#0 | frag  330.17 S1U8 (3.30 TB/s) | skinny  147.48 b128o2v4u2 bad=15
7B B1 lm_head  sm 96 stock  169.06us (6.45 TB/s) | lt  157.06 lt:66.393.1.0.0.1.35.0.0@96#0 | frag  425.46 S1U8 (2.56 TB/s) | skinny  147.82 b128o2v4u2 bad=15
7B B1 lm_head  sm 88 stock  171.09us (6.37 TB/s) | lt  156.18 lt:66.393.1.0.0.1.35.0.0@96#0 | frag  425.74 S1U8 (2.56 TB/s) | skinny  147.96 b128o2v4u2 bad=15
7B B1 lm_head  sm 72 stock  178.00us (6.12 TB/s) | lt  161.30 lt:66.393.1.0.0.1.35.0.0@96#0 | frag  522.22 S1U8 (2.09 TB/s) | skinny  155.94 b128o2v4u2 bad=15
7B B1 lm_head  sm 56 stock  190.44us (5.72 TB/s) | lt  173.38 lt:66.393.1.0.0.1.35.0.0@96#0 | frag  622.84 S1U8 (1.75 TB/s) | skinny  189.47 b128o2v4u2 bad=15
7B B32 qkv      sm148 stock    7.88us (4.19 TB/s) | lt    8.15 lt:66.13.1.0.0.1.35.0.0@72#0 | frag     nan - (nan TB/s) | skinny     nan - bad=0
7B B32 qkv      sm112 stock   12.64us (2.61 TB/s) | lt    8.16 lt:66.13.1.0.0.1.35.0.0@72#0 | frag     nan - (nan TB/s) | skinny     nan - bad=0
7B B32 qkv      sm 96 stock   12.65us (2.61 TB/s) | lt    8.12 lt:66.13.1.0.0.1.35.0.0@72#0 | frag     nan - (nan TB/s) | skinny     nan - bad=0
7B B32 qkv      sm 88 stock   12.66us (2.61 TB/s) | lt    8.06 lt:66.13.1.0.0.1.35.0.0@72#0 | frag     nan - (nan TB/s) | skinny     nan - bad=0
7B B32 qkv      sm 72 stock   12.89us (2.56 TB/s) | lt    8.07 lt:66.13.1.0.0.1.35.0.0@72#0 | frag     nan - (nan TB/s) | skinny     nan - bad=0
7B B32 qkv      sm 56 stock   18.14us (1.82 TB/s) | lt    9.87 lt:66.27.1.0.0.0.35.0.0@56#4 | frag     nan - (nan TB/s) | skinny     nan - bad=0
7B B32 o        sm148 stock    8.29us (3.10 TB/s) | lt    7.17 lt:66.13.1.0.0.1.35.0.0@56#0 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 o        sm112 stock    7.83us (3.28 TB/s) | lt    7.18 lt:66.13.1.0.0.1.35.0.0@56#0 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 o        sm 96 stock   12.37us (2.08 TB/s) | lt    7.38 lt:66.13.1.0.0.1.35.0.0@56#0 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 o        sm 88 stock   12.37us (2.08 TB/s) | lt    7.31 lt:66.13.1.0.0.1.35.0.0@56#0 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 o        sm 72 stock   12.40us (2.07 TB/s) | lt    7.28 lt:66.13.1.0.0.1.35.0.0@56#0 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 o        sm 56 stock   12.70us (2.02 TB/s) | lt    7.26 lt:66.13.1.0.0.1.35.0.0@56#0 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 gate_up  sm148 stock   47.26us (5.75 TB/s) | lt   42.89 lt:66.13.1.0.0.1.35.0.0@0#3 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 gate_up  sm112 stock   49.45us (5.49 TB/s) | lt   44.28 lt:66.16.1.0.0.1.35.0.0@0#1 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 gate_up  sm 96 stock   48.18us (5.64 TB/s) | lt   46.77 lt:66.13.1.0.0.1.35.0.0@0#3 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 gate_up  sm 88 stock   47.71us (5.69 TB/s) | lt   45.95 lt:66.13.1.0.0.1.35.0.0@0#3 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 gate_up  sm 72 stock   57.53us (4.72 TB/s) | lt   48.37 lt:66.451.1.0.0.1.35.0.0@0#7 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 gate_up  sm 56 stock   54.82us (4.95 TB/s) | lt   50.96 lt:66.16.1.0.0.1.35.0.0@0#1 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 down     sm148 stock   26.50us (5.12 TB/s) | lt   25.75 lt:66.16.4.2.0.1.35.0.0@112#1 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 down     sm112 stock   28.70us (4.73 TB/s) | lt   26.09 lt:66.16.4.2.0.1.35.0.0@112#1 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 down     sm 96 stock   28.41us (4.78 TB/s) | lt   27.23 lt:66.451.5.2.0.3.35.0.0@96#2 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 down     sm 88 stock   31.22us (4.35 TB/s) | lt   27.44 lt:66.16.3.2.0.1.35.0.0@88#0 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 down     sm 72 stock   30.86us (4.40 TB/s) | lt   28.15 lt:66.35.5.2.0.1.35.0.0@72#1 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 down     sm 56 stock   34.59us (3.93 TB/s) | lt   28.77 lt:66.35.4.2.0.1.35.0.0@56#2 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 lm_head  sm148 stock  182.74us (5.96 TB/s) | lt  159.98 lt:66.13.1.0.0.1.35.0.0@0#2 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 lm_head  sm112 stock  177.98us (6.12 TB/s) | lt  162.66 lt:66.16.1.0.0.1.35.0.0@56#1 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 lm_head  sm 96 stock  187.58us (5.81 TB/s) | lt  167.65 lt:66.16.1.0.0.1.35.0.0@56#1 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 lm_head  sm 88 stock  183.47us (5.94 TB/s) | lt  170.62 lt:66.16.1.0.0.1.35.0.0@56#1 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 lm_head  sm 72 stock  190.83us (5.71 TB/s) | lt  178.90 lt:66.16.1.0.0.1.35.0.0@56#1 | frag     nan - (nan TB/s) | skinny     nan - bad=18
7B B32 lm_head  sm 56 stock  211.59us (5.15 TB/s) | lt  194.29 lt:66.16.1.0.0.1.35.0.0@56#1 | frag     nan - (nan TB/s) | skinny     nan - bad=18
32B B8 qkv      sm148 stock   13.59us (5.40 TB/s) | lt   13.59 lt:66.10.1.0.0.1.35.0.0@0#0 | frag   19.81 S12U4 (3.71 TB/s) | skinny     nan - bad=0
32B B8 qkv      sm112 stock   13.52us (5.43 TB/s) | lt   13.58 lt:66.10.1.0.0.1.35.0.0@0#0 | frag   19.96 S12U4 (3.68 TB/s) | skinny     nan - bad=0
32B B8 qkv      sm 96 stock   19.42us (3.78 TB/s) | lt   14.68 lt:66.393.1.0.0.1.35.0.0@56#0 | frag   22.01 S10U4 (3.33 TB/s) | skinny     nan - bad=0
32B B8 qkv      sm 88 stock   19.03us (3.86 TB/s) | lt   14.69 lt:66.393.1.0.0.1.35.0.0@56#0 | frag   24.02 S9U4 (3.06 TB/s) | skinny     nan - bad=0
32B B8 qkv      sm 72 stock   18.49us (3.97 TB/s) | lt   14.51 lt:66.393.1.0.0.1.35.0.0@56#0 | frag   32.42 S6U4 (2.26 TB/s) | skinny     nan - bad=0
32B B8 qkv      sm 56 stock   18.42us (3.99 TB/s) | lt   14.55 lt:66.393.1.0.0.1.35.0.0@56#0 | frag   32.56 S6U4 (2.25 TB/s) | skinny     nan - bad=0
32B B8 o        sm148 stock   12.28us (4.27 TB/s) | lt   11.10 lt:66.10.1.0.0.1.35.0.0@88#0 | frag   15.35 S18U4 (3.42 TB/s) | skinny   17.62 b128o4v8u1 bad=6
32B B8 o        sm112 stock   12.78us (4.10 TB/s) | lt   11.07 lt:66.10.1.0.0.1.35.0.0@88#0 | frag   16.15 S16U4 (3.25 TB/s) | skinny   21.61 b128o4v8u2 bad=6
32B B8 o        sm 96 stock   13.14us (3.99 TB/s) | lt   11.08 lt:66.10.1.0.0.1.35.0.0@88#0 | frag   18.43 S12U4 (2.84 TB/s) | skinny   25.44 b128o4v8u1 bad=6
32B B8 o        sm 88 stock   13.28us (3.95 TB/s) | lt   11.09 lt:66.10.1.0.0.1.35.0.0@88#0 | frag   18.51 S12U4 (2.83 TB/s) | skinny   26.09 b128o4v8u2 bad=6
32B B8 o        sm 72 stock   13.99us (3.75 TB/s) | lt   12.93 lt:66.393.5.2.0.1.35.0.0@72#1 | frag   20.82 S10U4 (2.52 TB/s) | skinny   30.87 b128o4v8u1 bad=6
32B B8 o        sm 56 stock   15.59us (3.36 TB/s) | lt   13.07 lt:66.393.4.2.0.1.35.0.0@56#2 | frag   25.08 S8U4 (2.09 TB/s) | skinny   39.41 b128o4v8u2 bad=6
32B B8 gate_up  sm148 stock   96.64us (5.86 TB/s) | lt   82.38 lt:66.10.1.0.0.1.35.0.0@0#3 | frag  107.56 S4U4 (5.26 TB/s) | skinny  158.21 b128o4v8u2 bad=6
32B B8 gate_up  sm112 stock  102.05us (5.55 TB/s) | lt   83.05 lt:66.393.1.0.0.1.35.0.0@0#2 | frag  127.86 S3U4 (4.43 TB/s) | skinny  203.75 b128o4v8u2 bad=6
32B B8 gate_up  sm 96 stock   96.84us (5.85 TB/s) | lt   85.01 lt:66.393.1.0.0.1.35.0.0@0#2 | frag  140.84 S4U4 (4.02 TB/s) | skinny  235.53 b128o4v8u2 bad=6
32B B8 gate_up  sm 88 stock   94.74us (5.98 TB/s) | lt   84.20 lt:66.393.1.0.0.1.35.0.0@0#2 | frag  172.58 S4U4 (3.28 TB/s) | skinny  255.44 b128o4v8u2 bad=6
32B B8 gate_up  sm 72 stock   93.11us (6.08 TB/s) | lt   86.73 lt:66.393.1.0.0.1.35.0.0@0#2 | frag  177.70 S3U4 (3.19 TB/s) | skinny  309.25 b128o4v8u1 bad=6
32B B8 gate_up  sm 56 stock  110.51us (5.12 TB/s) | lt   92.18 lt:66.393.1.0.0.1.35.0.0@0#2 | frag  225.85 S3U4 (2.51 TB/s) | skinny  394.68 b128o4v8u2 bad=6
32B B8 down     sm148 stock   47.71us (5.93 TB/s) | lt   47.20 lt:66.448.4.2.0.1.35.0.0@112#2 | frag   61.74 S18U4 (4.59 TB/s) | skinny   73.22 b128o4v4u2 bad=6
32B B8 down     sm112 stock   49.30us (5.74 TB/s) | lt   47.36 lt:66.448.4.2.0.1.35.0.0@112#2 | frag   65.86 S16U4 (4.30 TB/s) | skinny   91.56 b128o4v4u2 bad=6
32B B8 down     sm 96 stock   51.75us (5.47 TB/s) | lt   48.41 lt:66.393.12.2.0.1.35.0.0@96#1 | frag   81.00 S12U4 (3.50 TB/s) | skinny  106.45 b128o2v4u2 bad=6
32B B8 down     sm 88 stock   52.02us (5.44 TB/s) | lt   49.00 lt:66.393.11.2.0.1.35.0.0@0#1 | frag   81.96 S12U4 (3.45 TB/s) | skinny  110.55 b128o4v4u2 bad=6
32B B8 down     sm 72 stock   55.99us (5.06 TB/s) | lt   49.98 lt:66.448.8.2.0.3.35.0.0@72#2 | frag   92.22 S32U4 (3.07 TB/s) | skinny  130.30 b128o4v4u2 bad=6
32B B8 down     sm 56 stock   62.87us (4.50 TB/s) | lt   53.23 lt:66.448.8.2.0.3.35.0.0@72#2 | frag  115.58 S16U4 (2.45 TB/s) | skinny  168.91 b128o4v4u2 bad=6
32B B8 lm_head  sm148 stock  258.05us (6.03 TB/s) | lt  221.81 lt:66.10.1.0.0.1.35.0.0@56#1 | frag  736.95 S1U8 (2.11 TB/s) | skinny  420.98 b128o4v8u2 bad=6
32B B8 lm_head  sm112 stock  244.47us (6.37 TB/s) | lt  220.80 lt:66.393.1.0.0.1.35.0.0@112#0 | frag  878.46 S1U8 (1.77 TB/s) | skinny  547.95 b128o4v8u1 bad=6
32B B8 lm_head  sm 96 stock  254.53us (6.12 TB/s) | lt  225.31 lt:66.393.1.0.0.1.35.0.0@112#0 | frag 1017.63 S1U8 (1.53 TB/s) | skinny  636.08 b128o4v8u2 bad=6
32B B8 lm_head  sm 88 stock  246.53us (6.32 TB/s) | lt  227.49 lt:66.393.1.0.0.1.35.0.0@112#0 | frag 1027.45 S1U8 (1.52 TB/s) | skinny  691.45 b128o4v8u2 bad=6
32B B8 lm_head  sm 72 stock  258.42us (6.03 TB/s) | lt  235.39 lt:66.393.1.0.0.1.35.0.0@112#0 | frag 1302.38 S1U8 (1.20 TB/s) | skinny  841.42 b128o4v8u1 bad=6
32B B8 lm_head  sm 56 stock  292.89us (5.32 TB/s) | lt  252.54 lt:66.393.1.0.0.1.35.0.0@112#0 | frag 1596.46 S1U8 (0.98 TB/s) | skinny 1077.54 b128o4v8u2 bad=6

# Locked choices, 7B B8
148 {'qkv': 'lt:66.10.1.0.0.1.35.0.0@72#0', 'o': 'lt:66.10.1.0.0.1.35.0.0@56#0', 'gate_up': 'lt:66.10.1.0.0.1.35.0.0@0#2', 'down': 'lt:66.393.4.2.0.1.35.0.0@112#2', 'lm_head': 'lt:66.10.1.0.0.1.35.0.0@56#1'} attn target 112
112 {'qkv': 'lt:66.10.1.0.0.1.35.0.0@72#0', 'o': 'lt:66.10.1.0.0.1.35.0.0@56#0', 'gate_up': 'lt:66.393.1.0.0.1.35.0.0@0#1', 'down': 'lt:66.393.4.2.0.1.35.0.0@112#2', 'lm_head': 'lt:66.393.1.0.0.1.35.0.0@56#2'} attn target 112
96 {'qkv': 'lt:66.10.1.0.0.1.35.0.0@72#0', 'o': 'lt:66.10.1.0.0.1.35.0.0@56#0', 'gate_up': 'lt:66.393.1.0.0.1.35.0.0@0#1', 'down': 'lt:66.448.5.2.0.3.35.0.0@96#2', 'lm_head': 'lt:66.393.1.0.0.1.35.0.0@56#2'} attn target 112
88 {'qkv': 'lt:66.10.1.0.0.1.35.0.0@72#0', 'o': 'lt:66.10.1.0.0.1.35.0.0@56#0', 'gate_up': 'lt:66.393.1.0.0.1.35.0.0@0#1', 'down': 'lt:66.393.3.2.0.1.35.0.0@88#1', 'lm_head': 'lt:66.393.1.0.0.1.35.0.0@56#2'} attn target 72
72 {'qkv': 'lt:66.10.1.0.0.1.35.0.0@72#0', 'o': 'lt:66.10.1.0.0.1.35.0.0@56#0', 'gate_up': 'lt:66.448.1.0.0.1.35.0.0@56#5', 'down': 'lt:66.486.5.2.0.1.35.0.0@72#4', 'lm_head': 'lt:66.393.1.0.0.1.35.0.0@56#2'} attn target 72
56 {'qkv': 'lt:66.486.3.2.0.1.35.0.0@56#4', 'o': 'lt:66.10.1.0.0.1.35.0.0@56#0', 'gate_up': 'lt:66.393.1.0.0.1.35.0.0@0#1', 'down': 'lt:66.486.4.2.0.1.35.0.0@56#3', 'lm_head': 'lt:66.393.1.0.0.1.35.0.0@56#2'} attn target 56

# 7B B32 trace
BRK S148 span=4464 busy=4421 {'sampling/other': 116, 'norm/act/rope': 322, 'matmul:qkv': 248, 'kv_write': 78, 'attention': 1239, 'matmul:o': 243, 'matmul:gate_up': 1288, 'matmul:down': 686, 'matmul:down(reduce)': 96, 'matmul:lm_head': 184} mm/step 113.0
BRK T148 span=4260 busy=4217 {'sampling/other': 117, 'norm/act/rope': 324, 'matmul:qkv': 242, 'kv_write': 79, 'attention': 1237, 'matmul:o': 212, 'matmul:gate_up': 1160, 'matmul:down': 675, 'matmul:down(reduce)': 94, 'matmul:lm_head': 160} mm/step 113.0
BRK S112 span=5065 busy=5024 {'sampling/other': 103, 'norm/act/rope': 324, 'matmul:qkv': 376, 'kv_write': 74, 'attention': 1625, 'matmul:o': 232, 'matmul:gate_up': 1350, 'matmul:down': 741, 'matmul:down(reduce)': 103, 'matmul:lm_head': 175} mm/step 113.0
BRK X112 span=4716 busy=4668 {'sampling/other': 101, 'norm/act/rope': 329, 'matmul:qkv': 243, 'kv_write': 75, 'attention': 1626, 'matmul:o': 211, 'matmul:gate_up': 1232, 'matmul:down': 675, 'matmul:down(reduce)': 98, 'matmul:lm_head': 164} mm/step 113.0
BRK T112 span=4672 busy=4631 {'sampling/other': 108, 'norm/act/rope': 328, 'matmul:qkv': 243, 'kv_write': 75, 'attention': 1623, 'matmul:o': 211, 'matmul:gate_up': 1191, 'matmul:down': 678, 'matmul:down(reduce)': 99, 'matmul:lm_head': 161} mm/step 113.0
BRK S88 span=5115 busy=5074 {'sampling/other': 103, 'norm/act/rope': 329, 'matmul:qkv': 374, 'kv_write': 74, 'attention': 1526, 'matmul:o': 363, 'matmul:gate_up': 1303, 'matmul:down': 799, 'matmul:down(reduce)': 105, 'matmul:lm_head': 178} mm/step 113.0
BRK X88 span=4920 busy=4879 {'sampling/other': 98, 'norm/act/rope': 332, 'matmul:qkv': 242, 'kv_write': 75, 'attention': 1610, 'matmul:o': 212, 'matmul:gate_up': 1253, 'matmul:down': 875, 'matmul:down(reduce)': 90, 'matmul:lm_head': 172} mm/step 113.0
BRK T88 span=4691 busy=4651 {'sampling/other': 97, 'norm/act/rope': 334, 'matmul:qkv': 242, 'kv_write': 75, 'attention': 1542, 'matmul:o': 212, 'matmul:gate_up': 1253, 'matmul:down': 713, 'matmul:down(reduce)': 100, 'matmul:lm_head': 168} mm/step 113.0
BRK S72 span=5348 busy=5308 {'sampling/other': 100, 'norm/act/rope': 332, 'matmul:qkv': 378, 'kv_write': 75, 'attention': 1481, 'matmul:o': 365, 'matmul:gate_up': 1576, 'matmul:down': 786, 'matmul:down(reduce)': 111, 'matmul:lm_head': 186} mm/step 113.0
BRK X72 span=4907 busy=4867 {'sampling/other': 101, 'norm/act/rope': 335, 'matmul:qkv': 245, 'kv_write': 75, 'attention': 1478, 'matmul:o': 212, 'matmul:gate_up': 1374, 'matmul:down': 848, 'matmul:down(reduce)': 99, 'matmul:lm_head': 184} mm/step 113.0

# Our kernels: proj_lib.cu
```cpp
// P2 projection kernels: y[B,out] = x[B,in] * W[out,in]^T + bias, BF16, B<=8.
// Family A: cuBLASLt algorithms enumerated per SM-count target. Family B: "frag", a custom kernel that
// streams weights pre-packed in mma fragment order, so weight reads need no shared-memory staging.
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>
typedef unsigned u32; typedef unsigned short u16;
static thread_local char err[256];
#define LT(x) do{cublasStatus_t r=(x);if(r){snprintf(err,256,"cublas %d %s",(int)r,#x);return -1;}}while(0)
extern "C" const char*proj_error(){return err;}

// ---------------- family A ----------------
struct Lt{cublasLtMatmulDesc_t d;cublasLtMatrixLayout_t A,B,C;cublasLtMatmulAlgo_t algo;size_t ws;std::string name;};
static std::vector<Lt> lts; static cublasLtHandle_t H=nullptr;
// Appends distinct algorithms; returns how many were added. targets: SM counts given to the heuristic.
extern "C" int lt_enumerate(int in,int out,int batch,int bias,const int*targets,int nt,int per){
  if(!H)LT(cublasLtCreate(&H));
  std::set<std::string> seen; int added=0;
  for(int t=0;t<nt;t++){
    cublasLtMatmulDesc_t d;LT(cublasLtMatmulDescCreate(&d,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    cublasOperation_t T=CUBLAS_OP_T;LT(cublasLtMatmulDescSetAttribute(d,CUBLASLT_MATMUL_DESC_TRANSA,&T,sizeof T));
    if(targets[t]>0){int s=targets[t];LT(cublasLtMatmulDescSetAttribute(d,CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET,&s,sizeof s));}
    if(bias){cublasLtEpilogue_t e=CUBLASLT_EPILOGUE_BIAS;LT(cublasLtMatmulDescSetAttribute(d,CUBLASLT_MATMUL_DESC_EPILOGUE,&e,sizeof e));
      cudaDataType_t bt=CUDA_R_16BF;LT(cublasLtMatmulDescSetAttribute(d,CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,&bt,sizeof bt));}
    cublasLtMatrixLayout_t A,B,C;LT(cublasLtMatrixLayoutCreate(&A,CUDA_R_16BF,in,out,in));LT(cublasLtMatrixLayoutCreate(&B,CUDA_R_16BF,in,batch,in));LT(cublasLtMatrixLayoutCreate(&C,CUDA_R_16BF,out,batch,out));
    cublasLtMatmulPreference_t p;LT(cublasLtMatmulPreferenceCreate(&p));size_t mw=(size_t)32<<20;LT(cublasLtMatmulPreferenceSetAttribute(p,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&mw,sizeof mw));
    std::vector<cublasLtMatmulHeuristicResult_t> r(per);int n=0;
    if(cublasLtMatmulAlgoGetHeuristic(H,d,A,B,C,C,p,per,r.data(),&n)!=CUBLAS_STATUS_SUCCESS)n=0;
    for(int i=0;i<n;i++){
      int v[9]={0};const cublasLtMatmulAlgoConfigAttributes_t at[9]={CUBLASLT_ALGO_CONFIG_ID,CUBLASLT_ALGO_CONFIG_TILE_ID,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,CUBLASLT_ALGO_CONFIG_STAGES_ID,CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID,CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};
      size_t w;std::string s="lt";for(int j=0;j<9;j++){cublasLtMatmulAlgoConfigGetAttribute(&r[i].algo,at[j],&v[j],sizeof(int),&w);s+=(j?".":":")+std::to_string(v[j]);}
      if(!seen.insert(s).second)continue;
      lts.push_back({d,A,B,C,r[i].algo,r[i].workspaceSize,s+"@"+std::to_string(targets[t])+"#"+std::to_string(i)});added++;
    }
    cublasLtMatmulPreferenceDestroy(p);
  }
  return added;
}
extern "C" int lt_total(){return (int)lts.size();}
extern "C" const char*lt_name(int i){return lts[i].name.c_str();}
extern "C" int lt_run(int i,void*st,const void*W,const void*x,const void*bias,void*y,void*ws,size_t wsb){
  Lt&l=lts[i];if(l.ws>wsb){snprintf(err,256,"workspace");return -1;}
  if(bias)LT(cublasLtMatmulDescSetAttribute(l.d,CUBLASLT_MATMUL_DESC_BIAS_POINTER,&bias,sizeof bias));
  float a=1,b=0;LT(cublasLtMatmul(H,l.d,&a,W,l.A,x,l.B,&b,y,l.C,y,l.C,&l.algo,ws,l.ws,(cudaStream_t)st));return 0;
}
// ---------------- family B ----------------
// Packed layout: [M tile][K tile][32 lanes] of uint4 = the four A registers of m16n8k16.
__global__ void packK(const u16*W,int in,int out,uint4*P){
  int KT=in/16,MT=(out+127)/128*8;
  for(size_t i=blockIdx.x*256ull+threadIdx.x;i<(size_t)MT*KT*32;i+=gridDim.x*256ull){
    int l=i%32,kt=(i/32)%KT,mt=(i/32)/KT,r=mt*16+(l>>2),j=kt*16+2*(l&3);
    auto g=[&](int row,int col)->u32{if(row>=out)return 0;const u16*p=W+(size_t)row*in+col;return p[0]|((u32)p[1]<<16);};
    P[i]=make_uint4(g(r,j),g(r+8,j),g(r,j+8),g(r+8,j+8));
  }
}
__device__ __forceinline__ void mma(float4&c,const uint4&a,u32 b0,u32 b1){
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(c.x),"+f"(c.y),"+f"(c.z),"+f"(c.w):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
__device__ __forceinline__ u16 bf(float f){u32 b=__float_as_uint(f);b+=0x7fff+((b>>16)&1);return b>>16;}
template<int U>__global__ void fragK(const uint4*P,const u16*x,const u16*bias,u16*y,float*acc,u32*cnt,int in,int out,int B,int S){
  extern __shared__ __align__(16) u32 sm[];
  const int KT=in>>4,g=blockIdx.x/S,s=blockIdx.x%S,k0=(long long)KT*s/S,k1=(long long)KT*(s+1)/S,Kc=k1-k0;
  const int lane=threadIdx.x&31,w=threadIdx.x>>5;
  const uint4*wp=P+((size_t)(g*8+w)*KT+k0)*32+lane; uint4 q[U];
#pragma unroll
  for(int u=0;u<U;u++)q[u]=wp[(size_t)(u<Kc?u:Kc-1)*32];      // weight stream starts before x arrives
  for(int i=threadIdx.x;i<16*Kc;i+=256){int c=i/(2*Kc),h=i%(2*Kc);uint4 v=make_uint4(0,0,0,0);
    if(c<B)v=*(const uint4*)(x+(size_t)c*in+k0*16+h*8);
    *(uint4*)&sm[(h>>1)*64+c*8+(h&1)*4]=v;}
  __syncthreads();
  float4 c=make_float4(0,0,0,0);const int bo=(lane>>2)*8+(lane&3);
  for(int k=0;k<Kc;k+=U){
#pragma unroll
    for(int u=0;u<U;u++)if(k+u<Kc){const u32*b=sm+(k+u)*64+bo;mma(c,q[u],b[0],b[4]);int n=k+u+U;if(n<Kc)q[u]=wp[(size_t)n*32];}
  }
  const int col=2*(lane&3),row=w*16+(lane>>2);
  if(S==1){float*f=(float*)sm;__syncthreads();f[col*128+row]=c.x;f[(col+1)*128+row]=c.y;f[col*128+row+8]=c.z;f[(col+1)*128+row+8]=c.w;__syncthreads();}
  else{
    float*a=acc+(size_t)g*1024;atomicAdd(a+col*128+row,c.x);atomicAdd(a+(col+1)*128+row,c.y);atomicAdd(a+col*128+row+8,c.z);atomicAdd(a+(col+1)*128+row+8,c.w);
    __threadfence();__syncthreads();
    if(threadIdx.x==0)sm[0]=atomicAdd(cnt+g,1u);
    __syncthreads();if(sm[0]!=(u32)S-1)return;__threadfence();
  }
  const int cc=threadIdx.x>>5,r=lane*4;float4 v;
  if(S==1)v=*(float4*)((float*)sm+cc*128+r);
  else{float4*a=(float4*)(acc+(size_t)g*1024+cc*128+r);v=*a;*a=make_float4(0,0,0,0);if(threadIdx.x==0)cnt[g]=0;}
  const int R=g*128+r;
  if(cc<B&&R<out){float4 e=make_float4(0,0,0,0);
    if(bias){ushort4 z=*(const ushort4*)(bias+R);e=make_float4(__uint_as_float((u32)z.x<<16),__uint_as_float((u32)z.y<<16),__uint_as_float((u32)z.z<<16),__uint_as_float((u32)z.w<<16));}
    *(ushort4*)(y+(size_t)cc*out+R)=make_ushort4(bf(v.x+e.x),bf(v.y+e.y),bf(v.z+e.z),bf(v.w+e.w));}
}
extern "C" size_t frag_packed_bytes(int in,int out){return (size_t)((out+127)/128*8)*(in/16)*512;}
extern "C" int frag_pack(void*st,const void*W,int in,int out,void*P){packK<<<4096,256,0,(cudaStream_t)st>>>((const u16*)W,in,out,(uint4*)P);return (int)cudaGetLastError();}
// acc: zeroed float[groups*1024]; cnt: zeroed u32[groups]. The kernel restores both to zero.
extern "C" int frag_run(void*st,const void*P,const void*x,const void*bias,void*y,void*acc,void*cnt,int in,int out,int B,int S,int U){
  int G=(out+127)/128,KT=in/16;if(B>8||in%16||out%4||S<1||S>KT)return -2;
  size_t smb=(size_t)((KT+S-1)/S)*256;if(smb<4096)smb=4096;
  auto f=U==4?fragK<4>:U==8?fragK<8>:fragK<12>;
  if(smb>49152)cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)smb);
  f<<<G*S,256,smb,(cudaStream_t)st>>>((const uint4*)P,(const u16*)x,(const u16*)bias,(u16*)y,(float*)acc,(u32*)cnt,in,out,B,S);
  return (int)cudaGetLastError();
}
```
# Screen harness
```python
"""Isolated screen: every candidate at every SM count, over rotating distinct weight copies far beyond L2.
Same candidate pool and repetitions at each count. Usage: proj_screen.py out.jsonl model B sms"""
import json, random, sys
import torch
from proj import *
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import SkinnyGemmConfig, shape_dynamic_skinny_gemm
SHAPES = {"1.5B": dict(qkv=(1536, 2048, 1), o=(1536, 1536, 0), gate_up=(1536, 17920, 0), down=(8960, 1536, 0), lm_head=(1536, 151936, 0)),
          "7B": dict(qkv=(3584, 4608, 1), o=(3584, 3584, 0), gate_up=(3584, 37888, 0), down=(18944, 3584, 0), lm_head=(3584, 152064, 0)),
          "14B": dict(qkv=(5120, 7168, 1), o=(5120, 5120, 0), gate_up=(5120, 27648, 0), down=(13824, 5120, 0), lm_head=(5120, 152064, 0)),
          "32B": dict(qkv=(5120, 7168, 1), o=(5120, 5120, 0), gate_up=(5120, 55296, 0), down=(27648, 5120, 0), lm_head=(5120, 152064, 0))}
if __name__ == "__main__":
    out, model, B, sms = sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(s) for s in sys.argv[4].split(",")]
    f = open(out, "x"); torch.manual_seed(0); dev = "cuda"; torch.zeros(1, device=dev)
    ctx = {s: torch.cuda.GreenContext(num_sms=s) for s in sms}; streams = {s: c.Stream() for s, c in ctx.items()}
    ws = torch.empty(32 << 20, dtype=torch.uint8, device=dev); d0 = torch.cuda.default_stream().cuda_stream
    acc = torch.zeros(2000 * 1024, device=dev); cnt = torch.zeros(2000, dtype=torch.int32, device=dev)
    for name, (inn, o, hb) in SHAPES[model].items():
        nb = inn * o * 2; N = max(4, -(-(768 << 20) // nb))
        Ws = [torch.randn(o, inn, device=dev, dtype=torch.float32).mul_(0.02).to(torch.bfloat16) for _ in range(N)]
        Fs = [Frag(W, d0) for W in Ws]; x = torch.randn(B, inn, device=dev).to(torch.bfloat16)
        bias = torch.randn(o, device=dev).to(torch.bfloat16) if hb else None; bp = bias.data_ptr() if hb else None
        y = torch.empty(B, o, device=dev, dtype=torch.bfloat16)
        ref = (x.double() @ Ws[0].double().T + (bias.double() if hb else 0)); tol = None
        cands = {("lt", n): i for n, i in lt_candidates(inn, o, B, hb, [0] + sorted(set(sms))).items()}
        KT = inn // 16; G = -(-o // 128)
        for S in [] if B > 8 else sorted({s for s in (1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 18, 24, 32) if s <= KT // 4 and G * s <= 148 * 12 and -(-KT // s) * 256 <= 100000}):
            for U in (4, 8): cands["frag", f"S{S}U{U}"] = (S, U)
        if not hb:
            for bs in (128, 256):
                for opb in (1, 2, 4):
                    for vw, ku in ((8, 1), (8, 2), (4, 2)):
                        cands["skinny", f"b{bs}o{opb}v{vw}u{ku}"] = SkinnyGemmConfig(B, bs, opb, k_unroll=ku, vector_width=vw, static_k=inn)
        def go(k, c, j, st):
            if k[0] == "skinny": y.copy_(shape_dynamic_skinny_gemm(x, Ws[j], c)) if st == d0 else shape_dynamic_skinny_gemm(x, Ws[j], c); return
            if k[0] == "torch": torch.nn.functional.linear(x, Ws[j], bias)
            elif k[0] == "lt": ck(lib.lt_run(c, st, Ws[j].data_ptr(), x.data_ptr(), bp, y.data_ptr(), ws.data_ptr(), ws.numel()))
            else: ck(lib.frag_run(st, Fs[j].P.data_ptr(), x.data_ptr(), bp, y.data_ptr(), acc.data_ptr(), cnt.data_ptr(), inn, o, B, c[0], c[1]))
        cands["torch", "stock"] = 0; bad = set()
        ts = torch.nn.functional.linear(x, Ws[0], bias); base_err = (ts.double() - ref).abs().max().item()
        for k, c in cands.items():
            if k[0] == "torch": continue
            y.zero_()
            try: go(k, c, 0, d0); go(k, c, 0, d0)
            except Exception as ex: bad.add(k); f.write(json.dumps(dict(kind="error", proj=name, cand=k, error=str(ex)[:300])) + "\n"); continue
            torch.cuda.synchronize(); e = (y.double() - ref).abs().max().item()
            if not e <= 1.5 * base_err + 1e-6: bad.add(k)
            f.write(json.dumps(dict(kind="check", proj=name, cand=k, max_err=e, torch_err=base_err, ok=k not in bad)) + "\n")
        for s in sms:
            st = streams[s]; keys = [k for k in cands if k not in bad]; res = {k: [] for k in keys}
            graphs = {}; pool = torch.cuda.graph_pool_handle()
            for k in keys:   # replay from a CUDA graph, as the decoder does; removes host launch cost
                graphs[k] = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graphs[k], pool=pool, stream=st):
                    for j in range(N): go(k, cands[k], j, st.cuda_stream)
            with torch.cuda.stream(st):
                for rep in range(8):
                    random.Random(rep).shuffle(keys)
                    for k in keys:
                        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        a.record(); graphs[k].replay(); b.record(); b.synchronize(); res[k].append(a.elapsed_time(b) * 1e3 / N)
            del graphs
            med = {k: sorted(v[1:])[3] for k, v in res.items()}
            for k, v in med.items(): f.write(json.dumps(dict(kind="time", model=model, proj=name, B=B, sms=s, cand=k, us=v, raw=res[k], bytes=nb)) + "\n")
            bl = min((v, k) for k, v in med.items() if k[0] == "lt"); bf = min([(v, k) for k, v in med.items() if k[0] == "frag"] or [(float("nan"), ("", "-"))]); bs_ = min([(v, k) for k, v in med.items() if k[0] == "skinny"] or [(float("nan"), ("", "-"))]); t = med["torch", "stock"]
            print(f"{model} B{B} {name:8s} sm{s:3d} stock {t:7.2f}us ({nb/t/1e6:.2f} TB/s) | lt {bl[0]:7.2f} {bl[1][1]} | frag {bf[0]:7.2f} {bf[1][1]} ({nb/bf[0]/1e6:.2f} TB/s) | skinny {bs_[0]:7.2f} {bs_[1][1]} bad={len(bad)}", flush=True)
        f.flush(); del Ws, Fs
```
# Attention split logic (FlashInfer, excerpt)
```cpp
  // Waves of CTAs for multi-CTA KV when one wave gives at most 2 splits. Keep <= 4: the separate
  // reduction kernel needs base CTAs <= 2 x SMs (runFmhaReduction in fmhaReduction.cu).
  static constexpr int kMaxNumWavesForKvSplit = 4;
  static_assert(kMaxNumWavesForKvSplit >= 1 && kMaxNumWavesForKvSplit <= 4);
  // Raised splits need enough mainloop work to amortize extra CTA waves and KV reduction.
  static constexpr int kMinKvTilesPerMultiWaveSplit = 24;
  // Mode 2 (wave fill): splits up to the largest CGA cluster, within this many waves. More than
  // 4 waves is fine here: base CTAs are at most the SM count whenever one wave gives a split.
  static constexpr int kMaxWaveFillKvSplits = 16;
  static constexpr int kMaxNumWavesForWaveFillKvSplit = 8;
  // Mode 2 above this one-wave split: the 4-wave split capped at 16.
  static constexpr int kMaxOneWaveSplitsForWaveFill = 8;
  // Mode 2 minimum attention window (from max_seq_len or the window size) per raised split.
  static constexpr int kMinKvTokensPerWaveFillSplit = 4096;
  // Max KV splits per CGA cluster, and the per-CTA KV length up to which clamping to it pays off.
  static constexpr int kMaxCgaSmemReductionCtasPerSeqKv = 16;
  static constexpr int kMaxSeqLenKvPerCtaForCgaClamp = 4096;

    // Force GmemReduction if CgaSmemReduction would need more than one wave (cluster occupancy
    // limit). TODO: find a better heuristic of using CgaSmemReduction.
    if (isCgaSmemReduction(selectKernelParams.mMultiCtasKvMode)) {
      int maxActiveClusters = 1;
      cuErrCheck(cuOccupancyMaxActiveClusters(&maxActiveClusters, func, &launch_config));
      if (maxActiveClusters * ctaLaunchParams.mClusterDimX <
          ctaLaunchParams.mNumCtasX * ctaLaunchParams.mNumCtasY * ctaLaunchParams.mNumCtasZ) {
        selectKernelParams.mForceGmemReduction = true;
        selectKernelParams.mMultiCtasKvMode = MultiCtasKvMode::GmemReduction;
        selectKernel(params, selectKernelParams);
        std::tie(func, kernelMeta) = loadKernel(params, selectKernelParams);
        computeCtaAndClusterConfig(ctaLaunchParams, params, kernelMeta, selectKernelParams,
                                   allowMultiWaveKvSplit);
        if (allowMultiWaveKvSplit && selectKernelParams.mSelectNewKernel) {
          return false;
        }
        FLASHINFER_CHECK(!selectKernelParams.mSelectNewKernel,
                         "trtllm-gen kernel selection did not converge after CgaSmemReduction "
                         "fallback to GmemReduction.");
        if (!fitsMultiCtasKvScratch(params, kernelMeta, ctaLaunchParams, totalNumCtas)) {
          return false;
        }
        // Rebuild kernelParams: setKernelParams uses kernelMeta (TMA descriptors, tile shapes)
        // which changed when switching from CgaSmemReduction to GmemReduction kernel.
        kernelParams =
            KernelParams::setKernelParams(params, kernelMeta, ctaLaunchParams.mMaxNumCtasQ,
                                          ctaLaunchParams.mMaxNumCtasKv, totalNumCtas);
        buildLaunchConfig(launch_config, launch_attribute, kernelMeta, ctaLaunchParams, params);
        setNonPortableClusterIfNeeded(func, ctaLaunchParams);
      }
    }

    IKL_LOG_DEBUG(
            if (targetTileSizePerCtaKv <= 1024) {
              tunedMaxNumCtasPerSeqKv = targetMaxNumCtasPerSeqKv;
            }
          }
        }
      }
      // Compute numCtasPerSeqKv. One wave leaves SMs idle when it gives few splits, so use more
      // waves: shorter CTAs also balance mixed KV lengths. Not for MLA (own rules). Base CTAs
      // must not exceed the counters the launcher allocates: round_up(max(B x Hq, SMs), 8).
      int64_t const baseNumCtas = static_cast<int64_t>(numCtasX) * numCtasY * numCtasZ;
      int64_t const oneWaveSplits = params.mMultiProcessorCount / baseNumCtas;
      int64_t const numCounters = std::max<int64_t>(
          static_cast<int64_t>(params.mBatchSize) * params.mNumHeadsQ, params.mMultiProcessorCount);
      bool const multiWaveAllowed = allowMultiWaveKvSplit && !isMlaGenKernel(params) &&
                                    baseNumCtas <= (numCounters + 7) / 8 * 8;
      bool const waveFill = multiWaveAllowed && multiWaveKvSplitMode() == 2 && oneWaveSplits >= 1 &&
                            oneWaveSplits < kMaxWaveFillKvSplits;
      bool const multiWave = multiWaveAllowed && !waveFill && oneWaveSplits <= 2;
      int64_t const numWaves = multiWave ? kMaxNumWavesForKvSplit : 1;
      int32_t const oneWaveNumCtasPerSeqKv = static_cast<int32_t>(
          std::min<int64_t>(tunedMaxNumCtasPerSeqKv, std::max<int64_t>(1, oneWaveSplits)));
      int64_t multiWaveNumCtasPerSeqKv = std::min<int64_t>(
          tunedMaxNumCtasPerSeqKv,
          std::max<int64_t>(1, numWaves * params.mMultiProcessorCount / baseNumCtas));
      if (multiWave) {
        // Use the effective window and this kernel's KV step, not the history capacity alone.
        // Cap only the opt-in increase; the stock split remains valid for shorter mainloops.
        int64_t const maxSplitsForMainloop =
            maxAttentionWindow /
            (static_cast<int64_t>(kMinKvTilesPerMultiWaveSplit) * kernelMeta.mStepKv);
        int64_t const cappedSplits = std::max<int64_t>(
            oneWaveNumCtasPerSeqKv, std::min(multiWaveNumCtasPerSeqKv, maxSplitsForMainloop));
        if (cappedSplits < multiWaveNumCtasPerSeqKv && cappedSplits > oneWaveNumCtasPerSeqKv) {
          // A mainloop-limited grid may leave a mostly empty last wave. Use a partial increase
          // only when its CTA slots are better utilized than the stock split's.
          int64_t const stockWaves =
              flashinfer::ceil_div(baseNumCtas * oneWaveNumCtasPerSeqKv,
                                   static_cast<int64_t>(params.mMultiProcessorCount));
          int64_t const cappedWaves = flashinfer::ceil_div(
              baseNumCtas * cappedSplits, static_cast<int64_t>(params.mMultiProcessorCount));
          multiWaveNumCtasPerSeqKv =
              cappedSplits * stockWaves > oneWaveNumCtasPerSeqKv * cappedWaves
                  ? cappedSplits
                  : oneWaveNumCtasPerSeqKv;
        } else {
          multiWaveNumCtasPerSeqKv = cappedSplits;
        }
      }
      if (waveFill) {
        int64_t const sm = params.mMultiProcessorCount;
        int64_t const window = maxAttentionWindow;
        int64_t const maxSplits = std::min<int64_t>(tunedMaxNumCtasPerSeqKv, kMaxWaveFillKvSplits);
        multiWaveNumCtasPerSeqKv = oneWaveNumCtasPerSeqKv;
        if (oneWaveSplits > kMaxOneWaveSplitsForWaveFill) {
          int64_t const splits =
              std::min<int64_t>(maxSplits, kMaxNumWavesForKvSplit * sm / baseNumCtas);
          if (splits > oneWaveNumCtasPerSeqKv &&
              flashinfer::ceil_div(window, splits) >= kMinKvTokensPerWaveFillSplit) {
            multiWaveNumCtasPerSeqKv = splits;
          }
        } else {
          // A nearly empty last wave costs a full wave when KV lengths are similar: take the
          // largest split whose fill (CTAs / CTA slots of its waves) is >= 4/5 of the fullest's.
          auto slots = [&](int64_t splits) {
            return flashinfer::ceil_div(baseNumCtas * splits, sm) * sm;
          };
          int64_t lastSplits = oneWaveNumCtasPerSeqKv;
          int64_t fullest = oneWaveNumCtasPerSeqKv;
          for (int64_t splits = lastSplits + 1;
               splits <= maxSplits && baseNumCtas * splits <= kMaxNumWavesForWaveFillKvSplit * sm &&
               flashinfer::ceil_div(window, splits) >= kMinKvTokensPerWaveFillSplit;
               ++splits) {
            lastSplits = splits;
            if (splits * slots(fullest) > fullest * slots(splits)) fullest = splits;
          }
          for (int64_t splits = lastSplits; splits > oneWaveNumCtasPerSeqKv; --splits) {
            if (5 * splits * slots(fullest) >= 4 * fullest * slots(splits)) {
              multiWaveNumCtasPerSeqKv = splits;
              break;
            }
          }
        }
      }
      // The grid must fit in int32.
      ctaLaunchParams.mMultiWaveKvSplit = multiWaveNumCtasPerSeqKv != oneWaveNumCtasPerSeqKv &&
                                          multiWaveNumCtasPerSeqKv * baseNumCtas <= INT32_MAX;
      numCtasPerSeqKv = ctaLaunchParams.mMultiWaveKvSplit
                            ? static_cast<int32_t>(multiWaveNumCtasPerSeqKv)
                            : oneWaveNumCtasPerSeqKv;
      // Clamp >16 splits to 16 so small-batch long-KV decode keeps the CGA reduction.
      // Benchmarked: 16-split CGA beats >16-split GMEM while each CTA walks <= 4096 KV tokens;
      // beyond that, the extra CTAs win.
      // Multi-token (spec-decode) D256 is excluded: the clamp measured slightly slower there.
      if (numCtasPerSeqKv > kMaxCgaSmemReductionCtasPerSeqKv &&
          (params.mMaxSeqLenQ == 1 || params.mHeadDimV != 256) && params.mHeadDimV < 512 &&
          !isDsv3MinLatencyMode && !selectKernelParams.mForceGmemReduction &&
          isSwapsMmaAbForGenerationKernel(selectKernelParams.mKernelType) &&
          flashinfer::ceil_div(maxAttentionWindow, kMaxCgaSmemReductionCtasPerSeqKv) <=
              kMaxSeqLenKvPerCtaForCgaClamp &&
          (isCgaSmemReduction(selectKernelParams.mMultiCtasKvMode) ||
           (isGmemReduction(selectKernelParams.mMultiCtasKvMode) &&
            hasCgaSmemReductionKernel(params, selectKernelParams)))) {
        numCtasPerSeqKv = kMaxCgaSmemReductionCtasPerSeqKv;
      }
      // Update the numCtasX.
      numCtasX *= numCtasPerSeqKv;
      // The current total number of CTAs.
      int totalNumCtas = numCtasX * numCtasZ * numCtasY;
      // Disable the multiCtasKvMode if there is only one CtaKv.
      if (numCtasPerSeqKv <= 1) {
        selectKernelParams.mMultiCtasKvMode = MultiCtasKvMode::Disabled;
        // Enable the persistent scheduler for better performance.
        selectKernelParams.mTileScheduler = TileScheduler::Persistent;
        // Need to select a different kernel.
        selectKernelParams.mSelectNewKernel = true;
      } else if (totalNumCtas < params.mMultiProcessorCount && isMlaGenKernel(params) &&
                 !isSparseMla(params.mSparseMlaType) && selectKernelParams.mTileSizeKv == 128 &&
                 getEnvUseTileSizeKv64ForTrtllmGen()) {
        // Use smaller tileSizeKv to fully utilize the SMs.
        selectKernelParams.mTileSizeKv = 64;
        // Need to select a different kernel.
        selectKernelParams.mSelectNewKernel = true;
      }

      // The P32 cubin inventory contains an H576/V512 CGA kernel for the split-V
      // headDimPerCtaV=128 form. Let the first selection pass split V, then use CGA for the
      // exact one-token decode shape when the matching dtype-specific cubin is registered.
      bool const useMlaH512Cga = isDsv3MinLatencyMode && params.mMaxSeqLenQ == 1 &&
                                 selectKernelParams.mNumTokensPerPage == 32 &&
                                 selectKernelParams.mHeadDimPerCtaV == 128 &&
                                 selectKernelParams.mTileSizeQ == 16 &&
                                 hasCgaSmemReductionKernel(params, selectKernelParams);
      bool const useCgaSmemReduction =
          (!isDsv3MinLatencyMode && params.mHeadDimV < 512) || useMlaH512Cga;

      // Enable the CgaSmemReduction if the numCtasPerSeqKv <= 16 as the maximum cluster dimension
      // is 16. The swapsMmaAbForGeneration kernels, and token-sparse MQA of either kernel type,
      // ship CgaSmemReduction variants.
      // Other headDimV >= 512 shapes remain excluded because the cubin inventory is incomplete,
      // and tileSizeQ >= 32 CGA variants can exceed the device shared-memory limit.
      if (useCgaSmemReduction && numCtasPerSeqKv > 1 && numCtasPerSeqKv <= 16 &&
          (isSwapsMmaAbForGenerationKernel(selectKernelParams.mKernelType) ||
           params.isSparseMqa()) &&
          isGmemReduction(selectKernelParams.mMultiCtasKvMode) &&
          !selectKernelParams.mForceGmemReduction) {
        selectKernelParams.mMultiCtasKvMode = MultiCtasKvMode::CgaSmemReduction;
        // Need to select a different kernel.
        selectKernelParams.mSelectNewKernel = true;
      }

      // Add the debug info when multiCtasKvMode is enabled.
```
