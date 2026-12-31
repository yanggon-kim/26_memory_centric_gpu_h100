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

## Reading

- The HBM read ceiling does not fall with SM count (about 7.3 TB/s from 148 to 72 SMs), but reaching it with fewer SMs needs more loads in flight per SM. With 4 loads x 2 blocks/SM, 72 SMs lose 41%; with 4 loads x 8 blocks/SM they lose nothing.
- Decoder recovery, 7B B8 at 72 SMs (trace, `p3_roofline.md`): attention 2.60 TB/s with the full-GPU split setting (X72), 3.65 with the setting retuned for 72 (T72), 3.81-4.15 at 96-148. Retuned matmuls recover gate/up from 5.64 to 6.04 TB/s against 6.63 at 148.
- This supports 'fewer SMs issue too few parallel requests unless the kernel is retuned'. It does not isolate a hardware unit (address generation, queues or return paths).
- Competing explanations not excluded: L2 slice/port locality per allocation, scheduling waves and tails, launch and barrier overhead in short kernels (qkv, o), and scalar work in attention. Stall counters were denied.
- The pointer chase is higher at 56 than at 72 SMs with one run per point; it is unexplained and not used for any claim.
- Shares slightly above 100% (B1 LM head) mean the synthetic stream is a measured best case, not a hard limit; cache reuse is possible.
