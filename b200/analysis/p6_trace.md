# Why 7B batch 32 loses about 10% on any reduced SM count

One instrumented trial per variant (`runs/*-p6/breakdown-7B-b32.jsonl`); kernel busy time, not headline timing.

| variant | busy us/step | attention us | matmul us | attention grid |
|--|--:|--:|--:|--|
| S148 | 4421 | 1239 | 2745 | 1x4x32 = 128 CTAs |
| T148 | 4217 | 1237 | 2542 | 1x4x32 = 128 CTAs |
| S112 | 5024 | 1625 | 2978 | 1x4x32 = 128 CTAs |
| X112 | 4668 | 1626 | 2623 | 1x4x32 = 128 CTAs |
| T112 | 4631 | 1623 | 2583 | 1x4x32 = 128 CTAs |
| S88 | 5074 | 1526 | 3123 | 1x4x32 = 128 CTAs |
| X88 | 4879 | 1610 | 2845 | 1x4x32 = 128 CTAs |
| T88 | 4651 | 1542 | 2687 | 1x4x32 = 128 CTAs |
| S72 | 5308 | 1481 | 3402 | 1x4x32 = 128 CTAs |
| X72 | 4867 | 1478 | 2961 | 1x4x32 = 128 CTAs |
| T72 | 4672 | 1469 | 2788 | 1x4x32 = 128 CTAs |

Attention launches one CTA per request and KV head: 32 x 4 = 128. That fits one wave on 148 SMs and needs two on 72 to 112, which matches the flat loss. Attention accounts for 386 of the 414 us added from T148 to T112. The attention settings tried in P2/P6 (`sm_target` up to 222) cannot split this case; at least 256 is needed. Occupancy (one CTA per SM) is inferred, not measured. Larger splits are tested in P8.
