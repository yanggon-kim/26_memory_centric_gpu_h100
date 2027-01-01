# Full-GPU baseline with the existing attention kernel

Requested by the owner. E148 = full GPU, same matmul choices, FlashInfer attention. T148 = full GPU with its own best kernels, which are the new attention kernel here. Three fresh starts, separate from the main confirmation. 7B B8, 14B B8 already use the existing attention kernel on the full GPU; for 32B B8 the two differ by 0.03% in selection.

| case | E148 ms | T148 ms | SMs | vs existing-kernel full GPU % | verdict | vs best full GPU % | verdict |
|--|--:|--:|--:|--:|--|--:|--|
| 7B-b32 (0/270 excluded) | 4.2107 | 4.1932 | 80 | +3.59 [+3.09, +3.71] | pass | +4.02 [+3.37, +4.08] | pass |
| 7B-b32 (0/270 excluded) | 4.2107 | 4.1932 | 72 | +5.07 [+4.47, +5.19] | inconclusive | +5.51 [+4.77, +5.56] | inconclusive |
| 7B-b64 (30/270 excluded) | 5.4093 | 5.3960 | 80 | +5.86 [+5.73, +6.03] | fail | +6.12 [+5.98, +6.20] | fail |
| 7B-b64 (30/270 excluded) | 5.4093 | 5.3960 | 72 | +7.54 [+7.38, +7.72] | fail | +7.80 [+7.62, +7.89] | fail |
