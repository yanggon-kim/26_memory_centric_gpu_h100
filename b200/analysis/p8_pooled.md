# All confirmation starts pooled

Slowdown against the tuned full GPU of the same start. Main = the three starts used for the headline verdict. Pooled adds later starts with the same locked kernels; it was added after a later start read higher than the main ones at 7B B32.

| case | SMs | starts | per start % (median ratio) | main % | main verdict | pooled % | pooled verdict |
|--|--:|--:|--|--:|--|--:|--|
| 7B-b32 | 80 | 6 | +3.3, +2.9, +3.2, +4.0, +3.4, +4.0 | +3.18 [+2.87, +3.40] | pass | +3.36 [+3.06, +4.04] | pass |
| 7B-b32 | 72 | 9 | +4.8, +4.3, +4.6, +5.5, +4.8, +5.5, +4.9, +4.7, +5.5 | +4.59 [+4.15, +4.81] | pass | +4.81 [+4.58, +5.52] | inconclusive |
| 7B-b32 | 64 | 3 | +6.6, +6.3, +7.3 | - | - | +6.54 [+6.24, +7.48] | fail |
| 7B-b8 | 80 | 3 | +2.7, +2.3, +2.3 | +2.30 [+2.22, +2.79] | pass | +2.30 [+2.22, +2.79] | pass |
| 7B-b8 | 72 | 3 | +5.5, +5.1, +5.2 | +5.12 [+5.04, +5.62] | fail | +5.12 [+5.04, +5.62] | fail |
| 7B-b64 | 80 | 6 | +5.4, +5.4, +5.3, +6.1, +6.1, +6.1 | +5.39 [+5.02, +5.51] | fail | +5.90 [+5.00, +6.15] | fail |
| 7B-b64 | 72 | 6 | +7.0, +7.0, +6.9, +7.8, +7.8, +7.6 | +7.04 [+6.84, +7.13] | fail | +7.40 [+6.69, +7.83] | fail |
| 14B-b8 | 80 | 3 | +1.9, +2.6, +2.5 | +2.39 [+1.90, +2.74] | pass | +2.39 [+1.90, +2.74] | pass |
| 14B-b8 | 72 | 6 | +3.4, +3.8, +3.9, +3.2, +3.7, +3.3 | +3.76 [+3.37, +4.07] | pass | +3.66 [+3.29, +3.77] | pass |
| 14B-b8 | 64 | 3 | +5.9, +6.6, +6.1 | - | - | +6.15 [+5.89, +6.59] | fail |
| 32B-b8 | 80 | 3 | +3.2, +3.5, +3.5 | +3.45 [+3.15, +3.48] | pass | +3.45 [+3.15, +3.48] | pass |
| 32B-b8 | 72 | 3 | +3.8, +4.1, +4.1 | +4.10 [+3.83, +4.13] | pass | +4.10 [+3.83, +4.13] | pass |
