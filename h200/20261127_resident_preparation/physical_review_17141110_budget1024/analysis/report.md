# Accepted H200 C1024 whole/chunk1024 physical control

Three fresh paired acquisitions passed independent source, exact full64 dual-HF, selected app-range replay, physical counters, process/monitor and strict archive gates. Both budgets execute one prefill step for the1024-token prompt.

| Acquisition | Whole DRAM GB | Chunk DRAM GB | DRAM chunk/whole | L2 chunk/whole |
|---:|---:|---:|---:|---:|
| 0 | 126.993595 | 127.008771 | 1.000119502 | 0.998079731 |
| 1 | 126.947882 | 126.981986 | 1.000268638 | 0.997719983 |
| 2 | 126.936656 | 126.993852 | 1.000450583 | 1.001785542 |

DRAM totals are nearly equal in this one-step control; retain the small measured differences. This is physical traffic for complete prefill plus its first selected token. It does not establish a multi-chunk advantage, clean TTFT, achieved bandwidth, serving goodput or energy. Profiler/event intrusion, observed inference JIT and sampled clock variability remain timing limitations. Cold means no KV/prefix reuse, not cold weights.

The separate budget4096 comparison retained two pairs before NVCC rejected the host compiler in acquisition2 whole; it is incomplete and is not pooled into this accepted result. Raw proofs: results/review.json; paired derivation: results/paired_traffic.json.
