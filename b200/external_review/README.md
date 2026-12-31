# External kernel review

Text-only review by Codex (`gpt-6.3-astra`, high effort). It ran nothing. `codex_kernel_prompt.md` is exactly what was sent; `codex_kernel_review.md` is the answer. Its numbers for gains are estimates.

| Point | Assessment |
|---|---|
| Split attention KV further at B32/B64 | Accepted; same idea found independently from the library source. Tested in P8 |
| cuBLASLt candidates were deduplicated without the SM target | Correct. `p8_screen.py` keeps the target and adds explicit configurations |
| Custom `gqa4096` attention kernel | Compiled with one missing include; tested in isolation by `p8_gqa_test.py` |
| Prompt said matmuls add 23 us at B32/112 SMs | Correct objection: the trace gives 41 us. Published tables already used the trace |
| Trace categories exceed busy time | Correct: kernels overlap slightly, so component times are sums, busy time is a union |
| Correctness screen uses one input | Accepted; P8 checks two inputs per SM count on the green-context stream, and every finalist is checked in the decoder against FP32 |
| One-CTA-per-SM waves are inferred | Correct; stays labeled as inference |
