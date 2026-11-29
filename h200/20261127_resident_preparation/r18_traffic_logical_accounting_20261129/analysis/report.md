# R18 physical traffic and analytical useful demand

Logical demand/FLOPs derive from pinned BF16 checkpoint headers and actual selected input IDs. They are not physical traffic or actual issued work. Aggregate near-one read/demand ratios do not prove address-level exactly-once access, weight/KV attribution or absence of reuse. No cross-UUID causal comparison, clean latency/BW, energy, SRAM or area conclusion.

GPU `GPU-133eaf48-6939-6bf7-d59b-6c440cf45ce0`; three independent conditioned full-graph B1/C4096 counter ranges. Actual graph placement and strict full64 dual HF gates passed in the bound raw review. Clean clock gates failed; three-tick counter ranges differ from63-tick aggregate clean timing. Clean bandwidth remainsNA.

| Acquisition | DRAM read / logical tick sum | DRAM read / window-unique logical inputs | Analytical useful FLOP / physical R+W byte |
|---|---:|---:|---:|
| 0 | 1.000556473 | 3.001656376 | 1.064665781 |
| 1 | 1.000558861 | 3.001663539 | 1.064659484 |
| 2 | 1.000561450 | 3.001671308 | 1.064659239 |

Per-tick logical weight input is63,970,617,344bytes, with norms/biases and untied output head included. Three-tick logical main-input sum is195,136,253,952bytes and window-unique demand65,045,700,608bytes. Useful operation counts include main linear and attention FLOPs; RoPE, scheduler metadata, padding and dynamic issued work remain omitted.

The physical totals are consistent with aggregate repeated weight-sized input demand. That agreement cannot identify individual addresses, decompose measured KV traffic or establish a compulsory-DRAM bound. L2 requested bytes are not a hit rate. Backend actual attention lengths are unavailable beyond the controlled barrier and token ledger; the pinned accounting formula is an analytical convention, not a newly queried backend measurement.

Original files and all77raw-review inputs were rehashed read-only. Exact hashes are in `../results/accounting.json`; the raw current traffic archive remains separately verified. No original or archived run was modified.

- Limitation R18_physical_logical_accounting_scope: Three current DRAM-read/logical-demand ratios are1.00055647to1.00056145, but aggregate agreement does not identify weight/KV addresses or prove compulsory traffic, exact-once access, absence of reuse or a clean bandwidth limit. UsefulFLOPs are analytical, not issued work.. Evidence: results/accounting.json. Tried: Reused exact checkpoint-header/manifest hashes and validated unchanged accounting helper; rehashed all77independent raw-review inputs and checked selected3tick token ledgers. No GPU use or altered original artifacts.. Resume: Collect matched native/decoder counter and timing scopes plus validated per-kernel/address evidence where required. Keep clock-rejected clean joinsNA and backend actual attention lengths unresolved; do not replace measured HBM bytes with logical counts..
