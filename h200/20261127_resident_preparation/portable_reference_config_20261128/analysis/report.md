# Exact full-length portable reference configuration

CPU-only preparation. No GPU capture, correctness certificate or serving result.

The pinned original lo4096development trace (seed102,30requests,Poisson rate1.0) is retained in full. Its longest request requires5073output tokens. The materialized configuration retains its full prompt and output count, sets both source model capacity and strict cache capacity to prompt+5073, keepsBF16/seed20261013 and3warmups/3trials, and records the required explicit `--generated-tokens 5073` argument. The rate is a deterministic input, not a chosen H200capacity. The historical template hash is removed from the new config and replaced by hashes of the actual materialized bytes.

ThreeCPUtests passed: real5073-token full-shape binding and template immutability; wrong model/precision/seed/alternate/eager input route rejection; missing request and changed sealed trace rejection. No outputs were shortened or replaced. `results/config_CPU_review.json` pins source/template/trace/config identity and records pending work.

Canonical portable input integration remains unapplied while job16295410 is pending/running. At its terminal safe boundary, review/promote the complete adapter set, freeze a new allocated session and acquire the full optimized source/default dynamic/unchanged StaticCache outputs. Then recompute the strict token/provenance certificate before serving. This configuration alone cannot be submitted as a qualified experiment or justify timing reuse.
