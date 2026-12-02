# Qualified H200 4096-output conditioned eager baseline

Three independent acquisitions and30 timed trials qualify fullGPU Qwen2.5-32B-Instruct BF16 decode, batch1, initial context4096 and4096 generated outputs. Aggregate decode latency is **20.848011ms/tick**, hierarchical95%CI **20.806122–20.933975**. Rate is **47.966207tokens/s**,95%CI **47.769237–48.062778**. The estimate is the median of acquisition medians, bootstrapped over acquisitions then trials with10000 draws and seed20261013.

Each acquisition uses three warmups and ten timed trials. The30 trials contain122850 timed decode ticks (4095per trial); prefill, the first selected token and fixed memory_settle_v3 conditioning are excluded. The initial4096-token context grows during output generation. This aggregate does not measure fixed-context per-token latency or tail distributions.

## Qualification and provenance

Full4096-token outputs match fresh HF dynamic-cache and unchanged StaticCache references, each with three warmups and three trials. The independent reader reproduces workload/model/runtime/source/UUID/conditioning/isolation checks, every acquisition clock gate and both interval estimates. Pooled clocks are constant1980MHz SM/3201MHz memory; continuous thermal qualification passes.

GPU: `GPU-7d0bbfe3-92f7-fb8c-7405-8c7b532b5e70`. Numerical source: `b4e36c377add6345b7f409330a35db20c9c0ea925719fde0c12b8c6d89b8cd1b`. Model revision: `5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd`. PrecisionBF16; seed20261013; full132SM eager path. Exact frozen sources, command records, raw monitor samples and output provenance are pinned in `results/external_review.json`.

The actual independent review command is recorded in `results/review_command.json`. It requires terminal Slurm state and writes only to an observer output. For another reproduction, select a fresh output filename; the reader refuses to overwrite an existing output. Nine CPU contracts cover the retained-oracle reader compatibility and original terminal/partial/signature rejection gates.

## Limits and interpretation

This is a conditioned eager aggregate baseline. Fixed untimed memory_settle_v3 changes cache history. No optimizedgraph, ordinaryTTFT, per-token tails,8Kprompt injection, mixed-step fractions, loaded serving, physicalHBMbandwidth or primaryenergy result is qualified. Accepted512/2048 baselines use separate physical UUIDs/source epochs; no causal output-length ratio or pooled crossshape estimate is claimed. Optimized SM restriction remains blocked under its separate evidence.

The companion optimized32K pilot remains rejected: its timed SM clocks reached1740MHz, with recorded NVML software-power-cap indications. The diagnosis does not qualify its timing or establish causation for each excursion. Original sealed pilot evidence is untouched; no unchanged favourable-clock retry or system setting change was made. See `../clock_rejection_review_16473859/analysis/report.md` and the central limitations register.

## Closeout

Slurm COMPLETED0:0,15:20:38–17:20:23UTC on2026-12-02,7185s and two allocatedH200s: **3.991667GPU-hours**. Five original archive hashes and every member were independently verified by `../allocation_closeout_16473859/review.py`. Total campaign accounting includes this allocation once.

Longoutput archive SHA256: `5efabd549dd485092e9ffe41a19bd1e542082dda6efb27ed24e5ca7b35f5d352`. Full archive paths, hashes and manifests are in `../allocation_closeout_16473859/results/closeout.json`. Original run metadata was not changed.

Next work: preserve all accepted baselines; at the verified terminal boundary pull ff-only and verify7843c845/f2bc4f90, then complete the bounded producer-conditioning candidate compatibility/pilot path before its fixed3x10comparison. Actual allocated devices/time and fresh long-context functional gates govern admission. Decoder step latency and end-to-end goodput remain distinct unfinished deliverables; four/eightGPU and optionalTP rows stay deferred.
