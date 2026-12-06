# Retained H200 eager SM curves

The completed Qwen2.5-32B BF16 batch-one curves below are retained qualified results, using memory_settle_v3 and fixed full64 outputs. Optimized SM restriction remains blocked; these are explicitly eager fallback curves. Each context has three independent acquisitions, three warmups and ten timed trials per condition, including full-path controls. This handoff adds no GPU measurement or scientific coverage.

| Context | Smallest tested SMs within5% | Within10% | Within25% |
|---:|---:|---:|---:|
| 4096 | 112 | 80 | 40 |
| 16384 | 132 | 80 | 40 |

The stored primary thresholds use the unrestricted-stock reference. As a conservative cross-check, the same smallest tested counts also satisfy the retained upper95% bounds against the full restricted-path control. They are tested counts, with no interpolation or AMD input. Nonmonotonic observations are retained. The contexts use distinct device/source cohorts: no causal context ratio or cross-cohort pooling is claimed.

![Retained H200 eager SM sweeps](../results/retained_eager_sm_curves_v2.png)

[Download PDF](../results/retained_eager_sm_curves_v2.pdf). Rendering: `plot_v2.py`; data and commands: results/plot_v2.json. The original rendering is preserved. Both figures use the same pinned numerical inputs; version2 changes legend placement only.

## Context4096

Device: `GPU-c0239183-b7f8-10aa-11ef-b7e9c10a4235`. Numerical source: `b10d2f7b72147cbcb883ae99b6ba9d49cbf11a6c433080ff53d8070ce72987f7`. [Original qualified review](/storage/scratch1/6/jkim4112/gpullm/02_mem_centric/26_memory_centric_gpu_h100/h200/20261127_job16233972_priority/gpu0/results/resident_curve_CPU_review.json).

| Actual SMs | ms/decode tick |95% CI| Decode tokens/s | Upper95% regression vs stock |
|---:|---:|---:|---:|---:|
|132|20.8656|20.8405–20.9755|47.926|0.497%|
|112|21.5171|21.4764–21.6509|46.475|3.634%|
|96|21.9397|21.8784–22.1510|45.579|5.939%|
|80|21.7021|21.6443–21.9623|46.079|5.277%|
|56|23.0040|22.9641–23.2378|43.471|10.903%|
|40|24.6278|24.6156–24.8476|40.605|18.672%|

Latency is the stored median of acquisition medians; intervals use the stored acquisition-then-trial bootstrap. Ratio intervals use paired acquisition median ratios. Decode tokens/s is distinct from end-to-end serving goodput.

## Context16384

Device: `GPU-3f9a2800-c6fb-242a-e145-979b7a922277`. Numerical source: `61cb1a678a763d2054d4e67c1aec64214e1b0f1089c2aeaacb84453e69e0ffb3`. [Original qualified review](/storage/scratch1/6/jkim4112/gpullm/02_mem_centric/26_memory_centric_gpu_h100/h200/20261127_resident_preparation/resident16k_review_16372520/results/resident_curve_CPU_review.json).

| Actual SMs | ms/decode tick |95% CI| Decode tokens/s | Upper95% regression vs stock |
|---:|---:|---:|---:|---:|
|132|21.4172|21.3978–21.4624|46.692|0.101%|
|112|22.6482|22.5933–22.7029|44.154|5.835%|
|96|23.2610|23.1449–23.4390|42.990|9.201%|
|80|22.7344|22.4853–22.7764|43.986|6.179%|
|56|24.4762|24.2477–24.5365|40.856|14.400%|
|40|25.9772|25.9549–26.1449|38.495|21.874%|

Latency is the stored median of acquisition medians; intervals use the stored acquisition-then-trial bootstrap. Ratio intervals use paired acquisition median ratios. Decode tokens/s is distinct from end-to-end serving goodput.

## Limits and next work

Memory settling changes cache history and adds untimed overhead. These results do not qualify the optimized restricted route, ordinary TTFT, physical HBM bandwidth, primary energy, removable die area or loaded serving. The retained reviewers contain the exact placement, strict dual-HF, clocks, source and isolation scope; this handoff checks their declared input hashes rather than repeating the full raw audit.

Current job16673999 targets the incomplete4K eager contention and16K optimized physical-prefill comparisons. Keep its queued source immutable. After terminal Slurm/archive verification, run the prepared pipeline_review_16673999 readers. Complete the current controls, then prioritize producer/connector timing and the dedicated-worker comparison with decoder latency separate from end-to-end goodput.

Command: `/usr/bin/python3 -B h200/20261127_resident_preparation/nvidia_curve_handoff_16673999/summarize.py`. Output creation is exclusive; do not rerun over existing results. Observer evidence stays local while job16673999 is nonterminal, then is published at the safe boundary.

## Full eager controls

These are the stored unrestricted stock and full restricted-path controls from each original cohort, with their existing95% bootstrap intervals. Six interleaved/end full-path drift references are retained per context. Source/interval metadata and the threshold cross-check are in results/full_controls.json; command: measurement-python -B full_controls.py.

| Context | Control | Actual SMs | ms/decode tick |95% CI|
|---:|---|---:|---:|---:|
|4096|Unrestricted stock|132|20.9098|20.8151–21.0780|
|4096|Full restricted path|132|20.8656|20.8405–20.9755|
|16384|Unrestricted stock|132|21.4474|21.3978–21.4758|
|16384|Full restricted path|132|21.4172|21.3978–21.4624|

At4K, the80SM upper95% regression is5.277% against stock and4.995% against the full restricted path. The stock criterion therefore does not demonstrate the5% tolerance at80SM; the smallest demonstrated tested count is112. Retained nonmonotonic points and the separate device/source cohorts remain explicit.
