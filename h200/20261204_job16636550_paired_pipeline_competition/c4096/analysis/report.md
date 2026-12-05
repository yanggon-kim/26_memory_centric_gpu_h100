# Owned competition context 4096

Fresh full64 strict references and unchanged clock/source/isolation gates. Contention: eager BF16, actual80/52SM, three NSYS pilots then3x3x10 clean trials; physical prefill: optimized whole/chunk256, three independent app-range acquisitions per arm. Physical traffic, profiled duration, clean decoder step latency and end-to-end goodput remain separate. No scientific qualification is inferred from process completion.

P2b_clean_a0_idle: ten timed trials retained; clock passed=True. Clean step timing pending independent review; no goodput or physical HBM claim. Evidence: results/clean_comparison.json.

- Limitation competition_controller: TimeoutExpired(['/tmp/h200_assets_3449576_16636550_welgn7x1/runtime/bin/python', PosixPath('/storage/scratch1/6/jkim4112/gpullm/02_mem_centric/26_memory_centric_gpu_h100/scripts/checkpoint_h200.py'), '--root', PosixPath('/storage/scratch1/6/jkim4112/gpullm/02_mem_centric/26_memory_centric_gpu_h100/h200/20261204_job16636550_paired_pipeline_competition/c4096'), '--message', 'H200 owned contention: preserve complete clean acquisition arm', '--push'], 299.9999764030799). Evidence: results/worker_outcome.json; logs. Tried: Bounded owned independent case; original correctness/source/isolation/clock gates. Resume: Preserve all partials and inspect first failure at terminal boundary; no unchanged favorable retry.
