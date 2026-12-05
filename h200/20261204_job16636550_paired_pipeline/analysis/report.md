# Owned contention and physical prefill pipelines

GPU0: eager Qwen32B BF16 B1/full64 actual80/52SM idle/arithmetic/stream contention, three NSYS pilots then3 independent acquisitions x10 trials per treatment,4K before16K. GPU1: optimized whole/chunk256 physical-prefill traffic at16K then32704,three independent app-range acquisitions per arm. Qualified8K traffic is reused. All case processes are children of these tracked pipelines; parent waits for both before any archive. Physical counters, profiled time, clean step latency, serving goodput and energy remain distinct.
