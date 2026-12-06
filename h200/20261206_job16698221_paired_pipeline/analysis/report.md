# Owned contention and physical prefill pipelines

GPU0: eager Qwen32B BF16 B1/full64 actual80/52SM idle/memory100/arithmetic50 nominal50%duty contention, three NSYS pilots then3 independent acquisitions x10 trials per treatment,4K before16K. GPU1: optimized whole/chunk256 physical-prefill traffic at32704,three independent app-range acquisitions per arm. Qualified8K and16K traffic are reused. All case processes are children of these tracked pipelines; parent waits for both before any archive. Physical counters, profiled time, clean step latency, serving goodput and energy remain distinct.

- Limitation independent_parent: SystemExit(143). Evidence: logs; results/children.json. Tried: Independent owned UUIDs, frozen source, bounded cases and thermal guards. Resume: Close writers and preserve partials at terminal boundary before replacement.
