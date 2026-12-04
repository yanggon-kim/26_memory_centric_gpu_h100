# Repaired contention and physical prefill traffic

No unchanged producer retry. GPU0 runs bounded32B/eager/C4096/full64 80SM contention placement/overlap pilots; GPU1 runs independently identified fullGPU optimized8K prefill physical-traffic acquisitions. Physical bytes, instrumented time and clean decoder latency remain distinct. Three independent app-range acquisitions per prefill arm are required; clean timing remains separate. No cross-device pooling, calibrated energy or architecture claim.
