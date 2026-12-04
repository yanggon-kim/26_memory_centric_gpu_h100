# Independent contention and finite scheduling cases

No unchanged producer retry. GPU0 runs bounded32B/eager/C4096/full64 80SM contention placement/overlap pilots; GPU1 runs independently identified fullGPU optimized finite12request policy acquisitions. Instrumented host/SLO observations, synchronized events and clean decoder latency remain distinct. Three acquisitions/ten judging traces are required for quantitative scheduling review; no cross-device pooling, calibrated energy or architecture claim.
