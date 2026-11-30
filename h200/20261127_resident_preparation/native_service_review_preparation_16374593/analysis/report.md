# Independent native service qualification

All10native curves passed actual kernel-placement proofs at132/80/40SM, full source/known-output/UUID/ownership/original per-cell and pooled clocks, and<=5%full-end drift across3independent acquisitions.1200timed trials plus separate placement diagnostics. Review ran CPU-only with empty CUDAvisibility using the measurement runtime/NumPy2.2.6. Inputs unchanged.

These are standalone native-event timings and useful-payload rates, not physicalHBM bandwidth, decoder-throughput, area,energy or serving claims. Original model8K/16Kphysical ranges remain separate from this calibration and still lack a clean matched3tick timing/intrusion join.

Exact reader arguments and actual runtime are recorded in results/reviewer_provenance.json; use a fresh output path to reproduce.
