# Same-allocation H200 native service curves

Ten curves qualified on `GPU-3f473dd6-9110-6695-28bd-4f6c73dbb46d` after three independent acquisitions, ten timed trials per cell, actual132/80/40SMplacement and full132end references. Numerical source `187a4a9b2c351d6cbbc8dc8a75409e209a603bf2dbdc4110a1cf6297134bdbe9`. Own step16378164.1 completed0:0 in333seconds. Independent CPUreview used the actual node measurement runtime, NumPy2.2.6, and unchanged ownership/source/value/clock/drift gates.

This is standalone useful-payload service and primitive execution, not physical HBM bandwidth, decoder throughput, energy, area equivalence or serving goodput. All trials, including outliers, remain in the evidence. This same device also produced the separately sealed2048-output baseline; no timing pooling or causal comparison is made.

| Pattern | 132SM ms | 80SM ms | 40SM ms | 132SM end ms |
|---|---:|---:|---:|---:|
| fma_blocks132 | 0.011535 | 0.011509 | 0.011616 | 0.011690 |
| gather_1mib | 0.013868 | 0.013748 | 0.014018 | 0.013734 |
| gather_512mib | 3.914760 | 3.944064 | 4.003912 | 3.914016 |
| paged128_1mib | 0.013864 | 0.013716 | 0.014060 | 0.013656 |
| paged128_512mib | 0.267867 | 0.266596 | 0.296917 | 0.267870 |
| pointer_1mib_chains1 | 18.260927 | 18.393360 | 18.390912 | 18.255008 |
| stream_1mib | 0.014860 | 0.014748 | 0.014920 | 0.014719 |
| stream_512mib | 0.270004 | 0.268586 | 0.289188 | 0.269892 |
| stride17_1mib | 0.013802 | 0.013727 | 0.013837 | 0.013742 |
| stride17_512mib | 2.848136 | 2.646696 | 2.493083 | 2.845608 |

The CSV and external_review.json retain95%bootstrap intervals and paired full-reference ratios. SM1980MHz and memory3201MHz were constant throughout all reviewed cells. Largest full-end reference drift was 1.027229; the predeclared limit is1.05.

Capture command: `srun --jobid=16378164 --overlap --ntasks=1 --cpus-per-task=4 --gpus-per-task=2 --gpu-bind=none --time=00:15:00` into the one-UUID role environment, then native_supply_preparation_16378164/enter_node.py. The exact loaded capture controller is preserved under the case environment/. No new allocation was submitted.

Review command: node-local runtime `python -B native_supply_review_16378164/review_terminal.py --root native_supply_case_16378164 --step 16378164.1 --output native_supply_review_16378164/results/external_review.json`, inside a CPU-only overlapping step with CUDA_VISIBLE_DEVICES empty.

Remaining: finish the actual4096-output reference and independently review the sealed2048/32Ktraffic cases once the parent is terminal. Next-allocation paired metadata correctness and full-versus-restricted worker comparisons remain separate unfinished work.
