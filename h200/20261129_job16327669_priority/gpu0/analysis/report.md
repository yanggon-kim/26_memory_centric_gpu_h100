# GPU 0: GPU-2779f29d-9f2a-0102-9d29-b982904324b9

- Limitation resident_protocol_scope: Prior optimized graph restriction remains blocked; repeated model initialization prevented a complete fresh-model-per-point curve before preemption.. Evidence: h200/20261127_job16210814_priority/analysis/current_work_20261127.md. Tried: Versioned one-resident-model-per-acquisition eager protocol; bounded stock/full-green/40SM pilot before full proof and3fresh acquisitions. Resume: Never pool prior timings; retain exact outputs, actual decoder placement, all references and clock/isolation gates; optimized restriction remains independently blocked.

- Limitation conditioned_scope: Fixed memory_settle_v3 changes cache history and adds untimed TTFT; it does not repair the original unconditioned latency scope.. Evidence: session.json; configs/*memory_settle_v3.json. Tried: Separate prospectively fixed protocol, own actual-decoder proof and dynamic/unchanged StaticCache references. Resume: Report thresholds only for this conditioned decode scope, preserving all rejected unconditioned trials.

## eager B1/C16384 curve

| Requested fraction | Actual SMs | Qualified | ms/tick | Ratio 95% CI |
|---|---:|---|---:|---|
| stock | NA | False | NA | 1 (normalization) |
| 1.0 | 132 | False | NA | NA |
| 0.85 | 112 | False | NA | NA |
| 0.75 | 96 | False | NA | NA |
| 0.6 | 80 | False | NA | NA |
| 0.45 | 56 | False | NA | NA |
| 0.3 | 40 | False | NA | NA |

## eager B1/C16384 curve

| Requested fraction | Actual SMs | Qualified | ms/tick | Ratio 95% CI |
|---|---:|---|---:|---|
| stock | NA | False | NA | 1 (normalization) |
| 1.0 | 132 | False | NA | NA |
| 0.85 | 112 | False | NA | NA |
| 0.75 | 96 | False | NA | NA |
| 0.6 | 80 | False | NA | NA |
| 0.45 | 56 | False | NA | NA |
| 0.3 | 40 | False | NA | NA |

- Limitation R17_preemption_interrupted_16K_cohort: SlurmPREEMPTED at14:02:20UTC after3641seconds. First2acquisitions independentlyverified180requests/18clockgates; thirdstopped after42rawtimedrequests with only4conditionscomplete and2/10interleavedfullGreen trials. No complete16Kcurve or threshold is qualified.. Evidence: runs/resident_b1_c16384_a2/resident_sweep.json; ../../environment/final_slurm_accounting.psv; preparation/results/allocation_closeout_16327669.json. Tried: Boundedpilot_reuse_v1 retained7actualdecoderproofs and removed18duplicate diagnostics without weakening trial/HF/clockgates. Actualstartup/fileIOdelays recorded separately; allpartialdata preserved.. Resume: Retainpartialcohortwithoutpooling. Advance boundednewB32repair/current-reference traffic comparisons that fit protectedfirsthour; revisit a complete fresh16Kcohort with versionedstartupbudget mitigation. Never infer success from schedulerExitCode0:0..
