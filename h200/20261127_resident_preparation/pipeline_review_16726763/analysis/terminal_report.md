# R38 native clock-response prerequisite

Job 16726763 completed on two H200s in 723 seconds (0.401666667 GPU-hours), including setup, publication and archive transfer. All parent/step accounting, source, owned-process, correctness, thermal and strict archive checks passed independent review. The allocation ended normally after its bounded pilot; it was not preempted.

Each board ran a fresh known-byte 512 MiB memory-copy control (3 warmups, 10 trials), followed by three independent native phase processes. Each process ran idle, 256 MiB memory-copy and BF16 GEMM arms in a balanced order, with 3 warmups and 3 pilot observations per arm. All 54 phase windows per board are retained. No model was loaded. Board labels identify physical devices, not producer/consumer model workers.

The following table summarizes the nine non-warmup endpoints per arm on each board. Clock entries are minimum / median / maximum MHz. These are descriptive pilot observations, not a 3-acquisition by 10-trial performance comparison.

| Board UUID | Arm | Before | After | After nominal 25 ms gap | Actual gap ms range |
|---|---|---|---|---|---|
| GPU-8e5cac81-cc9d-82dc-45a8-108649b3111e | idle | 1980 / 1980 / 1980 | 1980 / 1980 / 1980 | 1980 / 1980 / 1980 | 25.055991–25.062780 |
| GPU-8e5cac81-cc9d-82dc-45a8-108649b3111e | memory | 1980 / 1980 / 1980 | 1980 / 1980 / 1980 | 1980 / 1980 / 1980 | 25.061036–25.065714 |
| GPU-8e5cac81-cc9d-82dc-45a8-108649b3111e | gemm | 1755 / 1755 / 1965 | 1755 / 1755 / 1755 | 1755 / 1755 / 1755 | 25.062010–25.064911 |
| GPU-d1f16788-6671-91c6-c6de-e02f74511741 | idle | 1980 / 1980 / 1980 | 1980 / 1980 / 1980 | 1980 / 1980 / 1980 | 25.056713–25.060253 |
| GPU-d1f16788-6671-91c6-c6de-e02f74511741 | memory | 1980 / 1980 / 1980 | 1980 / 1980 / 1980 | 1980 / 1980 / 1980 | 25.058488–25.064191 |
| GPU-d1f16788-6671-91c6-c6de-e02f74511741 | gemm | 1755 / 1755 / 1920 | 1755 / 1755 / 1755 | 1755 / 1755 / 1770 | 25.062317–25.065975 |

On both boards, all recorded non-warmup idle and memory endpoints were 1980 MHz. GEMM after-stimulus endpoints were 1755 MHz; after-gap endpoints remained 1755 MHz on one board and 1755–1770 MHz on the other. Software power-cap events occurred during GEMM, with no thermal rejection. Raw sensor values, query brackets, boundary-straddling queries, all warmups and unfavorable observations are retained. The power-cap sample counts are not duty-cycle estimates.

## Interpretation and limitation

Compute-heavy stimulus changes the observed clock state even without a model. Memory-copy conditioning alone does not reproduce that response in this cohort. This supports investigating workload-dependent clock behavior, but synthetic GEMM has not repaired or qualified the model prefill clock gate. Prior model post-prefill clocks of 1140–1350 MHz came from a separate source/device cohort and cannot be pooled into a causal numerical comparison with this pilot.

NVML samples and host query endpoints do not identify every kernel clock or establish time-weighted activity. Actual waits and query delays are retained rather than treating the nominal 25 ms gap as an exact observation time. No full-model working-set, clean producer latency, decoder SM placement, physical HBM service, serving goodput, architecture benefit or primary energy result follows. The original full64 dynamic/StaticCache correctness, 5% clock, isolation and independent-acquisition gates remain binding.

## Commands and continuation

Exact GPU commands and frozen source/process provenance are in each independent review. The terminal reviewers are reproducible with a fresh exclusive output path:

```bash
/usr/bin/python3 -B h200/20261127_resident_preparation/pipeline_review_16726763/read_phase_provenance.py --job-id 16726763 --parent-kind producer_clock --root h200/20261207_job16726763_paired_pipeline_producer_clock/clock_phase --parent-root h200/20261207_job16726763_paired_pipeline --declaration h200/20261127_resident_preparation/producer_clock_activation_16710860/candidate/results/activation.json --output h200/20261127_resident_preparation/pipeline_review_16726763/results/producer_clock_repeat.json
```

For the second board use consumer_clock in the role, pipeline path and fresh output name. Current outputs are exclusive and must not be overwritten. Next publish and seal this comparison, then pull with --ff-only at the safe boundary. Reuse qualified eager curves, contention and physical prefill controls. Prepare one distinct bounded full-model clock/producer pilot based on these records, with eligible independent full-GPU work on the spare device. Do not repeat unchanged memory conditioning or claim a synthetic GEMM fix. Producer/connector attribution and the full-versus-restricted decode-worker comparison remain priorities; decoder step latency and end-to-end goodput remain separate. Four/eight-GPU rows are deferred.

Exact next command at this closeout stage:

```bash
/usr/bin/python3 -B h200/20261127_resident_preparation/allocation_closeout_16726763/publish_review.py
```

The full two-H200 campaign remains unfinished. This prerequisite does not increase the approximate 34% qualified scientific coverage or complete a measurement family.
