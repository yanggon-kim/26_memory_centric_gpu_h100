# R33 same-allocation clean contention follow-up

The original three-arm GPU pilot passed on GPU-90510df2-57d7-8d2a-2e07-fc0c5dc97cf5. This separate-root controller requires the previous child process to be gone, its current process idle, no GPU PIDs, strict full64 dynamic/unchanged StaticCache reference, independently reproduced pilot timeline/clock results, and every322 numerical source hash unchanged. It takes the previous producer lock before using a fresh workspace and owns a separate thermal guard. It does not modify any active parent or child run files.

Capture idle versus memory100 at actual80/52 SMs with three fresh-process acquisitions per arm,3warmups/10timed trials each, alternating pair order. Conditioning, BF16, model revision, seed20261013, EOS-ignored full64 outputs and original5% clocks remain fixed. Publish every complete arm; stop on first rejected clock or process failure. All60timed trials are needed for a complete capture. Final source/isolation/clock/thermal review remains separate.

Clean timing uses the same numerical entrypoint without NSYS. Actual GPU overlap proof belongs to the separately identified matched pilot. Useful competitor payload does not measure physical HBM bytes. No optimized-restriction, causal-bandwidth, goodput or energy claim. The original parent can end this allocation before its scheduled deadline, so any interruption is retained as partial. Its separate prefill comparison has priority and remains untouched.

Five meaningful CPU admission/order contracts passed. No GPU follow-up has been launched at this preparation point.

Exact launch command after publication:

```bash
srun --jobid=16616778 --overlap --nodes=1 --ntasks=1 --cpus-per-task=4 --gpus-per-task=2 --gpu-bind=none bash h200/20261127_resident_preparation/contention_clean_followup_16616778/launch.sh
```

Result root: `h200/20261127_resident_preparation/job16616778_clean_contention`. Maximum per process660s; require4500s scheduler budget initially and900s before any arm. The two-GPU step exposes only the selected UUID to each numerical process; GPU1 remains exclusively the original prefill case.

## Terminal disposition

Launched as step16616778.1 after the original child exited and the device was idle. Five of six clean arms completed,50timed trials passed review, and the final memory100 arm was aborted when the original parent failed archive closeout. Step return143 is retained in results/step_outcome.json and results/step.log. No complete timing contrast or ratio is qualified. The next coordinator must own and wait for all follow-up work before closing the allocation; do not repeat an untracked separate step.
