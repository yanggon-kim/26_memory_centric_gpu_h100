# Prospective eager worker host-call calibration component

This inactive component prepares the next decoder/producer timing comparison while job17073275 waits. It does not alter canonical scripts, the queued owner, or any run root. Twelve CPU fixtures pass. These fixtures validate bookkeeping and rejection behavior, not GPU performance.

The component times each synchronous engine.step host call with two host monotonic reads. Output checks, source hashes, record construction and persistence occur outside that primary interval. It requires an empty one-seat eager BF16 engine, in-process synchronous non-speculative scheduling, fixed greedy64-output settings, and matching actual producer first-token evidence before consumer admission. The first consumer handoff query is distinct from the62following post-prompt calls. Stock/producer has one prefill-and-first-token call. Wrong outputs and backend exceptions preserve the failed receipt, including an active-call marker; warmup observers close, and timed observer installation is rejected.

Host engine-call elapsed includes the backend itself, and a first handoff call may include native waiting. It is not GPU-event latency. Whole-request elapsed includes CPU bookkeeping between calls. No offered-load trace, queue, steady-state rate, SLO goodput, transfer-drain, clock/placement or energy qualification is created here. All qualification flags remain false. This component is not a runnable GPU actor/controller.

Resume: bind this component to a separately versioned actor/controller with same-allocation real-KV/reference/source/placement proof, pinned runtime request-accounting sources and owned process watchdog. Pair stock/full restricted-path controls with moderate cut using3independent acquisitions/10timed trials; keep the first handoff out of pure decode aggregates. Implement the loaded serving run separately, with original offered denominator, queues and steady-versus-drain scoring. Perform a bounded GPU pilot before admitting timing.

CPU command: `/usr/bin/python3 -B h200/20261127_resident_preparation/clean_worker_timing_preparation_17073275/test_host_clock.py`. Exact source and log hashes: results/readiness.json.
