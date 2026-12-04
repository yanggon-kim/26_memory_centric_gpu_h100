# R32 bounded competitor thread repair candidate

The actual source-c2e241 contention idle pilot failed on first warmup with CUDA_ERROR_INVALID_CONTEXT in competitor startup. Failure reporting then raised FileNotFoundError for an absent competition_failed_trials directory. See ../allocation_observer_16567079/results/contention_failure.json for pinned original artifacts. No usable NSYS report or correctness/clock-qualified contention pilot follows; the independent serving case remains owned by the active parent.

The installed cuda.core cu13/_device.pyi documents Device.set_current(ctx) as popping the previous calling-thread context. The current binding enters a fresh competitor thread without an explicit cuda.core primary-context initialization. This is a testable mechanism hypothesis; the retained worker error contains no inner binding stack trace, so the exact failing CUDA API is not yet established.

Candidate competition_lifecycle.activate_worker initializes the dedicated thread with device.set_current() before the unchanged explicit context/stream binding. Main-thread and nested decoder binding stay unchanged. Candidate shoreline_competition_v3 uses this worker binding and a failure writer that creates its parent directory before the original atomic dump. No precision, timing window, source/ownership/placement/clock or strict reference gate is relaxed.

Validation: results/CPU_checks.json records five new thread/error-path contracts and fifteen existing lifecycle tests, all passing. Both candidate modules parse and original canonical hashes remain unchanged. This is CPU-only preparation, not CUDA validation or scientific coverage. No active/queued source, child command, run report, session or archive input was modified.

Resume after exact parent terminal state, writer/archive closeout and current-source independent review: preserve the full320-file c2e241 epoch before canonical promotion. First run a bounded fresh-thread native split/stream proof on an explicitly allocated UUID, retaining the original binding failure and candidate outcome. If successful, require a fresh full64 strict-reference/actual80SM-placement/NSYS-overlap/original-clock pilot before any full3x10 contention expansion. Do not retry unchanged failed code or infer repair from CPU tests. Publish failure evidence and the candidate before the next sequential submission.

CPU command:

    /usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -B h200/20261127_resident_preparation/competition_thread_repair_preparation_16567079/test_repair.py
