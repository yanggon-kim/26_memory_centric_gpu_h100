# Retained eager launch/kernel closure and R49 reader

All six sealed R48 captures have one exported actor-scoped single-device kernel-launch API per captured kernel inside the selected client/drain range. No missing, duplicate or ambiguous exported launch/kernel pair was found. This is a CPU-only review of retained evidence, with strict parent archive verification and all archive inputs unchanged.

| Arm | Role | Exported launch APIs | Kernels | Actor diagnostics blocking completeness |
|---|---|---:|---:|---:|
| stock | producer | 1700 | 1700 | 3 |
| stock | consumer | 107484 | 107484 | 3 |
| green132 | producer | 1700 | 1700 | 3 |
| green132 | consumer | 107484 | 107484 | 3 |
| green112 | producer | 1700 | 1700 | 3 |
| green112 | consumer | 107484 | 107484 | 3 |

Each capture still contains three blocking actor diagnostics: unsupported CUDA13.4user-mode-driver tracing through13.1libraries, possible missing NVTX events and possible missing CUDA events. Simultaneous loss of an API and its kernel is invisible to exported-record bijection. Consequently this does not admit R48trace completeness, clean timing, producer penalty, serving or energy.

The R49 terminal-only wrapper retains the existing four-row terminal, strict archive, source, reference, payload, owned process/closed-monitor and module/context reader, then adds reverse API coverage. Seventeen CPU checks passed, including absent kernels, absent APIs, ambiguous correlation, graph activity, unknown launches, wrong host scope and warning/context gates. Queued numerical source is unchanged.

Resume after job17061439 and all steps are terminal and its parent/owner/publisher archives are strictly verified. Exact command template:

```bash
/usr/bin/python3 -B h200/20261127_resident_preparation/eager_launch_closure_preparation_17061439/review_job.py --job 17061439 --parent h200/YYYYMMDD_job17061439_native_functional_c4096_eagerref_finite_eager_workers --owner h200/YYYYMMDD_job17061439_eager_owner --declaration h200/20261127_resident_preparation/eager_module_launch_preparation_17041196/candidate/results/activation.json --arm stock --output-root h200/20261127_resident_preparation/eager_terminal_review_17061439_stock
```

Resolve YYYYMMDD from actual owned roots; preserve stock/green132/green112 independently. Joint observations remain subject to comparison admission. No new scientific coverage credit.

- Limitation R48_exported_bijection_does_not_resolve_trace_warning: Six retained captures have exported API/kernel bijection, but each retains3actor diagnostics; simultaneous lost API+kernel records remain unobservable, so trace completeness and clean/serving conclusions remain unresolved. Evidence: results/retained_closure.json; logs/retained_review.log. Tried: Read-only bidirectional correlation on6sealed captures, unchanged archive/source checks and17CPUcounterexamples. The initial relative-root reporting attempt is retained; central row completed with absolute root after publisher closure. Queued R49 uses the explicit new profiler/module protocol. Resume: Review fresh R49actor diagnostics plus source-bound full64-layer callback/NVTX/launch/context coverage after terminal accounting and strict seals; no warning suppression or unchanged old-capture retry.
