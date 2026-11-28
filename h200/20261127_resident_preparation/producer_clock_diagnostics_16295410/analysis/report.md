# R14 acquisition0 producer clock diagnosis

The original producer clock rejection remains binding. Low producer clocks are present inside timed request windows, not solely in between-request endpoint reads. All four closed roles retain10timed requests.

| Condition | Role | Interior SM MHz | Samples | Interior temperature C | Interior power W |
|---|---|---|---:|---|---|
| stock_before | stock | [870, 1935] | 424 | [39, 47] | [521.113, 563.976] |
| native | producer | [720, 1980] | 442 | [32, 46] | [120.397, 571.859] |
| native | consumer | [1980, 1980] | 258 | [34, 41] | [133.149, 552.928] |
| stock_after | stock | [1050, 1965] | 421 | [33, 47] | [130.761, 565.055] |

These observations do not identify the cause or qualify performance. See `results/diagnosis.json` for exact original run/monitor hashes and the unchanged gate.

Command: `/usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -B h200/20261127_resident_preparation/diagnose_producer_clock_samples.py`.

- Limitation R14_acquisition0_clock_cause: Closed acquisition0 monitors establish in-request producer clock variation but lack utilization and throttle-reason fields; cause unresolved. Evidence: results/diagnosis.json; original monitor hashes and all10timed windows per role retained. Tried: Pure CPU verification of all four closed rows, original source/process/output gates and unchanged clock gate; examined every interior device poll and endpoint separately; no GPU/system changes. Resume: Preserve current cohort and its original rejection. At a safe terminal boundary, prospectively version any additional diagnostic telemetry and bounded pilot; do not infer a cause, relax gates, discard samples or rerun identically for favorable clocks..
