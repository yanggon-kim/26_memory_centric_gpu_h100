# Allocation16428155 terminal review

Slurm COMPLETED0:0 after31m19s (05:36:55–06:08:14UTC), before preemption eligibility. This was controller closeout, not preemption. Two allocated H200s consumed1.043889GPU-hours; account this allocation once. No new quantitative comparison qualified.

Fresh known-data transport and real-model KV functional reviews passed. Full64-token dynamic and unchanged StaticCache references passed at C128, C4096 and C32704. These are functional prerequisites only.

The4K pilot completed all four3warm/3timed routes, then correctly rejected control_after SM clocks1680–1980MHz (ratio1.17857); earlier routes were1980MHz, memory3201MHz. Positive thermal qualification passed, so do not attribute this clock rejection to thermal throttling without evidence. Preserve the entire rejected pilot; no unchanged favourable-clock retry.

The32K pilot completed all four routes with strict validation and recorded whole/local clock gates passing (whole SM1905–1980 or1935–1980MHz, memory3201MHz). Checkpoint push34c2fbf4 reported success, but four subsequent remote reads showed its predecessor, so the controller failed before pilot admission and actual coverage. Later published descendants contain34c2fbf4. The remote-read discrepancy mechanism remains unresolved. No timing/coverage/goodput/energy qualification follows from these pilot rows.

All six original evidence units remain sealed. This observer independently recomputed destination archive hashes and verified every tar member against each pinned content manifest; details are in results/closeout.json. No sealed input was changed.

Resume by reviewing retained32K rows outside the sealed root, applying a bounded versioned publication-verification repair, and admitting eligible work under fresh actual allocation/source/UUID gates. The rejected4K cohort remains separate. Keep clean decoder latency and end-to-end goodput distinct. Next command: inspect results/closeout.json, then the prospective launch plan; no unchanged resubmission is authorized by this report.
