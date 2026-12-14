# Fresh-case idle controller repair proposal

Both fresh private controllers call own_idle before any supervised child creates results/current_process.json. Worker.__init__ creates no lifecycle record. Both fail before inventory/smoke/reference/profile; no physical measurement captured.

Evidence: h200/20261214_job17123781_prefill1K_controls_budget1024/results/worker_outcome.json, h200/20261214_job17123781_prefill1K_controls_budget4096/results/worker_outcome.json.

Consequence: Both 1K whole/chunk1024 and whole/chunk4096 comparisons remain unfinished; no GPU performance, physical traffic or serving conclusion.

Tried: Preserved submitted source and failed roots. In a distinct unactivated private candidate, move the same strict own_idle check after supervised inventory has produced an actual closed process/monitor and ten-second idle record. No synthetic idle receipt, no missing-record acceptance, no canonical numerical changes.

Resume: Fresh-directory entry regression and rejection tests, then safe source handoff after current parent/publishers terminal and strict archive verification. Fresh source-bound cohort on explicitly allocated GPUs only.

CPU validation: six fresh-main/rejection tests and six owner/source/allocation tests pass (12 tests; subtests exercise both budgets). Canonical353numerical files are unchanged. Exact six private files and both CPU log hashes are pinned in results/source_proposal.json. No repair activation or GPU measurement yet.

Activation completed after all15 terminal seals were reverified and a safe ff-only pull. Exact source-only admission passed with CUDA visibility empty:353unchanged numerical files, six pinned private files,12CPU tests. No GPU run or submission is claimed by activation. The one-shot submit.py checks terminal evidence, exact seals, queue emptiness, source publication, asset hashes and required ancestors before one replacement submission.
