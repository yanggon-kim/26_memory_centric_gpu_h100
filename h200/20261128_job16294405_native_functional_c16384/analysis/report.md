# Native model KV functional prerequisites

No deployment timing or serving qualification. Preserve known-data component, metadata-only model controls and intrusive payload proof separately. At initial setup, no GPU measurements had been made.

## Handoff

functional_prerequisites_passed. Only the component/model functional stages explicitly passed by their CPU readers count; no producer-penalty, full-versus-restricted live worker or goodput comparison is completed here

Next: /storage/scratch1/6/jkim4112/envs/h200_priority_20261125/bin/python -m json.tool /storage/scratch1/6/jkim4112/gpullm/02_mem_centric/26_memory_centric_gpu_h100/h200/20261128_job16294405_native_functional_c16384/results/worker_outcome.json.

- Limitation publication_index_contention: The functional gates and archive passed, but final git add encountered a transient index.lock conflict and aborted the parent before producer/connector acquisition. This is not Slurm preemption. A concurrent observer git status optional index refresh overlapped publication; exact lock ownership was not captured.. Evidence: h200-producerQ-16294405.out; prep/results/allocation_closeout_16294405.json; archive_transfer_0cb6776c497f.json. Tried: No lock deleted. Added bounded60second retry only for explicit git add index.lock collision;6CPU tests passed, including real released lock, persistent lock and unrelated failure. Observer reads now use --no-optional-locks.. Resume: Publish preserved core/archive receipt, then fresh same-pair functional qualification and full fixed3x10 cohort on the next allocated pair..
