# Native model KV functional prerequisites

No deployment timing or serving qualification. Preserve known-data component, metadata-only model controls and intrusive payload proof separately. At initial setup, no GPU measurements had been made.

## Handoff

functional_prerequisites_passed. Only the component/model functional stages explicitly passed by their CPU readers count; no producer-penalty, full-versus-restricted live worker or goodput comparison is completed here

Next: /storage/scratch1/6/jkim4112/envs/h200_priority_20261125/bin/python -m json.tool /storage/scratch1/6/jkim4112/gpullm/02_mem_centric/26_memory_centric_gpu_h100/h200/20261128_job16290522_native_functional_c16384/results/worker_outcome.json.

- Limitation native_archive_transfer: Command '['/storage/scratch1/6/jkim4112/envs/h200_priority_20261125/bin/python', PosixPath('/storage/scratch1/6/jkim4112/gpullm/02_mem_centric/26_memory_centric_gpu_h100/scripts/archive_h200_priority.py'), '--root', PosixPath('/storage/scratch1/6/jkim4112/gpullm/02_mem_centric/26_memory_centric_gpu_h100/h200/20261128_job16290522_native_functional_c16384'), '--destination', '/storage/project/r-dmahajan7-0/jkim4112/h200_priority_archives']' returned non-zero exit status 1.. Evidence: results/archive_failure.json. Tried: Bounded checksum-verified archive transfer; originals retained. Resume: Resume archive verification from preserved originals; do not claim successful transfer.
