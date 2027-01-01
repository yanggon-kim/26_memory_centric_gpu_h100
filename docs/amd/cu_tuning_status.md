# CU tuning campaign: status

Machine-readable queue: [cu_tuning_queue.json](cu_tuning_queue.json) (rebuild with `python3 scripts/amd/cu_tuning/status.py`).
Design: [cu_tuning_design.md](cu_tuning_design.md). Results will be in `cu_tuning_results.md`.

## GPU types visible to the project

| GPU | Partitions | CUs | State |
|---|---|---|---|
| MI300X | `mi3001x`, `mi3008x` | 304 | P0 done, tuning |
| MI350X | `mi3501x`, `mi3508x` | 256 | P0 done, tuning |
| MI325X | `mi3258x` (one 8-GPU node) | 304 | one job pending, node held by 12 h jobs |
| MI210, MI250 | `devel`, `mi2101x`, `mi2104x`, `mi2508x` | 104 / 104 per die | excluded by the owner (2027-01-01) |

## P0 facts

- Placement: mask readback and physical markers match the intended CUs exactly at every site in replayed graphs (MI300X 304/152, MI350X 256/128;
  jobs 643728, 643727). HIP execution contexts also work; masks are used because they allow balanced placement.
- Backends, both types, B8: every projection goes to hipBLASLt (`wvSplitK` only takes B ≤ 5), attention is vLLM's `paged_attention_rocm`.
- A queue that shares a hardware pipe with vLLM's output-copy stream slows each launch about 15x. All arms avoid such queues (design A1).
- 32B B8 on MI300X runs at the 750 W board limit, so clocks differ between CU counts. The clock gate is expected to fail there.

## Failed or discarded acquisitions (kept under `$WORK/results_amd/`)

| Job | Why |
|---|---|
| 643726 | assertion: 228 CUs is not a multiple of 8 |
| 643748, 643749, 643753, 643754, 643756, 643757 | stream selection unsound (A1); kernel screens usable as pilots only |
| native rows of `read`/`fma` in 643727, 643728 | timed on the wrong stream handle |

## Resume

    cd scripts/amd/cu_tuning && ./submit.sh <name> <partition> <HH:MM:SS> lanes/<file>.txt
