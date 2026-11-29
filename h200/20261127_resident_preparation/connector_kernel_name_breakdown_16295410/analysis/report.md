# Saved connector kernel-name activity

Literal name-prefix/substr partition only; names and unmatched records retained. NVJET is not relabeled as semantic linears; no per-layer or clean timing inference.

One instrumented serialized functional request per role from closed job16295410. These data cannot qualify a producer penalty ratio, per-layer compute, deployed latency/goodput, energy or physical HBM/link traffic. Original captures and their rejection/limitations are preserved.

| Role | Literal name group | Kernel records | Duration sum (ms) | Active union (ms) |
|---|---|---:|---:|---:|
| producer | name_contains_FlashAttnFwdSm90 | 64 | 395.023454 | 395.023454 |
| producer | name_prefix_ncclDevKernel_SendRecv | 64 | 57.921785 | 57.921785 |
| producer | name_prefix_nvjet_sm90 | 257 | 1710.806177 | 1710.806177 |
| producer | other_recorded_names | 529 | 115.120169 | 115.120169 |
| consumer | name_contains_FlashAttnFwdSm90 | 4032 | 102.835172 | 102.835172 |
| consumer | name_prefix_ncclDevKernel_SendRecv | 64 | 142.667366 | 142.667366 |
| consumer | name_prefix_nvjet_sm90 | 16191 | 1002.530849 | 1002.530849 |
| consumer | other_recorded_names | 37423 | 96.297233 | 96.297233 |

All kernel records are partitioned exactly once by name; complete names and rowIDs are retained in `../results/breakdown.json`. Pairwise activity overlap is reported explicitly. Duration sums and GPU-active unions have distinct denominators. The host NVTX span not covered by recorded kernel intervals is an unassigned interval, not CPU time or wire time.

The exported NVTX label inventory contains connector/NCCL/request ranges; it does not establish a semantic transformer-layer compute partition. Full source/functional certificates and database hashes were checked. No GPU was executed and no original archived file was modified.

Resume: use matching per-layer/submodule launch annotations and copy/sync scope in a future controlled capture, retaining overlapping/unmatched intervals and a separate clean producer comparison.

- Limitation literal_kernel_names_scope: Exact partition of914producer/57710consumer kernel records by literal names. GPUduration sums/unions and overlap are recorded; connector/NCCL/request NVTX labels do not establish semantic layer compute. Host-span gaps may include copies/synchronization/blocking/idle; no cleanproducerpenalty, wiretime, physicaltraffic, energy or serving qualification.. Evidence: results/breakdown.json; source_snapshot/connector_kernel_name_breakdown_16295410.py. Tried: Read-only CUDAlaunch/APIcorrelation and existing functional/source/database certificates; checked exact recordpartition/durations and all inputhashes. Unmatched/other names and rowIDs retained.. Resume: Future actual per-layer/submodule annotations and matched clean comparison, retaining overlap/unmatched intervals; no semantic relabeling from name patterns..
