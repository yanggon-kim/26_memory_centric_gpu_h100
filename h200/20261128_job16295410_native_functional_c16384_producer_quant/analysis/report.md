# Fixed3x10matched producer comparison

Three fresh process acquisitions, each stock-before/default native producer+consumer/stock-after, three warmups and ten timed requests per condition. The earlier pilot is used only for runtime admission. Primary ratio anchors the same-acquisition stock-before; stock-after is an independent drift guard. No HTTP/deployed TTFT, end-to-end goodput, physical traffic or primary energy claim.

## Fixed cohort CPU review

captured_rejected_fixed3x10

Primary native/stock-before producer host ratio: None

All raw per-condition host timings, clocks, drift, source and correctness dispositions are in `../results/producer_quant_CPU_review.json`. Pilot samples in estimate:0. Primary J/token:NA; serving/goodput remains unmeasured.

| Acquisition | Condition | Role | Raw median submit-to-final-return host ms | Clock gate |
|---:|---|---|---:|---|
| 0 | stock_before | stock | 2141.1789559999997 | False |
| 0 | native | producer | 2234.3476554999997 | False |
| 0 | native | consumer | 1353.5233125 | True |
| 0 | stock_after | stock | 2139.4065175 | False |
| 1 | stock_before | stock | 2139.3664615 | False |
| 1 | native | producer | 2232.8498615 | False |
| 1 | native | consumer | 1352.676172 | True |
| 1 | stock_after | stock | 2138.978954 | False |
| 2 | stock_before | stock | 2139.9718835000003 | False |
| 2 | native | producer | 2235.229399 | False |
| 2 | native | consumer | 1353.8795365 | True |
| 2 | stock_after | stock | 2138.985557 | False |

Stock/producer rows return one token; the consumer row spans63outputs and retains its first handoff query and following62host calls separately in JSON. Raw medians remain descriptive when a gate rejects; only the explicit qualified ratio/CI supports a performance comparison.

- Limitation producer_quant_CPU_review: Fixed cohort incomplete or original source/clock/isolation/drift gates rejected; qualified producer ratio NA. Evidence: results/producer_quant_CPU_review.json. Tried: Preserved every acquisition and timed request; primary denominator fixed before collection; original gates and paired acquisition bootstrap retained. Resume: Inspect exact rejected gates and raw values. Do not pool UUIDs, drop acquisitions or resample for favorable clocks. Bound any methodological repair before another identified cohort..

- Limitation post_quant_connector_outcome: Separate bounded connector controller failed or was partial. Evidence: /storage/scratch1/6/jkim4112/gpullm/02_mem_centric/26_memory_centric_gpu_h100/h200/20261128_job16295410_native_functional_c16384_connector_capture; results/planned_connector_followup.json. Tried: Preserved closed producer cohort; controller independently rechecks source, ownership, idleness and complete time. Resume: Inspect separate raw/partial profiler data and exact failed gate; preserve all existing evidence and bound repairs before the next eligible case..
