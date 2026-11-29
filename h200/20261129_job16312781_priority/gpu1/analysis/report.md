# GPU 1: GPU-85f9085d-10cd-31fe-7145-17e1e5340952

## Bounded clock-conditioning diagnostic

One independent producer per arm, three warmups and three timed trials; no three-acquisition latency claim. memory_settle_v3 is a fixed one-second private-buffer workload after prefill, outside decode timing; it changes cache history and TTFT. Any future conditioned SM curve needs its own placement, HF and3x10/source/clock/isolation proof and must stay separate from unconditioned results.

Evidence: `../results/clock_conditioning_pilot.json`. All failed windows are retained; no clock or power settings were changed. This diagnostic does not qualify clean bandwidth, eager placement or thresholds.

- Limitation conditioned_full_context_scope: Full-device context comparisons use the prospectively fixed memory_settle_v3 scope; original unconditioned timings remain separate.. Evidence: configs/*memory_settle_v3.json; results/clock_conditioning_pilot.json. Tried: Own stock placement/HF proof and3x10acquisitions per shape, with all warmup/timed conditioning receipts verified. Resume: Interpret decode only; added untimed conditioning changes cache history and TTFT. No deployment optimization or original unconditioned latency claim.

- Limitation graph_b1_c16384_stock_f100_a0_resident_followup_full_shape_original_memory_settle_v3: Clock envelope failed; all trials retained. Evidence: h200/20261129_job16312781_priority/gpu1/results/graph_b1_c16384_stock_f100_a0_resident_followup_full_shape_original_memory_settle_v3.json. Tried: Passive clock sampling and per-trial endpoints; no clock settings changed. Resume: Independent source/clock-qualified acquisition; no favorable trial selection.

- Limitation graph_b1_c16384_stock_f100_a1_resident_followup_full_shape_original_memory_settle_v3: Clock envelope failed; all trials retained. Evidence: h200/20261129_job16312781_priority/gpu1/results/graph_b1_c16384_stock_f100_a1_resident_followup_full_shape_original_memory_settle_v3.json. Tried: Passive clock sampling and per-trial endpoints; no clock settings changed. Resume: Independent source/clock-qualified acquisition; no favorable trial selection.

- Limitation graph_b1_c16384_stock_f100_a2_resident_followup_full_shape_original_memory_settle_v3: Clock envelope failed; all trials retained. Evidence: h200/20261129_job16312781_priority/gpu1/results/graph_b1_c16384_stock_f100_a2_resident_followup_full_shape_original_memory_settle_v3.json. Tried: Passive clock sampling and per-trial endpoints; no clock settings changed. Resume: Independent source/clock-qualified acquisition; no favorable trial selection.

- Limitation graph_b1_c32704_stock_f100_a0_resident_followup_full_shape_original_memory_settle_v3: Clock envelope failed; all trials retained. Evidence: h200/20261129_job16312781_priority/gpu1/results/graph_b1_c32704_stock_f100_a0_resident_followup_full_shape_original_memory_settle_v3.json. Tried: Passive clock sampling and per-trial endpoints; no clock settings changed. Resume: Independent source/clock-qualified acquisition; no favorable trial selection.

- Limitation graph_b1_c32704_stock_f100_a1_resident_followup_full_shape_original_memory_settle_v3: Clock envelope failed; all trials retained. Evidence: h200/20261129_job16312781_priority/gpu1/results/graph_b1_c32704_stock_f100_a1_resident_followup_full_shape_original_memory_settle_v3.json. Tried: Passive clock sampling and per-trial endpoints; no clock settings changed. Resume: Independent source/clock-qualified acquisition; no favorable trial selection.

- Limitation graph_b1_c32704_stock_f100_a2_resident_followup_full_shape_original_memory_settle_v3: Clock envelope failed; all trials retained. Evidence: h200/20261129_job16312781_priority/gpu1/results/graph_b1_c32704_stock_f100_a2_resident_followup_full_shape_original_memory_settle_v3.json. Tried: Passive clock sampling and per-trial endpoints; no clock settings changed. Resume: Independent source/clock-qualified acquisition; no favorable trial selection.
