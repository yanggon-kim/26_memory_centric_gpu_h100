# GPU 1: GPU-7838118b-b9d4-2865-898f-f2dc79e741e7

## Bounded clock-conditioning diagnostic

One independent producer per arm, three warmups and three timed trials; no three-acquisition latency claim. memory_settle_v3 is a fixed one-second private-buffer workload after prefill, outside decode timing; it changes cache history and TTFT. Any future conditioned SM curve needs its own placement, HF and3x10/source/clock/isolation proof and must stay separate from unconditioned results.

Evidence: `../results/clock_conditioning_pilot.json`. All failed windows are retained; no clock or power settings were changed. This diagnostic does not qualify clean bandwidth, eager placement or thresholds.

- Limitation conditioned_full_context_scope: Full-device context comparisons use the prospectively fixed memory_settle_v3 scope; original unconditioned timings remain separate.. Evidence: configs/*memory_settle_v3.json; results/clock_conditioning_pilot.json. Tried: Own stock placement/HF proof and3x10acquisitions per shape, with all warmup/timed conditioning receipts verified. Resume: Interpret decode only; added untimed conditioning changes cache history and TTFT. No deployment optimization or original unconditioned latency claim.
