# Native known-data transport component

Synthetic BF16 blocks only; not model KV or serving.

## Native component CPU review

failed_CPU_review. Six known-data transfer trials per role:3warm/3diagnostic, one process per device. Independently recomputed BF16 payload hashes, paired completion and source/isolation checks only. No model KV injection, serving, clean latency or calibrated bandwidth.

- Limitation native_component_CPU_review: Paired synthetic component failed provenance/payload/completion checks. Evidence: results/native_component_CPU_review.json. Tried: Independent known BF16 hashes and paired raw process/isolation review. Resume: Inspect first error before a bounded repair; model and serving pilots remain ineligible.

- Limitation native_functional_stage: . Evidence: results/failure.json. Tried: Bounded supervised functional stage; every partial role retained. Resume: Inspect this comparison before a new bounded cohort; no timing or serving conclusion.
