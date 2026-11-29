# Production asset CPU preflight

Storage/runtime preparation only; no GPU or numerical measurement.

Passed byte verification and model CPU checks. See results/preflight.json. Fresh allocated-device numerical checks remain mandatory.

## CPU evidence closeout

Worker exited0. Full archive SHA256 913b36a4d0d22a8391ff2d4e2e10dfc925e0944061f39ee3bb632b5d6d8a5020 and all23file members verified;65,537,721,792file bytes extracted. All17shards/771BF16tensors match the pinned index (65,527,752,704tensor bytes). Actual CPUpreflight elapsed408.648seconds on this login node; this is preparation wall time, not GPU bandwidth or inference latency. Exact source/receipt/result checks passed independently.

Command: `/usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -B scripts/h200_locality_preflight.py --kind model --receipt /storage/project/r-dmahajan7-0/jkim4112/h200_priority_locality_assets/20261129_1855_buffer8m/qwen32b_bf16.tar.json --root h200/20261129_locality_model_CPU_preflight`

Runtime asset preparation and all fresh GPU numerical gates remain pending. Scientific coverage remains about20%.
