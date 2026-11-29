# Production asset CPU preflight

Storage/runtime preparation only; no GPU or numerical measurement.

Passed byte verification and runtime CPU checks. See results/preflight.json. Fresh allocated-device numerical checks remain mandatory.

## CPU evidence closeout

Worker exited0. Runtime archive SHA256 6efe721aa9a2a8d5d5b62076b65959c33080152a01d52589ee1f837ea202f545 and all63,579entries verified;8,971,282,254file bytes. Relocated Torch/vLLM/Transformers/NumPy modules report the exact expected versions, all checked module paths are under the copied prefix, and CUDA remains uninitialized. Independent distribution metadata check returnsTorch2.11.0while module build reports2.11.0+cu130, matching the original environment. Actual CPUpreflight wall83.737seconds on this login node is an operational preparation result, not GPU latency or bandwidth.

Command: `/usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -B scripts/h200_locality_preflight.py --kind runtime --receipt /storage/project/r-dmahajan7-0/jkim4112/h200_priority_locality_assets/20261129_1906_metadata/runtime.tar.json --root h200/20261129_locality_runtime_CPU_preflight`

Fresh GPU numerical/source/clock/isolation gates remain mandatory. Scientific coverage remains about20%.
