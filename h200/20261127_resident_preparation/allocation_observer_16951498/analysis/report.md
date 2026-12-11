# R46 live allocation observation

Slurm started job 16951498 on atl1-1-02-012-2-0 at 13:24:18 EST on 2026-12-11. Two allocated H200 UUIDs are recorded in results/start_observation.json and the batch log. The scheduled end is 15:24:22 EST; preemption eligibility begins at 14:24:18 EST. Neither scheduled duration nor preemption eligibility guarantees the actual termination time.

Node-local staging began at 18:24:35 UTC. The parent will launch the bounded compiler-cache diagnostic and the independent C32704 whole/chunk4096 physical traffic comparison automatically after admission. Detailed topology, profiler, source/runtime and monitor evidence will come from the parent sessions. No new measurement is accepted by this observation. Observers do not modify active run metadata.

## R46 compiler diagnostic: actual thermal stop

The parent thermal guard sent SIGTERM to compiler_origin_native PID1131121 at 18:35:53 UTC after observing thermal_active=true, temperature86C and clock_event_reasons32 on GPU-6c751aff-a53b-6222-33cd-81a3567beb4f. The supervisor records exit−15 after147.796989s against an1800s timeout; the process monitor reports no isolation failure. This is an evidenced thermal safety stop, not the preceding allocation’s SIGSEGV and not proof of intrinsic compiler failure.

The bounded cache-policy1/1 attempt initialized actual compilation mode3/FULL_AND_PIECEWISE and recorded64 ticks for warmup0, but retained no accepted measured trial, HF oracle or Nsight origin capture. Neither decoder restriction nor compiler semantic attribution, clean latency, serving or energy is qualified. The60s traceback messages are periodic faulthandler dumps. Evidence: results/compiler_thermal_stop.json, parent environment/thermal_compilerOrigin/{blocked,stopped_1131121}.json and the case’s results/processes/compiler_origin_native.json and runs/compiler_origin_native/compiler_origin.json.

Do not rerun unchanged on the blocked device or change clocks/power/cooling settings. Preserve partial artifacts at terminal parent/step ownership and strict archive boundaries; select any future distinct diagnostic by actual outcome and thermally admissible allocation. Retain the verified eager curve under its own label. The independent GPU1 C32704 whole/chunk4096 comparison remains active; its smoke completed305.01s and full64 HF correctness is running. Parent-owned reports and manifests are untouched.
