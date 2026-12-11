# R46 live allocation observation

Slurm started job 16951498 on atl1-1-02-012-2-0 at 13:24:18 EST on 2026-12-11. Two allocated H200 UUIDs are recorded in results/start_observation.json and the batch log. The scheduled end is 15:24:22 EST; preemption eligibility begins at 14:24:18 EST. Neither scheduled duration nor preemption eligibility guarantees the actual termination time.

Node-local staging began at 18:24:35 UTC. The parent will launch the bounded compiler-cache diagnostic and the independent C32704 whole/chunk4096 physical traffic comparison automatically after admission. Detailed topology, profiler, source/runtime and monitor evidence will come from the parent sessions. No new measurement is accepted by this observation. Observers do not modify active run metadata.

## R46 compiler diagnostic: actual thermal stop

The parent thermal guard sent SIGTERM to compiler_origin_native PID1131121 at 18:35:53 UTC after observing thermal_active=true, temperature86C and clock_event_reasons32 on GPU-6c751aff-a53b-6222-33cd-81a3567beb4f. The supervisor records exit−15 after147.796989s against an1800s timeout; the process monitor reports no isolation failure. This is an evidenced thermal safety stop, not the preceding allocation’s SIGSEGV and not proof of intrinsic compiler failure.

The bounded cache-policy1/1 attempt initialized actual compilation mode3/FULL_AND_PIECEWISE and recorded64 ticks for warmup0, but retained no accepted measured trial, HF oracle or Nsight origin capture. Neither decoder restriction nor compiler semantic attribution, clean latency, serving or energy is qualified. The60s traceback messages are periodic faulthandler dumps. Evidence: results/compiler_thermal_stop.json, parent environment/thermal_compilerOrigin/{blocked,stopped_1131121}.json and the case’s results/processes/compiler_origin_native.json and runs/compiler_origin_native/compiler_origin.json.

Do not rerun unchanged on the blocked device or change clocks/power/cooling settings. Preserve partial artifacts at terminal parent/step ownership and strict archive boundaries; select any future distinct diagnostic by actual outcome and thermally admissible allocation. Retain the verified eager curve under its own label. The independent GPU1 C32704 whole/chunk4096 comparison remains active; its smoke completed305.01s and full64 HF correctness is running. Parent-owned reports and manifests are untouched.

Terminal failure-reader adaptation: the retained success-only spool helper rejects failed/exit−15 by design. Preserved the original reader and replaced only its call with explicit stopped-writer/hash/bytes/owned-ancestry verification for this failure audit. Actual process status stays failed; success gates and measurements are unchanged. Evidence: results/thermal_reader_adaptation.json and compiler_thermal_review_16951498/historical_reader_v1.

The terminal native ledger contains one initialized B1/C1024/full64 case with an empty trials list, rather than zero case headers. The failure audit now verifies that actual shape and zero trials; it preserves the earlier assertion and64 warmup tick records. No output, measurement or acceptance criterion changed.

## Terminal outcome

All4Slurm records completed0:0 at18:56:45UTC;1947s and1.081666667allocatedGPUh. Independent32Kphysical review passed all6arms, full64dualHF/source/stopped-reference/process/monitor/thermal/archive gates. Median total DRAM whole3127.566885376GB and chunk40963468.341468416GB; paired ratios1.109501846,1.111781579,1.108808861. No clean TTFT/BW/serving/energy inference. Dedicated thermal failure audit passed, retaining deliberateSIGTERM,64warmup ticks and0accepted trials. Exact339canonical+21private source files preserved; comparison/observer sealing and next safe ff-only pull pending.
