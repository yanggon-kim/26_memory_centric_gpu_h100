# Same-allocation native service132/80/40SM

Pending3acquisitions x4conditions(full132,80,40,full132end) x10native patterns x10timed trials,3warmups each. The --pilot flag selects10patterns; it does not reduce10timed trials. Separate actual NSYSkernel placement at all3counts precedes clean captures. Use original source/output/UUID/clock/drift gates. Useful payload rate is not physical DRAM bandwidth; FP32nativeFMA is not BF16decoder throughput. No decoder,energy or physical-area inference.

CurrentGPU0has independently completed8K/16Kphysical ranges. Current-board stream/gather service is missing and fits the remaining budget. PriorR18native132/112/96results remain separate; this cohort adds80/40and matched current-allocation full controls, with full end references.32Kmodel counters deferred for a fuller allocation.

- Limitation native_service_prelaunch_name_shadow: CPUadmission tests caught two UnboundLocalError failures from a local producer-command vector shadowing the scheduler query helper. No GPU attempt had started.. Evidence: results/CPU_initial_failure.json; results/controller_before_name_repair.py; logs/CPU_checks.log. Tried: Resolved before submission: renamed command vectors and reran all3admission tests successfully; canonical numerical sources unchanged. Resume: Actual NSYS/native full known-output/UUID/source/clock/drift review remains required; CPUdispatch pass is not a measured service curve.

Actual disposition: {"status": "complete_capture_pending_independent_review", "complete_acquisition_set": true, "physical_HBM_bandwidth_GB_s": null, "primary_J_per_token": null, "scope": "Same-board standalone native-pattern service only; no decoder bandwidth/energy/architecture transfer."}

## Independently qualified comparison

Ownstep16374593.4COMPLETED0:0. All10curves/1200timed native trials passed3actual per-count native kernel placement proofs, exact known-value controls, all original source/UUID/ownership/clock gates and<=5%full-end drift. Statistics used the actual measurement runtime/NumPy2.2.6. Inputs unchanged.

|Pattern|SMs|Useful payload GB/s,95%CI|
|---|---:|---|
|gather_512mib|132|{"value": 274.42393691622806, "ci95": [274.3706461260188, 274.4660240946808], "bootstrap_draws": 10000, "seed": 20261013, "statistic": "median of acquisition medians", "resampling": "acquisitions then trials within chosen acquisition"}|
|gather_512mib|80|{"value": 272.2612733937211, "ci95": [272.0763892669642, 272.3319753037821], "bootstrap_draws": 10000, "seed": 20261013, "statistic": "median of acquisition medians", "resampling": "acquisitions then trials within chosen acquisition"}|
|gather_512mib|40|{"value": 268.2342791246384, "ci95": [268.13943081098887, 268.3211758701145], "bootstrap_draws": 10000, "seed": 20261013, "statistic": "median of acquisition medians", "resampling": "acquisitions then trials within chosen acquisition"}|
|paged128_512mib|132|{"value": 4007.6425159859564, "ci95": [4005.343593503245, 4009.053083714582], "bootstrap_draws": 10000, "seed": 20261013, "statistic": "median of acquisition medians", "resampling": "acquisitions then trials within chosen acquisition"}|
|paged128_512mib|80|{"value": 4032.4192786849053, "ci95": [4030.011093827591, 4034.8183165224036], "bootstrap_draws": 10000, "seed": 20261013, "statistic": "median of acquisition medians", "resampling": "acquisitions then trials within chosen acquisition"}|
|paged128_512mib|40|{"value": 3619.216130148682, "ci95": [3616.4899721889037, 3620.316146261611], "bootstrap_draws": 10000, "seed": 20261013, "statistic": "median of acquisition medians", "resampling": "acquisitions then trials within chosen acquisition"}|
|stream_512mib|132|{"value": 3979.4943550001403, "ci95": [3977.502604699789, 3982.617537927331], "bootstrap_draws": 10000, "seed": 20261013, "statistic": "median of acquisition medians", "resampling": "acquisitions then trials within chosen acquisition"}|
|stream_512mib|80|{"value": 4005.5694047075353, "ci95": [4003.0205706682423, 4008.1213650776785], "bootstrap_draws": 10000, "seed": 20261013, "statistic": "median of acquisition medians", "resampling": "acquisitions then trials within chosen acquisition"}|
|stream_512mib|40|{"value": 3713.9245299571385, "ci95": [3709.818149500351, 3716.803863037267], "bootstrap_draws": 10000, "seed": 20261013, "statistic": "median of acquisition medians", "resampling": "acquisitions then trials within chosen acquisition"}|

Useful payload is distinct from physical DRAM traffic. No BF16decoder throughput, area,energy or serving inference is established.
