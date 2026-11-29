# H200 R18 native service at 132 / 112 / 96 SMs

All ten native conditions qualified across three independent acquisitions and ten timed trials per count. Actual NSYS transfer-kernel contexts and driver grants passed at all three counts; observed SM-ID cardinalities were132,112,96. Source, UUID, sampled isolation, correctness and pooled five-percent clock gates passed. All observed timed clocks were1980MHz SM and3201MHz memory.

| Pattern | SMs | Event ms / launch (95% CI) | Ratio to full (95% CI) | Useful payload GB/s (95% CI) |
|---|---:|---|---|---|
| fma_blocks132 | 132 | 0.0115717 [0.0114022, 0.0116794] | 1 [0.994023, 1.0059] | NA |
| fma_blocks132 | 112 | 0.0115856 [0.0115487, 0.0116763] | 1.00318 [0.993424, 1.01348] | NA |
| fma_blocks132 | 96 | 0.0114872 [0.0113911, 0.0116111] | 0.995365 [0.979754, 1.01364] | NA |
| gather_1mib | 132 | 0.014011 [0.0137874, 0.0141189] | 1 [0.975081, 1.0267] | 149.681 [148.535, 152.106] |
| gather_1mib | 112 | 0.0138221 [0.0135779, 0.0139042] | 0.986688 [0.961243, 1.00244] | 151.725 [150.83, 154.453] |
| gather_1mib | 96 | 0.0141071 [0.0139084, 0.0145762] | 1.0178 [0.991696, 1.04132] | 148.66 [143.875, 150.783] |
| gather_512mib | 132 | 3.91242 [3.91178, 3.91439] | 1 [0.999642, 1.00037] | 274.444 [274.306, 274.49] |
| gather_512mib | 112 | 3.92126 [3.92041, 3.92314] | 1.00231 [1.00176, 1.00275] | 273.825 [273.694, 273.885] |
| gather_512mib | 96 | 3.92984 [3.92821, 3.93106] | 1.00439 [1.00389, 1.00475] | 273.228 [273.143, 273.341] |
| paged128_1mib | 132 | 0.0138864 [0.013751, 0.0139734] | 1 [0.992133, 1.00776] | 151.022 [150.083, 152.509] |
| paged128_1mib | 112 | 0.0138223 [0.0136749, 0.0139164] | 0.996582 [0.985358, 1.0064] | 151.722 [150.699, 153.359] |
| paged128_1mib | 96 | 0.0139565 [0.0138794, 0.0140635] | 1.00775 [0.997571, 1.01959] | 150.265 [149.12, 151.099] |
| paged128_512mib | 132 | 0.26789 [0.267599, 0.268082] | 1 [0.999142, 1.00084] | 4008.15 [4005.28, 4012.5] |
| paged128_512mib | 112 | 0.267893 [0.267764, 0.268049] | 1.00014 [0.999146, 1.00104] | 4008.09 [4005.77, 4010.02] |
| paged128_512mib | 96 | 0.267732 [0.267436, 0.267841] | 0.999242 [0.998164, 1.00013] | 4010.52 [4008.88, 4014.94] |
| pointer_1mib_chains1 | 132 | 18.2747 [18.2723, 18.277] | 1 [0.9998, 1.0002] | 0.0573859 [0.0573788, 0.0573935] |
| pointer_1mib_chains1 | 112 | 18.3908 [18.388, 18.3925] | 1.00635 [1.0061, 1.0065] | 0.0570237 [0.0570186, 0.0570325] |
| pointer_1mib_chains1 | 96 | 18.3915 [18.39, 18.3933] | 1.00642 [1.0062, 1.00656] | 0.0570216 [0.0570158, 0.0570262] |
| stream_1mib | 132 | 0.0146343 [0.0143529, 0.0148923] | 1 [0.980122, 1.02017] | 143.314 [140.826, 146.126] |
| stream_1mib | 112 | 0.0147536 [0.0144846, 0.0149207] | 1.00527 [0.986931, 1.02689] | 142.146 [140.553, 144.785] |
| stream_1mib | 96 | 0.0148226 [0.0145477, 0.0150211] | 1.00901 [0.988088, 1.03387] | 141.485 [139.614, 144.157] |
| stream_512mib | 132 | 0.269818 [0.269655, 0.269948] | 1 [0.999363, 1.00067] | 3979.51 [3977.58, 3981.91] |
| stream_512mib | 112 | 0.270236 [0.270034, 0.270356] | 1.00132 [1.00072, 1.00217] | 3973.34 [3971.59, 3976.32] |
| stream_512mib | 96 | 0.26999 [0.269867, 0.270202] | 1.00071 [1, 1.00155] | 3976.97 [3973.85, 3978.79] |
| stride17_1mib | 132 | 0.0141253 [0.0138743, 0.0141603] | 1 [0.993217, 1.00654] | 148.468 [148.101, 151.154] |
| stride17_1mib | 112 | 0.0137519 [0.0136224, 0.0140368] | 0.982195 [0.971563, 0.993478] | 152.5 [149.405, 153.95] |
| stride17_1mib | 96 | 0.0140004 [0.0137625, 0.01407] | 0.991505 [0.975401, 1.00779] | 149.793 [149.054, 152.382] |
| stride17_512mib | 132 | 2.84674 [2.84446, 2.84808] | 1 [0.999416, 1.00058] | 377.183 [377.005, 377.485] |
| stride17_512mib | 112 | 2.77629 [2.77384, 2.77812] | 0.975406 [0.974283, 0.976065] | 386.755 [386.499, 387.096] |
| stride17_512mib | 96 | 2.71353 [2.71144, 2.71775] | 0.953569 [0.952557, 0.954697] | 395.7 [395.085, 396.005] |

The producer uses three warmups per case and its existing compact pattern set (`--pilot`), with all ten timed trials retained. Event times are per launch after dividing each trial by its recorded repetition count. Confidence intervals resample acquisitions and then trials; ratio estimates pair acquisition IDs. Measurement Python/NumPy2.2.6 was used, recorded in the review.

Useful payload is the native algorithm’s requested bytes, not measured physical HBM traffic. FP32 FMA and one-chain pointer controls do not measure BF16 decoder compute or memory latency of a transformer. No automatic transfer to decoder service, energy, area, or the original-device eager SM threshold is claimed. Chosen counts bracket the retained5% threshold but that threshold is not re-established on this UUID.

The current same-board optimized decoder traffic captures have failed clean clock envelopes and a three-tick/63-tick timing-scope mismatch. This qualified native comparison does not repair those decoder joins. Native physical counter joins and any retuning intervention remain unresolved.

Job16330883 was PREEMPTED at15:24:19UTC after3628seconds. All nine service producers and their process sidecars finished before termination; the final independent CPU qualification ran afterward. The queued serving continuation never started.

Reproduce before altering archived inputs:
```sh
CUDA_VISIBLE_DEVICES='' /storage/scratch1/6/jkim4112/envs/h200_priority_20261125/bin/python -B h200/20261127_resident_preparation/review_native_service_16330883.py --acquisitions 3
```

Exact commands are preserved in each copied task, outer supervisor and inner process record. Original/copy hashes and raw NSYS/SQLite, monitors, logs, source snapshots and PTX are preserved in `results/evidence_copy_receipt.json`. Archive this closed unit only after checkpoint publication; never rerun a writer into it afterward.
