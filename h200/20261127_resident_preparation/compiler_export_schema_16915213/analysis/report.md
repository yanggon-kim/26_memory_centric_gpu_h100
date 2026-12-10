# Compiler export schema preparation

The failed R44 pilot has zero completed trials. This catalog statically parses checksum-verified partial exports without importing or executing generated code.

| Compiled region | Pre nodes | Post nodes | Emission entries | External wrapper entries |
|---|---:|---:|---:|---:|
| model__0_inference_0.0 | 38 | 49 | 3 | 1 |
| model__1_inference_1.1 | 45 | 77 | 8 | 4 |
| model__64_inference_2.2 | 10 | 37 | 6 | 3 |

The provenance format links pre/post graph nodes to emitted source symbols and indexed external wrapper callsites. These entries are not an observed runtime kernel list. Keep compiled-region identity and the callsite ordinal when names repeat; retain inverse-edge differences and nodes lacking origins rather than forcing coverage.

The readable FX export contains pseudo-Python and failed direct AST parsing; that first probe is retained in results/first_probe.json and first_probe.py. Runnable FX and generated wrappers are parsed as text/AST only. No CUDA, generated graph or model execution occurred.

Resume with the queued source707 compiler pilot. Require its own native and profiled exports, full64 references and exact selected launch/tick associations before any semantic attribution. External library dispatch, graph reuse and fused/unmatched work remain explicit unresolved categories. Intrusion calibration is required for quantitative timing. R44 partial symbols cannot be joined to R45 runtime as accepted evidence.

Evidence: results/catalog.json, the sealed failed-case audit and the original export hashes.
