# Next bounded optimized-attribution probe

The R42 producer has785 unmatched direct-launch kernels and no graph nodes in that set. Its consumer has56511 unmatched graph-node kernels plus1008 unmatched direct-launch kernels. Only logits_processor callbacks were observed. The next repair must observe actual compiled/direct and graph paths. Kernel names alone cannot establish semantic categories or layer identity.

The pinned PyTorch2.11.0+cu130 sources provide trace.enabled, trace.debug_dir, FX/IR/generated-code dumps and trace.provenance_tracking_level. The debug module can export inductor_provenance_tracking_node_mappings.json and kernel-to-post-grad origins, including external-kernel origins and source stacks. vLLM0.22.1 exposes compilation debug_dump_path, cache_dir and inductor_compile_config. Exact source hashes and line evidence are in ../results/source_audit.json. This is source inspection only: runtime configuration propagation and useful output remain unverified.

At a safe boundary after job16868159, first validate the configuration API on CPU in the exact staged runtime. A future GPU pilot should use unique, recorded node-local compiler/debug directories so that a pre-existing compiled cache cannot silently replace the requested observation. Preserve relevant configuration, actual propagated compiler settings, generated code, source stacks, FX/IR provenance, graph identity and Nsight launch metadata before cleanup. Do not save real tensors. Bound compile/runtime and metadata storage; preserve empty, failed and partial exports. These changes create a distinct instrumented cohort, never a clean timing result.

Start with a short batch1 exact64-output diagnostic on one allocated H200. Retain unchanged dynamic/StaticCache HF, source, actor, process ownership/isolation, closed monitor and thermal gates. Verify nonempty provenance for both generated and external launches. Require explicit request/tick matching and unambiguous launch-to-origin association. Fused kernels with origins in more than one category retain a fused/mixed category; missing module stacks, custom attention operations and graph nodes without verified associations remain unmatched. Success means useful verified associations, not a forced100% assignment.

Only extend to16K–32K or paired real-KV producer/consumer after that bounded gate passes. Use an independently eligible physical or scheduling case on the spare allocated device. A separate eager diagnostic may establish an eager breakdown, but keeps its own engine label. Any comparison against optimized execution needs matching scopes and independent instrumentation calibration; primary producer penalty, serving goodput and energy remain unresolved until those gates pass.

No compiler flag or source change is applied to the current pending physical-first job16868159. The active allocation must retain its published numerical and private-source identities.

## CPU preflight limitation

The first CPU API probe on the login host hid all GPUs and performed no compilation, but runtime import exceeded its90-second bound (exit124) before a result file appeared. No import traceback was emitted, so the cause is unknown. The exact attempted source and timeout receipt are preserved in results/config_api_probe_attempt1_source.py and results/config_api_probe_attempt1.json. This does not establish configuration acceptance or rejection and does not affect the pending traffic job.

The unexecuted successor uses public configuration attribute reads and30-second import stack diagnostics, with a new exclusive output path. Validate it once in the exact node-local staged runtime before a future compiler-enabled GPU pilot. Do not repeat the unchanged login import or claim a new attribution result.
