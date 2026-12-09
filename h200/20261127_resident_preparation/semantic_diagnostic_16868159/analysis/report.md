# R42 unmatched launch diagnostic

Derived only from the sealed, independently reproduced R42 instrumented capture. Kernel names and launch APIs are not proof of semantic module/category, layer identity or clean performance. Duration sums include overlap and profiler intrusion; no wall fractions, producer penalty, goodput, bandwidth or energy claim.

producer: 785 of 914 selected kernels remain unattributed; 386 module paths unobserved. Observed module paths: logits_processor.
Unmatched launch APIs: {'cudaLaunchKernel_v7000': 207, 'cuLaunchKernelEx': 257, 'cuLaunchKernel': 321}; nonnull graph node IDs: 0.

consumer: 57519 of 57710 selected kernels remain unattributed; 386 module paths unobserved. Observed module paths: logits_processor.
Unmatched launch APIs: {'cudaLaunchKernel_v7000': 945, 'cuLaunchKernelEx': 63, 'cudaGraphLaunch_v10000': 56511}; nonnull graph node IDs: 56511.

A successor attribution repair must observe the actual execution path for the missing modules. Repeating Python forward hooks unchanged is unsupported by these results. Preserve the verified eager curve under its own label. Any compiled-operation or graph-node mapping needs pinned source, an explicit fused/other/unmatched category, exact request/tick association and independent instrumentation calibration before a clean producer-cost comparison. Kernel-name matching alone will not close that gate.

Current allocation work remains the separate physical-first16K/32K traffic job16868159. This CPU catalog changes neither its source nor its measurement protocol.
