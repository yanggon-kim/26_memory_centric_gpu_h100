# R27 bounded transport-monitor repair

R27consumer had61NVMLsamples with no GPU PID and was rejected; both probe exit codes0 do not qualify that attempt. Original raw evidence and archives stay immutable. Exact sampling gap mechanism remains unresolved.

The known-data transport worker now synchronizes after all6x64layer transfers and waits at most15s for its supervisor to acknowledge a live owned actor and immutable completed run. The supervisor must observe the actor via NVML and verify its live process identity; missing visibility, unknown/foreign ancestry, changed outputs, absent acknowledgement or deadline expiry remain failures. A CPU reader verifies the boundary, source/job/UUID/nonce, output hashes and final sample. Existing connector completion behavior is retained. This changes only the prospective functional-probe completion protocol, not clock thresholds, model outputs, tensor contents or accepted historical cohorts.

38CPUcontracts passed; see results/CPU_checks.json. These use fakeNVML, so actual visibility remains unqualified until a fresh allocated pair passes. The new complete source identity and all fileSHA256 values are in results/activation.json. FF-only pull completed at terminal boundary; both7843c845 andf2bc4f90 were verified ancestors.

Resume: publish this source, verify live scheduler empty andR27FAILED accounting, then submit exactly one2H200 continuation using the unchanged thermal-guarded window pipeline. Fresh source/ownership/native/full64HF gates precede4K/32Kpilot and complete comparisons; failed prerequisite remains failed and no favorable-clock retry is allowed.

Submitted job16428155 after terminalR27 and empty campaign queue; see results/submission.json for exact command, source and batchSHA. Queue admission is not GPUqualification.
