# R37 preparation:16Kcontention and selected-only32Kphysicalprefill

Reuse R36qualified4Kcontention and accepted8K/16Kphysicalprefill. GPU0runs16Konly. GPU1uses the distinct resident_prefill_selected_v1 profile history; no pooling with four legacyR36captures.

The legacy application executed both whole and chunk256 warmups/trials in every profiler capture, including the unselected condition. FourR36captures took530.6–592.9seconds each. The new opt-in mode performs only the selected condition while retaining3warmups,3full64tokentrials, strictHFanchor, prefixcoverage,63decodebarrier and every replay/physicalcounter gate. The first bounded capture must pass all gates before expansion. CPU tests cannot establish GPU correctness or first-hour completion.

No cleanTTFT/BW/goodput/energy claim is introduced. Existing defaultsmoke remains pairedwhole/chunk256; legacydefaultbehavior is covered by regression tests. Sourceepoch changes and previousdeclaredsources are sealed.

Next after sourcepublication: `/usr/bin/python3 -B h200/20261127_resident_preparation/selected_prefill16k_preparation_16698221/candidate/submit.py --check-only`, then the same command without `--check-only` exactly once.

- Limitation R37_selected_capture_history: Legacy32Kcomparison was preempted at4of6 captures; selected-only mode changes unprofiled condition history and is not GPUvalidated yet. Evidence: results/protocol.json; candidate/results/CPU_checks.json. Tried: Preserve legacysources and fourcaptures; distinct opt-in source/protocol removes othercondition only, retains3warmups3full64trials and all replay/counter gates. Resume: Boundedselectedcapture must pass exact source/ownership/output/prefix/replay/counter gates; measure actual elapsed before any runtime claim; no crossUUID/source pooling.
