# Campaign family metadata reconciliation

No new GPU measurements or numerical qualification. The campaign manifest had stale family summaries after job16372520: P1b still described its16Kcurve as unfinished, and P4b remained pending despite an accepted512-output aggregate baseline. Updated those two summaries from selected sealed accepted reviews. The verified selected review files match their archive manifests, independently rehashed transferred archives and actual tar members. Original archive inputs were not modified. This operation did not rerun the original numerical/clock/placement analyses.

P1b now explicitly retains the conditioned eagerB1/C16384curve:3acquisitions×9conditions×10timed trials,27original clock qualifications and7actual decoder placement proofs. Independently derived smallest tested SMcounts within5/10/25percent are132/80/40. The original sourceUUID/identity and conditional scope remain visible. B8/B32 strict-reference/capacity blocks, optimized restriction blocks and unresolved long-context/refinement cases remain open. No crossUUID/source/context timing pooling or ordinary-serving transfer is granted.

P4b is correctly partial. Its512-output conditioned eagerB1/C4096baseline has3acquisitions/30timed requests and15330pure decode tokens. The accepted median of acquisition medians is20.69789041635633ms/tick,95%CI20.616830563092506–20.724271677449025. This is an aggregate over511timed ticks per request, not per-token tails, injected prompts, optimized graph, ordinary serving or energy. The2048cohort is still2of3acquisitions; eligible completion/fresh cohort is queued in16378164.4096/injection/prefix/mixed/load work remains pending.

All other family records, blocked outcomes, closed jobIDs and40.19666666666666closed allocatedGPUhours are preserved. Job16378164is preserved. The rough26%qualified scientific subcase estimate is unchanged: it is not the percentage of jobs or full families completed. No entire eligible family is marked complete by this metadata correction. Four/eightGPU worker ratios and optionalTP remain deferred.

The queued numerical source and batch are unchanged. Current exact next command:

```sh
timeout 25s squeue -h -j 16378164 -o '%i|%T|%l|%Q|%M|%R'
```

- Limitation stale_family_summaries_after_R23: P1b/P4b family summaries lagged accepted16Kcurve and512baseline reviews stored elsewhere; the stale summaries could misstate remaining work or cause redundant captures.. Evidence: results/previous_campaign_manifest.json; results/reconciliation.json; selected original sealed reviews and archive receipts. Tried: Rehashed both selected review archives, checked their manifests/tar members and accepted scope/count fields, then reconciled only P1b/P4b. Other families, queuedjob and GPUhours preserved; no new numerical analysis.. Resume: Resolved metadata discrepancy. Reuse qualified results within their original scopes; retain all blocked and pending work. Coverage remains approximately26%..
