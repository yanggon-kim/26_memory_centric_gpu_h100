# R30 pilot admission failure and terminal closeout

Slurm reports FAILED 1:0 after 1480 seconds on two allocated H200s. This is a controller failure, not preemption. The fresh 16K optimized reference, both full64 HF cache checks, synthetic transport and real-model KV functional checks passed. No timing pilot GPU role launched: its admission attempted to read gpu1/results/current_process.json, absent because the functional coordinator only ran a direct reference on gpu0 and used separate role roots for paired work.

Evidence: h200/20261202_job16495807_conditioned_producer/logs/pilot.log; the separate pilot results/admission_failure.json; functional results/worker_outcome.json; terminal accounting retained by this observer. No producer timing, clock/drift comparison, serving goodput or energy claim is supported. Both parent thermal guards passed. The existing controller stopped before quantitative expansion and preserved the failed admission.

Resume: preserve and independently verify the terminal archives, then initialize each fresh functional base with an explicit idle-process lifecycle record before its first child launch. Preserve missing-record rejection in downstream admission; do not synthesize a record into this sealed historical run. Check the no-active-job/source gates, test the repaired initialization and freeze a new source epoch before a fresh allocation. The completed functional evidence remains useful provenance, but timing samples and old source qualification cannot transfer.

Archive verification and exactly-once accounting are pending; this report will be finalized before this observer unit is sealed.

Terminal verification completed: all three scientific roots have independently rehashed archives and every member matches its manifest. Slurm allocated 0.8222222222222222 GPU-hours. See results/closeout.json for exact accounting and hashes. Account this job once in closed_job_ids; no scientific percentage increase. Original sealed roots were read only.
