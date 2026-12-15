"""Pin an inactive five-module source proposal; never promote or launch it."""
import ast
import datetime
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    for path in HERE.rglob('*.py'):ast.parse(path.read_text(),filename=str(path))
    log=HERE/'logs/CPU_v2.log'
    assert 'Ran 36 tests' in log.read_text() and '\nOK\n' in log.read_text()
    actual={str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches')
        for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
        and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    identity=hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()
    assert len(actual)==353 and identity=='7f25c1bd412a3797312db9b7035281a1c1963086cb05e0fbbede160c25969750'
    additions={'scripts/'+p.name:sha(p) for p in (HERE/'candidate').glob('*.py')}
    assert len(additions)==5 and not set(additions)&set(actual)
    projected={**actual,**additions};assert len(projected)==358
    proposal=dict(status='CPU_checked_inactive_consumer_pilot_and3x10_candidate_not_integrated',
        observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),current_preserved_job='17172525',
        canonical_numerical_files=actual,canonical_numerical_identity=identity,canonical_numerical_changes=[],
        candidate_additions=additions,projected_numerical_files=projected,
        projected_numerical_identity=hashlib.sha256(json.dumps(projected,sort_keys=True).encode()).hexdigest(),
        CPU_tests=36,CPU_log_sha256=sha(log),GPU_execution=False,activated=False,submitted=False,
        quantitative_controller_implemented_as_inactive_candidate=True,
        original_joint_clock_gate_changed=False,original_producer_rejection_retained=True,
        scope='Explicit-eager B1/C4096 realKV consumer post-prompt host calls only. Three independent acquisitions, ten timed trials per document/arm, two full64reference documents; full-before/restricted/full-after in each acquisition.',
        prospective_source_and_scope_required=True,three_acquisitions_required=True,pilot_samples_in_estimator=0,
        consumer_clock_gate='Original full consumer request envelope and pooled<=5percent clocks',
        control_drift_gate='<=5percent within and across acquisitions',
        transfer_gate='Synchronized real sends before every selected one of62post-prompt calls',
        final_admission_required=['Terminal Slurm accounting','Strict archive/member/live-tree checks',
            'Independent source/reference/actual placement/instrumentation/isolation/clock/drift assessment'],
        prerequisites=['Finish and close current recovery before canonical promotion',
            'Integrate a versioned two-H200 owner with actual UUID/deadline/thermal and closed-publisher handling',
            'Qualify per-worker FlashInfer cache/session handling using current recovery evidence',
            'Fresh same-allocation full64dualHF/realKV/placement prerequisites',
            'New prospective bounded pilot in the complete projected source epoch before quantitative collection',
            'Pilot-derived whole-comparison protected budget must fit actual allocation; keep failed/partial arms'],
        full_campaign_scope_preserved=True,producer_penalty_qualified=False,decoder_GPU_event_latency_qualified=False,
        end_to_end_goodput_qualified=False,energy_qualified=False)
    (HERE/'results/source_proposal.json').write_text(json.dumps(proposal,indent=2)+'\n')
    (HERE/'analysis/report.md').write_text('# Inactive consumer component pilot and fixed3x10 comparison\n\n'
        'Five candidate modules and36CPU tests implement the prospective component pilot, fixed3acquisition/10trial controller, '
        'and independent host-interval statistics. An actual source-guard test used a temporary complete358-file projected epoch. '
        'The canonical353-file source, current job17172525 and original joint-clock rejection are unchanged. '
        'Earlier three-module preparation remains preserved under consumer_scope_preparation_17172525.\n\n'
        'At explicit-eager B1/C4096 with realKV and two fixed full64reference documents, each acquisition runs '
        'full-before/restricted/full-after using fresh supervised role processes. Select62post-prompt consumer host calls per request '
        'after synchronized real sends. Preserve producer clocks and reject consumer-clock, transfer, output, source, monitor, '
        'process, hardware, trial-count or5%control-drift failures. The original producer-penalty question cannot use this component protocol. '
        'Pilot samples never enter the estimator. Hierarchical inference uses3acquisitions/10requests;62calls and2documents '
        'do not become independent acquisitions. Ratios remain unadmitted pending terminal/archive/placement/instrumentation assessment.\n\n'
        'This code is inactive and not integrated with a two-H200 launch owner. Per-worker cache/session handling, '
        'actual allocated UUIDs/deadline, thermal guards, fresh full64dualHF/realKV/placement prerequisites and a new on-device '
        'bounded pilot remain required before collection. Whole-cohort budget checks preserve20minutes for closeout. '
        'A consumer host-call component result would not complete producer/connector breakdown, GPU-event decoder latency, '
        'loaded TTFT/goodput, physical traffic or energy. Full P0–P5 and follow-up scope remains active.\n\n'
        'CPU command: `python3 -B -m unittest discover -s h200/20261127_resident_preparation/consumer_quant_preparation_17172525 -p test_*.py -v`. '
        'Pinned source and prerequisites: results/source_proposal.json. Next live command remains '
        '`timeout 25s squeue -h -j 17172525 -o \'%i|%T|%l|%Q|%M|%R\'`.\n')
    print(json.dumps({k:proposal[k] for k in ('status','CPU_tests','projected_numerical_identity','activated','submitted','GPU_execution')}))

if __name__=='__main__':main()
