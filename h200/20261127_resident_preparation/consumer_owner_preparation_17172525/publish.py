"""Publish inactive cache integration without modifying queued source or run roots."""
import datetime
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
proposal=json.loads((HERE/'results/source_proposal.json').read_text())
assert proposal['status']=='CPU_checked_inactive_consumer_owner_proposal' and proposal['CPU_tests']==56
assert not proposal['GPU_execution'] and not proposal['activated'] and not proposal['submitted'] and proposal['canonical_numerical_changes']==[]
for name,digest in proposal['CPU_logs'].items():assert hashlib.sha256((HERE/'logs'/name).read_bytes()).hexdigest()==digest
for folder,field in [('numerical','projected_replacements'),('candidate','candidate_additions')]:
    for path,digest in proposal[field].items():assert hashlib.sha256((HERE/folder/Path(path).name).read_bytes()).hexdigest()==digest
with (REPO/'.git/h200_checkpoint.lock').open('a') as checkpoint:
    fcntl.flock(checkpoint,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
    path=PREP/'results/campaign_progress.json';data=json.loads(path.read_text())
    assert data['current_job_id']=='17172525' and data['current_source_identity_expected']==proposal['canonical_numerical_identity']
    data['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    data['R55_consumer_owner_preparation']=dict(root=str(HERE.relative_to(REPO)),status=proposal['status'],CPU_tests=56,
        projected_replacement_files=3,proposed_added_files=5,projected_numerical_files=358,
        projected_numerical_identity=proposal['projected_numerical_identity'],cache_protocol=proposal['cache_protocol'],
        canonical_numerical_changes=[],GPU_execution=False,activated=False,submitted=False,
        original_NVCC_failure_cause_resolved=False,full_campaign_scope_preserved=True,next_required=proposal['next_required'],requested_GPUs=2,time_max='04:00:00',time_min='03:00:00')
    central=REPO/'docs/h200_measurement_limitations_20261125.md'
    note=('\n### 2026-12-15: inactive two-H200 owner integration after accepted physical controls\n\n'
        'Job17172525 completed and all12physical-prefill controls are accepted. A new56CPU-test proposal connects the consumer-only '
        'post-prompt host-call pilot/cohort to an explicit two-H200 owner with per-role isolatedFlashInfer preflight, thermal guards, '
        'actual deadline and20minute reserve. Source hashes, tests, commands, scope and resume requirements: '
        +str(HERE.relative_to(REPO))+'/results/source_proposal.json and analysis/report.md. '
        'This draft is not activated or GPU-qualified. The original producer/joint-clock rejection is preserved; '
        'host engine-call measurements cannot replace producer penalty, GPU-event step latency, physicalBW, loaded goodput or energy. '
        'Those requirements remain unfinished. Request4hours/minimum3hours to admit fresh prerequisites and a complete fixed cohort '
        'if actual timing permits; preemption after the first hour can still interrupt it. Do not repeat accepted physical controls, '
        'pool partial allocations, weaken gates or modify sealed roots.\n')
    with (REPO/'.git/h200_limitations.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with central.open('a') as stream:stream.write(note)
    path.write_text(json.dumps(data,indent=2)+'\n')
    subprocess.run(['git','add','--',str(path.relative_to(REPO)),str(central.relative_to(REPO))],check=True)
receipt=PREP/'consumer_owner_publication_17172525'
(receipt/'results').mkdir(parents=True,exist_ok=False)
(receipt/'logs').mkdir()
spec=importlib.util.spec_from_file_location('worker_cache_publisher',PREP/'compiler_prefill4096_preparation_16868159/candidate/publication.py')
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
result=helper.run_tree(['/usr/bin/python3','-B',str(REPO/'scripts/checkpoint_h200.py'),'--root',str(HERE),
    '--message','H200: integrate inactive two-device consumer owner, isolated compile preflight and56CPU checks','--push'],
    receipt/'results/candidate.json',timeout_s=600,grace_s=5)
assert result['status']=='completed' and result['returncode']==0 and result['cleanup_complete'] and not result['remaining_pids']
print(json.dumps({k:result[k] for k in ['status','returncode','cleanup_complete','remaining_pids']}))
