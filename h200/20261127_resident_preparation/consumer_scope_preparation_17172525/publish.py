"""Publish inactive future pilot source; preserve current numerical source/job."""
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
assert proposal['status']=='CPU_tested_inactive_candidate_not_integrated' and proposal['CPU_tests']==25
assert not proposal['GPU_execution'] and not proposal['activated'] and not proposal['submitted']
assert proposal['canonical_numerical_changes']==[] and not proposal['original_joint_clock_gate_changed']
assert hashlib.sha256((HERE/'logs/CPU_contract_v3.log').read_bytes()).hexdigest()==proposal['CPU_log_sha256']
with (REPO/'.git/h200_checkpoint.lock').open('a') as checkpoint:
    fcntl.flock(checkpoint,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
    path=PREP/'results/campaign_progress.json'
    data=json.loads(path.read_text());assert data['current_job_id']=='17172525'
    assert data['current_source_identity_expected']==proposal['canonical_numerical_identity']
    data['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    data['R54_consumer_scope_candidate']=dict(root=str(HERE.relative_to(REPO)),status=proposal['status'],
        CPU_tests=25,canonical_numerical_changes=[],projected_numerical_identity=proposal['projected_numerical_identity'],
        activated=False,submitted=False,GPU_execution=False,
        original_joint_clock_gate_changed=False,full_campaign_scope_preserved=True,
        pending_integration=proposal['prerequisites'],future_quantitative_comparison_implemented=False)
    central=REPO/'docs/h200_measurement_limitations_20261125.md'
    note=('\n## 2026-12-15: future consumer-component pilot is CPU preparation only\n\n'
        'The separately declared eager consumer post-prompt host-call pilot candidate passed25CPU tests, '
        'but is not integrated into an allocated two-H200 owner, activated, submitted or validated on GPUs. '
        'Evidence and exact CPU command: '+str(HERE.relative_to(REPO))+'/results/source_proposal.json and analysis/report.md. '
        'The existing353-file numerical source and current job17172525 are preserved. '
        'Pending prerequisites include per-worker cache/session handling after the current isolated-cache recovery, '
        'actual UUID/deadline/thermal and closed-publisher ownership, fresh same-allocation full64dualHF/realKV/placement '
        'and a prospectively declared bounded on-device pilot. A separate fixed3acquisition/10trial quantitative '
        'controller remains unimplemented. Retain the original producer-clock rejection; GPU-step timing, '
        'producer/connector breakdown, loaded TTFT/goodput and energy remain required and unqualified. '
        'Resume at a terminal safe source boundary after the current control closes; no pending work counts as evidence.\n')
    with (REPO/'.git/h200_limitations.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with central.open('a') as stream:stream.write(note)
    path.write_text(json.dumps(data,indent=2)+'\n')
    subprocess.run(['git','add','--',str(path.relative_to(REPO)),str(central.relative_to(REPO))],check=True)
receipt=PREP/'consumer_candidate_publication_17172525'
(receipt/'results').mkdir(parents=True,exist_ok=False)
(receipt/'logs').mkdir()
spec=importlib.util.spec_from_file_location('consumer_candidate_publisher',PREP/'compiler_prefill4096_preparation_16868159/candidate/publication.py')
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
result=helper.run_tree(['/usr/bin/python3','-B',str(REPO/'scripts/checkpoint_h200.py'),'--root',str(HERE),
    '--message','H200: prepare inactive post-transfer consumer pilot with25CPU checks; preserve current job','--push'],
    receipt/'results/candidate.json',timeout_s=600,grace_s=5)
assert result['status']=='completed' and result['returncode']==0 and result['cleanup_complete'] and not result['remaining_pids']
print(json.dumps({k:result[k] for k in ['status','returncode','cleanup_complete','remaining_pids']}))
