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
assert proposal['status']=='CPU_checked_inactive_worker_cache_and_consumer_cohort_proposal' and proposal['CPU_tests']==47
assert not proposal['GPU_execution'] and not proposal['activated'] and not proposal['submitted'] and proposal['canonical_numerical_changes']==[]
assert hashlib.sha256((HERE/'logs/CPU_v2.log').read_bytes()).hexdigest()==proposal['CPU_log_sha256']
for folder,field in [('numerical','projected_replacements'),('candidate','candidate_additions')]:
    for path,digest in proposal[field].items():assert hashlib.sha256((HERE/folder/Path(path).name).read_bytes()).hexdigest()==digest
with (REPO/'.git/h200_checkpoint.lock').open('a') as checkpoint:
    fcntl.flock(checkpoint,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
    path=PREP/'results/campaign_progress.json';data=json.loads(path.read_text())
    assert data['current_job_id']=='17172525' and data['current_source_identity_expected']==proposal['canonical_numerical_identity']
    data['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    data['R54_worker_cache_candidate']=dict(root=str(HERE.relative_to(REPO)),status=proposal['status'],CPU_tests=47,
        projected_replacement_files=2,proposed_added_files=5,projected_numerical_files=358,
        projected_numerical_identity=proposal['projected_numerical_identity'],cache_protocol=proposal['cache_protocol'],
        canonical_numerical_changes=[],GPU_execution=False,activated=False,submitted=False,
        original_NVCC_failure_cause_resolved=False,full_campaign_scope_preserved=True,prerequisites=proposal['prerequisites'])
    central=REPO/'docs/h200_measurement_limitations_20261125.md'
    note=('\n### Follow-up: per-worker warm-cache integration is an inactive CPU proposal\n\n'
        'The legacy cache-copy helper omits FlashInfer compilation artifacts, so a namespaced worker restart would rebuild them. '
        'An optional v2session mapping and verified copy integration now exist as an inactive proposal, with47CPU tests. '
        'Legacy no-flag environment/copy behavior is unchanged. A retained CPU regression exposed dangling-receipt fallback; '
        'the draft now rejects dangling/symlink receipts. Evidence, hashes, exact commands and resume prerequisites: '
        +str(HERE.relative_to(REPO))+'/results/source_proposal.json and analysis/report.md. '
        'Namespace receipts do not prove allocation or closed source writers. Two-H200 owner/compiler-preflight/session '
        'integration, fresh GPU reference/realKV/placement and a bounded on-device pilot remain mandatory. '
        'No source promotion, extra allocation or GPU work occurred; current job17172525/source353 are preserved. '
        'Original NVCC root cause, decoder timing, producer penalty, loaded goodput and energy remain unresolved.\n')
    with (REPO/'.git/h200_limitations.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with central.open('a') as stream:stream.write(note)
    path.write_text(json.dumps(data,indent=2)+'\n')
    subprocess.run(['git','add','--',str(path.relative_to(REPO)),str(central.relative_to(REPO))],check=True)
receipt=PREP/'worker_cache_publication_17172525'
(receipt/'results').mkdir(parents=True,exist_ok=False)
(receipt/'logs').mkdir()
spec=importlib.util.spec_from_file_location('worker_cache_publisher',PREP/'compiler_prefill4096_preparation_16868159/candidate/publication.py')
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
result=helper.run_tree(['/usr/bin/python3','-B',str(REPO/'scripts/checkpoint_h200.py'),'--root',str(HERE),
    '--message','H200: prepare inactive per-worker FlashInfer cache integration;47CPU checks','--push'],
    receipt/'results/candidate.json',timeout_s=600,grace_s=5)
assert result['status']=='completed' and result['returncode']==0 and result['cleanup_complete'] and not result['remaining_pids']
print(json.dumps({k:result[k] for k in ['status','returncode','cleanup_complete','remaining_pids']}))
