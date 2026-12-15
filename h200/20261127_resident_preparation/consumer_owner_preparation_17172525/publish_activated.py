"""Publish the activated exact source before any two-H200 submission."""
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
load=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
proposal=load(HERE/'results/source_proposal.json')
activation=load(HERE/'results/activation_attempt.json')
assert activation['status']=='activated_exact_source_verified_no_GPU_not_submitted'
declaration=load(HERE/'private/results/activation.json')
assert declaration['numerical_files']==proposal['projected_numerical_files']
assert declaration['numerical_identity']==proposal['projected_numerical_identity']
assert all(sha(REPO/name)==digest for name,digest in declaration['numerical_files'].items())
assert all(sha(HERE/'private'/name)==digest for name,digest in declaration['orchestration_files'].items())
assert not subprocess.check_output(['timeout','25s','squeue','-h','-u','jkim4112','-o','%i|%T'],text=True).strip()
with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
    path=PREP/'results/campaign_progress.json';data=load(path)
    assert '17172525' in data['closed_job_ids'] and data['R54_closeout']['independent_review_complete']
    data['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    data['R55_consumer_owner_activation']=dict(root=str(HERE.relative_to(REPO)),status=activation['status'],
        numerical_identity=declaration['numerical_identity'],numerical_files=358,private_files=5,
        CPU_tests=56,GPU_execution=False,submitted=False,source_only_verification_passed=True)
    data['next_numerical_source_identity']=declaration['numerical_identity']
    data['next_exact_command']='python3 -B '+str(HERE.relative_to(REPO)/'submit.py')
    data['next_required_action']='Verify published358-file source and5private files; submit one two-H200 job. Fresh compiler/reference/realKV/placement proofs precede prospective consumer pilot and fixed3x10. Original producer-clock rejection and full campaign requirements remain.'
    path.write_text(json.dumps(data,indent=2)+'\n')
    subprocess.run(['git','add','--',str(path.relative_to(REPO))],check=True)
    with (HERE/'analysis/report.md').open('a') as stream:
        stream.write('\n## Activation after terminal review\n\nThe56CPU-checked proposal was activated after all18prior seals and the accepted review were reverified. Three replaced source files are preserved byte-for-byte under baseline_source; all358canonical files and5private files passed the real source-only entrypoint. No GPU work or submission occurred during activation. Exact record: results/activation_attempt.json. Source publication must precede submission.\n')
receipt=PREP/'consumer_owner_source_publication_17172525'
(receipt/'results').mkdir(parents=True,exist_ok=False)
(receipt/'logs').mkdir()
spec=importlib.util.spec_from_file_location('activated_source_publisher',PREP/'compiler_prefill4096_preparation_16868159/candidate/publication.py')
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
result=helper.run_tree(['/usr/bin/python3','-B',str(REPO/'scripts/checkpoint_h200.py'),'--root',str(HERE),
    '--message','H200: activate exact two-H200 consumer owner with isolated caches and bounded preflight','--push'],
    receipt/'results/source.json',timeout_s=600,grace_s=5)
assert result['status']=='completed' and result['returncode']==0 and result['cleanup_complete'] and not result['remaining_pids']
print(json.dumps({k:result[k] for k in ('status','returncode','cleanup_complete','remaining_pids')}))
