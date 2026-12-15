"""Publish tested terminal closeout preparation without touching live run roots."""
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
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
log=HERE/'logs/CPU_tests_v1.log'
assert 'Ran 9 tests' in log.read_text() and '\nOK\n' in log.read_text()
gate=json.loads((HERE/'results/live_gate_check.json').read_text())
assert gate['status']=='not_terminal_no_run_reads_or_writes'
readiness=dict(status='CPU_checked_terminal_finalizer_pending_actual_terminal_execution',job_id='17172525',
    CPU_tests=9,CPU_log_sha256=sha(log),source_sha256=sha(HERE/'finalize.py'),
    live_gate_check_sha256=sha(HERE/'results/live_gate_check.json'),GPU_execution=False,
    active_run_metadata_modified=False,scientific_acceptance=False,
    scope='Finalize only after terminal Slurm rows, ended watcher, recorded owner cleanup and closed publishers/monitors. Single-H200 actual accounting, full/partial/failed capture labels, then publication and strict archive followed by independent review. Any missing closure or already archived root fails closed for explicit recovery.',
    next_after_terminal='python3 -B '+str((HERE/'finalize.py').relative_to(REPO))+' --check-only')
(HERE/'results/readiness.json').write_text(json.dumps(readiness,indent=2)+'\n')
(HERE/'analysis/report.md').write_text('# Single-H200 recovery closeout preparation\n\n'
    'Nine CPU tests passed. A real live check read SlurmPENDING and refused all run reads/writes before planning metadata. '
    'The finalizer separates zero/partial/six-arm capture status from independent acceptance, charges the actual singleGPU '
    'rather than the preceding twoGPU allocation, preserves failure details, and requires closed monitors/publishers before metadata writes. '
    'Remote actor PIDs are not checked against login-node/proc. The known local watcher must have ended. '
    'A missing cleanup proof, non-idle owner state, uncertain publisher or archived input requires explicit recovery.\n\n'
    'Current job/source remain unchanged. After terminal accounting and watcher exit, run the check-only command in results/readiness.json, '
    'then finalize metadata, publish it, strictly archive every input, and use the independent4096reviewer. '
    'No GPU work, scientific result or closeout has been performed by this preparation.\n')
with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
    path=PREP/'results/campaign_progress.json';data=json.loads(path.read_text())
    assert data['current_job_id']=='17172525'
    data['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    data['R54_closeout_preparation']=dict(root=str(HERE.relative_to(REPO)),status=readiness['status'],
        CPU_tests=9,GPU_execution=False,active_run_metadata_modified=False,scientific_acceptance=False,
        next_after_terminal=readiness['next_after_terminal'])
    path.write_text(json.dumps(data,indent=2)+'\n')
    subprocess.run(['git','add','--',str(path.relative_to(REPO))],check=True)
receipt=PREP/'closeout_preparation_publication_17172525'
(receipt/'results').mkdir(parents=True,exist_ok=False)
(receipt/'logs').mkdir()
spec=importlib.util.spec_from_file_location('closeout_preparation_publisher',PREP/'compiler_prefill4096_preparation_16868159/candidate/publication.py')
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
result=helper.run_tree(['/usr/bin/python3','-B',str(REPO/'scripts/checkpoint_h200.py'),'--root',str(HERE),
    '--message','H200: prepare single-device terminal closeout;9CPU guards and live pending refusal','--push'],
    receipt/'results/preparation.json',timeout_s=600,grace_s=5)
assert result['status']=='completed' and result['returncode']==0 and result['cleanup_complete'] and not result['remaining_pids']
print(json.dumps({k:result[k] for k in ['status','returncode','cleanup_complete','remaining_pids']}))
