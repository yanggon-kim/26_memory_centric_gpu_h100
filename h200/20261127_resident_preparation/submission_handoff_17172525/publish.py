"""Publish submission and terminal-reader readiness, excluding live watcher/run roots."""
import datetime
import fcntl
import importlib.util
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
manifest=PREP/'results/campaign_progress.json'
with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
    d=json.loads(manifest.read_text());assert d['current_job_id']=='17172525'
    d['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    d['R54_terminal_reviewer']=dict(root=str((PREP/'isolated_cache_review_preparation_17141110').relative_to(REPO)),
        status='CPU_checked_terminal_reviewer_prepared_GPU_review_pending',job_id='17172525',CPU_tests=15,GPU_execution=False)
    d['current_queue_watcher']=dict(root=str((PREP/'queue_watch_17172525').relative_to(REPO)),pid=1975768,
        tmux_window='h200-campaign:watch17172525',scheduler_poll_interval_s=300)
    manifest.write_text(json.dumps(d,indent=2)+'\n')
    subprocess.run(['git','add','--',str(manifest.relative_to(REPO))],check=True)
receipt=PREP/'submission_publication_17172525'
(receipt/'results').mkdir(parents=True,exist_ok=False)
(receipt/'logs').mkdir()
spec=importlib.util.spec_from_file_location('submission_publisher',PREP/'compiler_prefill4096_preparation_16868159/candidate/publication.py')
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
command=['/usr/bin/python3','-B',str(REPO/'scripts/checkpoint_h200.py')]
for root in [PREP/'isolated_cache_recovery_17141110',PREP/'isolated_cache_review_preparation_17141110',HERE]:
    command+=['--root',str(root)]
command+=['--message','H200: submit isolated-cache1K4096 recovery17172525; qualify terminal reviewer on15CPU tests','--push']
result=helper.run_tree(command,receipt/'results/submission.json',timeout_s=600,grace_s=5)
assert result['status']=='completed' and result['returncode']==0 and result['cleanup_complete'] and not result['remaining_pids']
print(json.dumps({k:result[k] for k in ['status','returncode','cleanup_complete','remaining_pids']}))
