"""Publish a static pending handoff; the live watcher root is excluded."""
import fcntl
import importlib.util
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=PREP/'results/campaign_progress.json';d=json.loads(path.read_text())
    assert d['current_job_id']=='17187495' and d['current_source_identity_expected']=='786d7071fb72b75652a8ba7a660fe5936f82df7f37a6b7f4199a9c8e465b8f77'
    d['current_read_only_watcher']=dict(pid=448803,root='h200/20261127_resident_preparation/queue_watch_17187495',interval_s=300,tmux='h200-campaign:watch17187495')
    for family in d['families']:
        if family['id'] in ('P3b','P5a'):
            family['active_attempt']=dict(job_id='17187495',status='queued_consumer_component_prerequisites',
                scope='Fresh C4096realKV/reference/placement and prospective post-prompt host-call pilot; fixed3x10 only if qualified and time fits. No producer penalty or loaded-serving admission from this component.')
    path.write_text(json.dumps(d,indent=2)+'\n')
    subprocess.run(['git','add','--',str(path.relative_to(REPO))],check=True)
receipt=PREP/'submission_publication_17187495'
(receipt/'results').mkdir(parents=True,exist_ok=False);(receipt/'logs').mkdir()
spec=importlib.util.spec_from_file_location('pending_publisher',PREP/'compiler_prefill4096_preparation_16868159/candidate/publication.py')
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
command=['/usr/bin/python3','-B',str(REPO/'scripts/checkpoint_h200.py')]
for root in (HERE,PREP/'consumer_owner_preparation_17172525'):command+=['--root',str(root)]
command+=['--message','H200: submit two-H200 consumer comparison job17187495 and record frozen source handoff','--push']
result=helper.run_tree(command,receipt/'results/pending.json',timeout_s=600,grace_s=5)
assert result['status']=='completed' and result['returncode']==0 and result['cleanup_complete'] and not result['remaining_pids']
print(json.dumps({k:result[k] for k in ('status','returncode','cleanup_complete','remaining_pids')}))
