"""Allocation-bound orchestration; GPU entrypoints stay in the frozen tree."""
import datetime as dt
import os
from pathlib import Path
import socket
import signal
import subprocess
import sys
import time

REPO=next(p for p in Path(__file__).resolve().parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from h200_priority_campaign import load,write,sha,publish


def prepare(root,source_session,minimum_s,report):
    def interrupted(signum,frame):raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,interrupted)
    old=load(source_session);job=os.environ['SLURM_JOB_ID']
    assert job.isdigit() and old['slurm_job_id']==job and old['expected_hostname']==socket.gethostname()
    assert os.getuid()==3449576 and sys.executable==old['python']
    state=subprocess.check_output(['scontrol','show','job','-o',job],text=True,timeout=25)
    fields=dict(item.split('=',1) for item in state.split() if '=' in item)
    assert fields['JobState']=='RUNNING' and fields['UserId'].endswith('('+str(os.getuid())+')')
    assert fields['NodeList']==socket.gethostname().split('.')[0] and 'gres/gpu:h200=2' in fields['AllocTRES'].split(',')
    cutoff=min(dt.datetime.fromisoformat(old['launch_cutoff']).timestamp(),dt.datetime.fromisoformat(fields['EndTime']).astimezone().timestamp()-900)
    assert cutoff-time.time()>=minimum_s,'complete declared case budget does not fit'
    assert load(Path(source_session).parent/'results/current_process.json')['status']=='idle'
    assert not subprocess.check_output(['nvidia-smi','--id='+old['gpu_uuid'],'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=25).strip()
    checked={}
    for name in ('h200_priority_campaign.py','h200_session.py','controlled_vllm_experiments.py','hf_full_reference.py','decode_precondition.py'):
        live=REPO/'scripts'/name;frozen=Path(old['frozen_source_root'])/'scripts'/name
        assert live.read_bytes()==frozen.read_bytes();checked[name]=sha(live)
    root=root.resolve();assert root.is_relative_to(REPO/'h200') and not root.exists()
    for name in ('environment','results','logs','analysis','configs','runs','profiles'):(root/name).mkdir(parents=True,exist_ok=False)
    write(root/'session.json',old)
    snapshots=root/'environment/controller_sources';snapshots.mkdir()
    controller_sources={}
    for source in Path(__file__).parent.glob('*.py'):
        data=source.read_bytes();(snapshots/source.name).write_bytes(data)
        controller_sources[source.name]=sha(source)
    (root/'analysis/report.md').write_text(report)
    write(root/'environment/admission.json',dict(job_id=job,source_session=str(source_session),source_session_sha256=sha(source_session),
        available_s=cutoff-time.time(),required_s=minimum_s,slurm=state,live_helpers_equal_frozen=checked,
        frozen_source_identity=old['frozen_source_identity'],gpu_uuid=old['gpu_uuid'],controller_sources=controller_sources))
    os.environ['H200_SESSION_CONFIG']=str(root/'session.json')
    from h200_priority_campaign import Worker
    return Worker(root,root/'session.json'),cutoff


def finish(root,message):
    # One blocking sequence: successful publisher completion precedes sealing.
    publish(root,message)
    from h200_sealed_handoff import archive_and_handoff
    return archive_and_handoff(root)
