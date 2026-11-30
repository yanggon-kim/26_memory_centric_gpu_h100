"""Versioned same-allocation orchestration; canonical numerical sources stay frozen."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

PREPARATION=Path(__file__).resolve().parent
REPOSITORY=PREPARATION.parents[2]
EXPECTED_NUM='61cb1a678a763d2054d4e67c1aec64214e1b0f1089c2aeaacb84453e69e0ffb3'
UUID='GPU-5fdf3697-20d4-8564-a920-317ecda4e1a9'


def run(arguments, timeout=30):
    return subprocess.run(list(map(str,arguments)),cwd=REPOSITORY,text=True,
        capture_output=True,check=True,timeout=timeout).stdout.strip()


def main(root):
    assert os.getuid()==3449576 and os.environ['SLURM_JOB_ID']=='16372520'
    source=REPOSITORY/'h200/20261130_job16372520_priority/gpu1'
    session=json.loads((source/'session.json').read_text())
    assert session['gpu_uuid']==UUID and session['expected_hostname']==socket.gethostname()
    assert session['frozen_source_identity']==EXPECTED_NUM
    outcome=json.loads((source/'results/worker_outcome.json').read_text())
    assert outcome['status'] in ('functional_captured_pending_CPU_review','blocked_functional_or_reference')
    review_path=PREPARATION/'serving_input_review/results/serving_pilot_CPU_review.json'
    review=json.loads(review_path.read_text())
    assert type(review['functional_evidence_valid']) is bool
    assert review['source_identity']==EXPECTED_NUM
    # A terminal blocked serving outcome does not block an independent shape.
    # Preserve its actual CPU verdict; the new prefill case has its own gates.
    if review['functional_evidence_valid']:
        assert not review['errors'] and review['completed_development_traces']==18
    else:
        assert review['errors']
    assert review['gpu_uuid']==UUID
    assert review['session_sha256']==hashlib.sha256((source/'session.json').read_bytes()).hexdigest()
    assert review['disposition_sha256']==hashlib.sha256((source/'results/serving_pilot_disposition.json').read_bytes()).hexdigest()
    current=json.loads((source/'results/current_process.json').read_text())
    assert current['status']=='idle'
    state=run(['scontrol','show','job','-o','16372520'])
    fields=dict(item.split('=',1) for item in state.split() if '=' in item)
    assert fields['JobState']=='RUNNING' and '(3449576)' in fields['UserId']
    assert 'gres/gpu:h200=2' in fields['AllocTRES'].split(',')
    assert fields['NodeList']==socket.gethostname().split('.')[0]
    end=dt.datetime.fromisoformat(fields['EndTime']).astimezone().timestamp()
    available=min(end-900,dt.datetime.fromisoformat(session['launch_cutoff']).timestamp())-time.time()
    assert available>=1200, 'whole bounded8Ksmoke/reference and adaptivefullcohort admission do not fit'
    assert not run(['nvidia-smi','--id='+UUID,'--query-compute-apps=pid','--format=csv,noheader,nounits']), 'GPU1must be idle'
    checked={}
    for name in ('h200_priority_campaign.py','h200_session.py','h200_prefill_campaign.py',
                 'h200_prefill_resident.py','h200_resident_campaign.py','hf_full_reference.py',
                 'controlled_vllm_experiments.py','h200_review_functional_pilots.py'):
        live=(REPOSITORY/'scripts'/name).read_bytes()
        assert live==(Path(session['frozen_source_root'])/'scripts'/name).read_bytes(),name
        checked[name]=hashlib.sha256(live).hexdigest()
    root=root.resolve();assert root.parent==PREPARATION.parent and not root.exists()
    root.mkdir()
    for name in ('environment','results','logs','analysis','configs','runs','profiles'):(root/name).mkdir()
    (root/'analysis/report.md').write_text('# Independent8Kprefill continuation\n\nNew own cohort on allocatedGPU1after completed servingpilot/reference/read-only CPUreview. Other allocatedUUIDcontinues16KSMwork. Canonical8Kwhole/chunkpilot, strictfull64dualHF, exactprefixcoverage and measured-budget admission precede3independent five-condition acquisitions. OrdinaryTTFT, puredecode and physicaltraffic remain distinct; correctness-only or partial results do not qualify ratios.\n')
    from_copy=dict(session)
    for key in ('frozen_source_root','frozen_source_identity'):from_copy.pop(key)
    from_copy.update(workspace='/tmp/h200_priority_3449576_16372520_1_prefill8k_v1',
        source_commit=run(['git','--no-optional-locks','rev-parse','HEAD']),resumed_from=str(source/'session.json'))
    Path(from_copy['workspace']).mkdir(exist_ok=False)
    session_path=root/'session.json';session_path.write_text(json.dumps(from_copy,indent=2)+'\n')
    os.environ.update(H200_SESSION_CONFIG=str(session_path),CUDA_HOME=session['cuda_home'],
        CUDA_INSTALL_PATH=session['cuda_home'],PYTHONNOUSERSITE='1',OMP_NUM_THREADS='4',MAX_JOBS='4',TORCHINDUCTOR_COMPILE_THREADS='4')
    os.environ['PATH']=session['cuda_home']+'/bin:'+os.environ['PATH']
    quota=run([sys.executable,'-B',REPOSITORY/'scripts/h200_quota_guard.py','--output',root/'environment/quota_admission.json'])
    run([sys.executable,'-B',REPOSITORY/'scripts/freeze_shoreline.py','--session',session_path,'--activate'],timeout=120)
    assert json.loads(session_path.read_text())['frozen_source_identity']==EXPECTED_NUM
    sys.path.insert(0,str(REPOSITORY/'scripts'))
    from h200_priority_campaign import Worker,write,publish,limitation
    from h200_prefill_campaign import capture
    write(root/'environment/controller_admission.json',{'checked_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
        'available_s':available,'minimum_admission_s':1200,'source_identity':EXPECTED_NUM,
        'controller_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'live_controller_sources_equal_frozen':checked,'preceding_serving_review':str(review_path),
        'preceding_serving_review_sha256':hashlib.sha256(review_path.read_bytes()).hexdigest(),
        'GPU_pids_before_launch':[],'scope':'Orchestration only; canonical frozen8Kpilot/prefixcoverage/HF/3x5x10/source/clock/isolation gates unchanged.'})
    worker=Worker(root,session_path)
    try:
        result=capture(worker,8192)
        write(root/'results/worker_outcome.json',result)
    except BaseException as error:
        write(root/'results/worker_outcome.json',{'status':'failed','error':repr(error)})
        limitation(root,'prefill8K_continuation',repr(error),'results/worker_outcome.json',
            'Existing canonical8Kcontroller with separate actualUUID/NUM/pilot/strictHF/prefix/budget gates',
            'Preserve partial evidence; no ratios until complete3x5x10and originalsource/clock/isolation/correctness review')
        raise
    finally:publish(root,'H200 R23 independent8Kprefill: preserve actual captured and unresolved disposition')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    main(parser.parse_args().root)
