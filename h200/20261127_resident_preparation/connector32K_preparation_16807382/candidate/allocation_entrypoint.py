"""Fresh two-H20032Kreal-KV attribution; no priming or clean timing retry."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from h200_priority_campaign import load,write,sha,limitation
from publication import publish,assert_publishers_stopped
from thermal_guard import Guard

def numerical_files():
    return {str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches')
        for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
        and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}

def allocation_gate(fields,job,host,uid,now):
    assert job.isdigit() and fields['JobId']==job and fields['JobState']=='RUNNING'
    assert uid==3449576 and fields['UserId'].endswith('('+str(uid)+')')
    assert fields['NodeList']==host.split('.')[0]
    tres=dict(p.split('=',1) for p in fields['AllocTRES'].split(',') if '=' in p)
    assert int(tres['gres/gpu'])==int(tres['gres/gpu:h200'])==2
    cutoff=dt.datetime.fromisoformat(fields['EndTime']).timestamp()-900
    assert cutoff-now>=4500,'complete fresh functional2400s and connector1800s with coordination margin required'
    return cutoff

def stage_command(kind,root,core):
    if kind=='functional':
        return [sys.executable,REPO/'scripts/h200_native_functional_campaign.py',
            '--context','32704','--preceding-job','16807382','--reference-engine','graph',
            '--monitor-spool-protocol','node_local_jsonl_v1','--root',core]
    if kind=='physical':
        return [sys.executable,HERE/'physical_followup.py','--root',root/'post_connector_prefill/c16384_chunk1024']
    assert kind=='connector'
    return [sys.executable,REPO/'scripts/h200_connector_capture_campaign.py',
            '--functional-root',core,'--root',root/'connector_semantic','--semantic-modules']

def functional_gate(core,job,identity):
    outcome=load(core/'results/worker_outcome.json')
    assert outcome['status']=='functional_prerequisites_passed'
    certificate=core/'model/results/native_model_CPU_review.json'
    assert Path(outcome['model_review']).resolve()==certificate.resolve()
    assert sha(certificate)==outcome['model_review_sha256']
    reviewed=load(certificate)
    assert reviewed['status']=='native_model_functional_review_passed' and reviewed['job_id']==job and not reviewed['errors']
    sessions=[load(core/f'gpu{i}/session.json') for i in (0,1)]
    assert all(s['slurm_job_id']==job and s['monitor_spool_protocol']=='node_local_jsonl_v1' for s in sessions)
    assert len({s['gpu_uuid'] for s in sessions})==2
    assert {s['frozen_source_identity'] for s in sessions}=={identity}
    pair=load(core/'model/pair.json')
    assert pair['job_id']==job and pair['context']==32704 and pair['generated_tokens']==64
    assert pair['protocol']=='native_model_KV_long_context_functional_v2'
    assert [pair['roles'][role]['gpu_uuid'] for role in ('producer','consumer')]==[s['gpu_uuid'] for s in sessions]
    return outcome

def run_stage(kind,root,core,guards,cutoff):
    needed={'functional':2400,'connector':1800,'physical':1860}[kind]
    assert cutoff-time.time()>=needed,'complete '+kind+' scope no longer fits'
    command=list(map(str,stage_command(kind,root,core)))
    receipt=root/'results'/(kind+'_controller.json')
    state=dict(kind=kind,status='starting',command=command,started_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    write(receipt,state)
    with (root/'logs'/(kind+'.log')).open('x') as log:
        process=subprocess.Popen(command,cwd=REPO,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        state.update(status='running',pid=process.pid);write(receipt,state)
        try:
            while process.poll() is None:
                assert not any(g.blocked for g in guards),'thermal monitor blocked; preserve partials'
                assert time.time()<cutoff,'protected closeout deadline reached'
                time.sleep(1)
            state.update(status='controller_returned',exit_code=process.returncode)
            assert process.returncode==0,'controller failed; retain first failure without retry'
        finally:
            if process.poll() is None:
                for guard in guards:guard.stop_numerical()
                if os.getpgid(process.pid)==process.pid:os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    if process.poll() is None and os.getpgid(process.pid)==process.pid:os.killpg(process.pid,signal.SIGKILL)
                    process.wait(timeout=10)
            state.update(exit_code=process.returncode,finished_utc=dt.datetime.now(dt.timezone.utc).isoformat())
            write(receipt,state)
    return state

def prepare_physical(root,core,job,identity,uuids):
    from startup_barrier import stopped_records
    from h200_process_group import members
    stopped_records(core,job,identity,members)
    target=root/'connector_semantic'
    if target.exists():stopped_records(target,job,identity,members)
    assert_publishers_stopped([core,target] if target.exists() else [core])
    case=root/'post_connector_prefill/c16384_chunk1024'
    for folder in ('environment','results','logs','analysis','configs','runs','profiles'):
        (case/folder).mkdir(parents=True,exist_ok=False)
    session=load(core/'gpu1/session.json')
    session.update(workspace=f'/tmp/h200_post_connector_{os.getuid()}_{job}',
        protocol='post_connector_serialized_prefill_v1',preceding_connector_parent=str(root),
        preceding_functional_root=str(core),preceding_pair_uuids=uuids)
    Path(session['workspace']).mkdir(exist_ok=False)
    write(case/'session.json',session)
    subprocess.run([sys.executable,REPO/'scripts/freeze_shoreline.py','--session',case/'session.json','--activate'],check=True,timeout=180)
    assert load(case/'session.json')['frozen_source_identity']==identity
    (case/'analysis/report.md').write_text('# Fresh16Kwhole/chunk1024after paired connector stages\n\n'
        'Distinct new cohort; no R41arm reuse or pooling. Fresh full64dualHF and post-pair stopped-group barrier precede three physical acquisitions per arm if time/gates pass. Explicit local monitor storage; no clean latency, achieved bandwidth, serving or energy inference.\n')
    return case

def main(args):
    declaration=load(HERE/'results/activation.json');actual=numerical_files()
    assert actual==declaration['numerical_files']
    identity=hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()
    assert identity==declaration['numerical_identity']
    for name,digest in declaration['orchestration_files'].items():assert sha(HERE/name)==digest
    assert args.preceding_job=='16807382'
    assert args.preceding_job in load(REPO/'h200/20261127_resident_preparation/results/campaign_progress.json')['closed_job_ids']
    job=os.environ['SLURM_JOB_ID'];host=socket.gethostname()
    raw=subprocess.check_output(['timeout','25s','scontrol','show','job','-o',job],text=True)
    fields=dict(v.split('=',1) for v in raw.split() if '=' in v)
    cutoff=allocation_gate(fields,job,host,os.getuid(),time.time())
    visibility=load(os.environ['H200_VISIBILITY_MANIFEST'])
    assert visibility['slurm_job_id']==job and visibility['hostname']==host
    assert visibility['selected_cuda_visible_devices']==os.environ['CUDA_VISIBLE_DEVICES']
    uuids=visibility['gpu_uuids'];assert len(set(uuids))==2
    from h200_locality_bootstrap import active_receipt
    locality=active_receipt();assert locality is not None
    stamp=f'{dt.datetime.now():%Y%m%d}'
    root=REPO/'h200'/f'{stamp}_job{job}_connector32K'
    for folder in ('environment','results','logs','analysis'):(root/folder).mkdir(parents=True,exist_ok=False)
    core=root/f'{stamp}_job{job}_native_functional_c32704'
    write(root/'environment/admission.json',dict(job_id=job,slurm=raw,cutoff_unix_s=cutoff,
        numerical_source_identity=identity,orchestration_files=declaration['orchestration_files'],
        allocated_visibility=visibility,uuid_roles=dict(producer=uuids[0],consumer=uuids[1]),
        monitor_spool_protocol='node_local_jsonl_v1',context=32704,generated_tokens=64))
    write(root/'environment/gpu_inventory.json',dict(output=subprocess.check_output(
        ['nvidia-smi','-i',','.join(uuids),'--query-gpu=uuid,name,memory.total,memory.free,clocks.sm,clocks.mem,power.limit','--format=csv'],text=True,timeout=25)))
    (root/'analysis/report.md').write_text('#32Kreal-KV producer/connector diagnostic\n\n'
        'Fresh current-pair component, graph full64dual-HF and real-model metadata/payload controls precede selected metadata-request NSYS/module attribution. Explicit node-local monitor sampling must pass unchanged shutdown/isolation and closed-file checksum gates. No unchanged model priming retry, ordinary producer timing, full-versus-restricted comparison, clean goodput or primary energy claim. Graph-bypassed and unmatched activity remain unattributed.\n')
    guards=[];safe=False;outcome=dict(status='preparing',performance_qualified=False,serving_qualified=False)
    def interrupted(number,frame):raise SystemExit(128+number)
    signal.signal(signal.SIGTERM,interrupted)
    try:
        publish(root,'H20032Kconnector: publish actual pair and explicit instrumented scope')
        for i,uuid in enumerate(uuids):
            g=Guard(dict(gpu_uuid=uuid,slurm_job_id=job),root/'environment'/('thermal_gpu'+str(i)))
            g.case=root;guards.append(g);g.start()
        run_stage('functional',root,core,guards,cutoff)
        functional_gate(core,job,identity)
        outcome.update(functional_root=str(core),functional_prerequisites_passed=True)
        try:
            run_stage('connector',root,core,guards,cutoff)
            outcome['connector_outcome']=load(root/'connector_semantic/results/worker_outcome.json')
        except Exception as error:
            outcome['connector_error']=repr(error)
            limitation(root,'connector32K_capture_partial',repr(error),'results/connector_controller.json; connector_semantic/results',
                'Fresh strict realKV controls passed; retain capture failure without retry',
                'Inspect exact capture gate; eligible independent physical follow-up requires all preceding groups/publishers stopped and full time bound')
        if cutoff-time.time()>=2100 and not any(g.blocked for g in guards):
            case=prepare_physical(root,core,job,identity,uuids)
            run_stage('physical',root,core,guards,cutoff)
            outcome['physical_followup']=load(case/'results/worker_outcome.json')
        else:
            outcome['physical_followup']=dict(status='deferred_complete_case_budget_or_thermal_gate',required_available_s=2100)
        outcome.update(status='paired_diagnostic_and_followup_finished_pending_independent_terminal_review')
        safe=True
    except BaseException as error:
        outcome.update(status='failed_or_partial',error=repr(error))
        limitation(root,'connector32K_parent',repr(error),'results/worker_outcome.json; logs',
            'Fresh strict reference/pair/source/thermal and explicit local monitor mode; complete bounded stages; no automatic retry',
            'Verify terminal state, stopped writers and strict source/archive preservation before distinct successor. Retain graph/eager/clock limitations separately.')
        raise
    finally:
        for guard in guards:guard.close()
        outcome.update(safe_to_archive=safe,thermal_qualification=[dict(gpu_uuid=g.session['gpu_uuid'],passed=g.blocked is None,blocked=g.blocked) for g in guards])
        write(root/'results/worker_outcome.json',outcome);write(root/'STATUS.json',outcome)
        publish(root,'H20032Kconnector: publish actual diagnostic outcome; qualification separate')
        if safe:
            assert_publishers_stopped([root])
            from h200_sealed_handoff import archive_and_handoff
            archive_and_handoff(root,max_source_bytes=3*1024**3,timeout_s=900)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--preceding-job',required=True)
    main(p.parse_args())
