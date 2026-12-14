"""Prospective owned pilot for clean eager worker host-call calibration.

No Slurm submission and no quantitative/serving admission. Canonical controller
bytes must equal the registered frozen copies; GPU actors run from those copies.
Requires fresh same-allocation closed functional proofs, idle UUIDs and budget.
"""
import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback

SOURCE_AT_IMPORT=Path(__file__).read_bytes()
ENTRY='h200_eager_worker_host_role.py'
LABEL='matched_eager_worker_host'
PROTOCOL='matched_eager_worker_host_timing_v1'
REQUIRED=('h200_eager_worker_host_campaign.py',ENTRY,'worker_host_clock.py','closed_finite_proof.py',
    'h200_actor_completion.py','h200_session.py','h200_native_functional_campaign.py',
    'h200_native_transport_pair.py','h200_native_model_followup.py','h200_process_group.py','checkpoint_h200.py')


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)


def phases(question):
    if question=='decoder_full_vs_restricted':return [('green132','native'),('green112','native')]
    assert question=='producer_connector_penalty'
    return [('stock','stock_before'),('stock','native'),('stock','stock_after')]


def source_admission(script,repository,sessions,proofs):
    """Reject unregistered/new actor code and source epochs before GPU imports."""
    repository=Path(repository).resolve();script=Path(script).resolve()
    assert (repository/'.git').is_dir() and script==repository/'scripts/h200_eager_worker_host_campaign.py'
    assert set(sessions)=={'producer','consumer'} and proofs
    first=next(iter(proofs.values()));files=first['numerical_files']
    assert all(p['status']=='closed_finite_functional_launch_prerequisites_observed' for p in proofs.values())
    assert all(p['validator_sha256']==files['scripts/closed_finite_proof.py'] for p in proofs.values())
    assert all(p['semantic_qualification_performed'] is False and p['clean_timing_qualified'] is False and p['serving_qualified'] is False for p in proofs.values())
    identity=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    assert identity==first['numerical_identity']
    assert all(p['numerical_files']==files and p['numerical_identity']==identity for p in proofs.values())
    assert all('scripts/'+name in files for name in REQUIRED), 'unregistered clean controller/actor dependency'
    assert hashlib.sha256(SOURCE_AT_IMPORT).hexdigest()==files['scripts/'+script.name]
    assert all(sha(repository/name)==digest for name,digest in files.items()), 'canonical numerical source changed'
    for session in sessions.values():
        assert session['frozen_source_identity']==identity
        frozen=Path(session['frozen_source_root'])
        assert frozen.is_absolute() and not frozen.is_symlink()
        assert all(sha(frozen/name)==digest for name,digest in files.items()), 'frozen numerical source changed'
    return dict(numerical_identity=identity,numerical_files=files,
        controller_sha256=hashlib.sha256(SOURCE_AT_IMPORT).hexdigest(),canonical_matches_frozen=True)


def pilot_timeout(proof):
    """Lifecycle budget only: old intrusive samples never become timing data."""
    observed=[load(p['process'])['elapsed_s'] for p in proof['role_proofs'].values()]
    assert len(observed)==2 and all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in observed)
    limit=max(300,math.ceil(1.5*max(observed)+120))
    assert limit<=660,'functional lifecycle does not fit the bounded pilot; use another eligible case'
    return limit


def live_allocation(sessions,currents):
    from h200_native_transport_pair import validate_sources
    job=os.environ['SLURM_JOB_ID'];raw=subprocess.check_output(['scontrol','show','job','-o',job],text=True,timeout=25)
    validate_sources(list(sessions.values()),currents,job,socket.gethostname(),os.getuid(),raw)
    fields=dict(v.split('=',1) for v in raw.split() if '=' in v)
    zone=dt.datetime.fromisoformat(sessions['producer']['allocation_end']).tzinfo
    assert zone is not None
    end=dt.datetime.fromisoformat(fields['EndTime'])
    if end.tzinfo is None:end=end.replace(tzinfo=zone)
    cutoff=min(end.timestamp()-1200,*(dt.datetime.fromisoformat(s['launch_cutoff']).timestamp() for s in sessions.values()))
    visibility=load(os.environ['H200_VISIBILITY_MANIFEST'])
    uuids=[s['gpu_uuid'] for s in sessions.values()]
    assert visibility['slurm_job_id']==job and visibility['hostname']==socket.gethostname()
    assert visibility['gpu_uuids']==uuids
    return dict(job_id=job,hostname=socket.gethostname(),state='RUNNING',
        effective_launch_cutoff_unix_s=cutoff,scheduler_end_unix_s=end.timestamp(),slurm=raw,
        visibility_sha256=sha(os.environ['H200_VISIBILITY_MANIFEST']))


def idle_pair(sessions):
    import pynvml as nv
    nv.nvmlInit()
    try:
        for session in sessions.values():
            handle=nv.nvmlDeviceGetHandleByUUID(session['gpu_uuid'])
            assert not nv.nvmlDeviceGetComputeRunningProcesses(handle), 'owned UUID is occupied'
    finally:nv.nvmlShutdown()


def completion_command(base,role,pair_path,timeout):
    from h200_native_functional_campaign import supervised_command
    session=load(Path(base)/'session.json')
    command,env=supervised_command(Path(base),LABEL,ENTRY,[
        '--pair-config',pair_path,'--role',role,'--gpu-uuid',session['gpu_uuid'],
        '--output',Path(base)/'runs/timing'],timeout)
    split=command.index('--')
    assert '--host-timing-completion' not in command[:split]
    return command[:split]+['--host-timing-completion']+command[split:],env


def wait_roles(processes,deadline,stop):
    """First failed supervisor stops its waiting peer; no process-name killing."""
    try:
        while any(p.poll() is None for p,base in processes):
            assert all(p.poll() in (None,0) for p,base in processes),'clean role failed; stop waiting peer'
            assert time.time()<deadline,'clean paired supervisor deadline'
            time.sleep(.05)
        assert all(p.returncode==0 for p,base in processes),'clean role failed'
    finally:
        for process,base in processes:stop(process,base)


def closed_role(base,session,proof,role,pair_path):
    from h200_actor_completion import verify as verify_completion
    process_path=base/'results/processes'/(LABEL+'.json');process=load(process_path)
    assert process['label']==LABEL and process['status']=='complete' and process['exit_code']==0
    assert not process['monitor']['failure']
    assert process['source_freeze_identity']==session['frozen_source_identity']==proof['numerical_identity']
    scripts={Path(name).name:digest for name,digest in proof['numerical_files'].items() if Path(name).parent==Path('scripts') and Path(name).suffix=='.py'}
    assert process['script_sha256']==scripts
    assert process['actual_loaded_supervisor_source_sha256']==scripts['h200_session.py']
    for name,digest in scripts.items():assert sha(base/'environment/source_snapshots'/(digest+'.py'))==digest
    monitor=process['monitor'];publication=monitor['publication'];path=Path(monitor['source'])
    assert path==base/'results/monitors'/(LABEL+'.jsonl')
    assert publication['protocol']=='node_local_jsonl_v1' and session['monitor_spool_protocol']=='node_local_jsonl_v1'
    assert Path(publication['local_source']).is_relative_to(Path(session['workspace'])/'monitor_spool')
    assert publication['status']=='closed_writer_bytes_verified' and publication['writer_stopped_before_copy'] is True
    assert path.stat().st_size==publication['bytes']>0 and sha(path)==publication['sha256']
    samples=[json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    assert samples and all(s['gpu_uuid']==session['gpu_uuid'] for s in samples)
    verify_completion(process,samples,session)
    run_path=base/'runs/timing/run.json';run=load(run_path)
    assert run['role']==role and run['gpu_uuid']==session['gpu_uuid'] and run['pair_sha256']==sha(pair_path)
    assert run['actual_loaded_actor_sha256']==scripts[ENTRY]
    idle=load(base/'results/idle_checks'/(LABEL+'.json'))
    assert idle['passed'] is True and idle['required_idle_s']>=10
    return dict(role=role,base=str(base),run=str(run_path),run_sha256=sha(run_path),
        process=str(process_path),process_sha256=sha(process_path),monitor=str(path),monitor_sha256=sha(path),
        closed_lifecycle_checked=True,clean_timing_qualified=False,serving_qualified=False)


def capture_phase(repository,root,pair,sessions,proof,condition,timeout,cutoff):
    from h200_native_transport_pair import stop_owned_role
    phase_root=root/condition;phase_root.mkdir()
    for name in ('results','logs','analysis','shared'):(phase_root/name).mkdir()
    pair=dict(pair,shared_directory=str(phase_root/'shared'),deadline_unix_s=min(cutoff,time.time()+timeout))
    path=phase_root/'pair.json';write(path,pair)
    active_roles=('producer','consumer') if condition=='native' else ('stock',)
    processes=[];bases={};role_sessions={}
    from h200_native_functional_campaign import copy_role,initialize_base_process_record
    from h200_native_model_followup import copy_runtime_cache
    try:
        for role in active_roles:
            source='producer' if role=='stock' else role
            base=phase_root/role;copy_role(Path(sessions[source]['_base']),base)
            session=load(base/'session.json');session.pop('_base',None)
            workspace=Path(tempfile.mkdtemp(prefix='h200_clean_'+pair['job_id']+'_'+role+'_'))
            cache=copy_runtime_cache(Path(session['workspace']),workspace)
            session.update(workspace=str(workspace),allocated_GPU_UUIDs=proof['allocated_GPU_UUIDs'])
            write(base/'session.json',session);write(base/'environment/cache_copy.json',cache)
            initialize_base_process_record(base);bases[role]=base;role_sessions[role]=session
        with contextlib.ExitStack() as stack:
            for role in active_roles:
                command,env=completion_command(bases[role],role,path,timeout)
                log=stack.enter_context((phase_root/'logs'/(role+'_supervisor.log')).open('x'))
                process=subprocess.Popen(command,cwd=repository,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                processes.append((process,bases[role]))
            wait_roles(processes,min(cutoff,pair['deadline_unix_s']+45),stop_owned_role)
        records=[closed_role(bases[role],role_sessions[role],proof,role,path) for role in active_roles]
        write(phase_root/'results/closed_roles.json',dict(status='closed_lifecycles_pending_independent_review',records=records,
            clean_timing_qualified=False,serving_qualified=False))
        return records
    finally:
        for process,base in processes:stop_owned_role(process,base)


def checkpoint(repository,root,tag):
    from h200_process_group import members,stop
    command=[sys.executable,'-B',str(repository/'scripts/checkpoint_h200.py'),'--root',str(root),
        '--message','H200 clean eager pilot: '+tag,'--push']
    publication=root.parent/(root.name+'_publication')
    for name in ('results','logs'):(publication/name).mkdir(parents=True,exist_ok=True)
    receipt=publication/'results'/('publication_'+tag+'.json');assert not receipt.exists()
    state=dict(status='starting',command=command,timeout_s=600);write(receipt,state)
    process=None
    try:
        with (publication/'logs'/('publication_'+tag+'.log')).open('x') as stream:
            process=subprocess.Popen(command,cwd=repository,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            state.update(pid=process.pid);write(receipt,state)
            assert process.wait(timeout=600)==0,'checkpoint failed; preserve local evidence'
            assert not members(process.pid), 'checkpoint launcher exited with live writers'
        state.update(status='completed',returncode=0)
    except BaseException as error:
        state.update(status='partial_or_failed',error=repr(error));raise
    finally:
        if process is not None:state['cleanup']=stop(process,grace_s=5,kill_grace_s=5)
        # Log and receipt stay outside the entire checkpoint input root.
        # Parent closeout must preserve this sibling publication root too.
        write(receipt,state)


def limitation(repository,root,error):
    detail=dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),case='clean_eager_pilot',error=repr(error),
        evidence=str(root/'results/worker_outcome.json'),conclusion_limit='No clean timing/placement/serving admission; preserve partial arms.',
        tried='Source-bound pilot, same-allocation functional references, owned idle pair, positive completion and bounded peer cleanup.',
        resume='Inspect first failing stage, preserve every row and qualify a bounded repair before another identified cohort.')
    write(root/'results/limitation.json',detail)
    with (root/'analysis/report.md').open('a') as stream:stream.write('\nLimitation: '+json.dumps(detail)+'\n')
    with (repository/'.git/h200_limitations.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with (repository/'docs/h200_measurement_limitations_20261125.md').open('a') as stream:
            stream.write('\nClean eager pilot limitation: '+json.dumps(detail)+'\n')


def main(args):
    repository=args.repository.resolve();root=args.root.resolve()
    assert root.is_relative_to(repository/'h200') and not root.exists()
    planned=phases(args.question)
    proof_paths=dict(item.split('=',1) for item in args.proof)
    assert len(proof_paths)==len(args.proof) and set(proof_paths)=={arm for arm,condition in planned}
    proofs={arm:load(path) for arm,path in proof_paths.items()}
    proof_digests={arm:sha(path) for arm,path in proof_paths.items()}
    source_paths=dict(item.split('=',1) for item in args.source_session)
    assert len(source_paths)==len(args.source_session)==2 and set(source_paths)=={'producer','consumer'}
    sessions={role:dict(load(source_paths[role]),_base=str(Path(source_paths[role]).parent)) for role in ('producer','consumer')}
    admitted=source_admission(__file__,repository,sessions,proofs)
    frozen=Path(sessions['producer']['frozen_source_root'])/'scripts';sys.path.insert(0,str(frozen))
    from closed_finite_proof import bind_for_actor
    from h200_eager_worker_host_role import bind_documents
    from h200_native_transport_pair import choose_ports
    current=[load(Path(s['_base'])/'results/current_process.json') for s in sessions.values()]
    allocation=live_allocation(sessions,current);cutoff=allocation['effective_launch_cutoff_unix_s']
    bounds={arm:pilot_timeout(proof) for arm,proof in proofs.items()}
    required=sum(bounds[arm]+75+600 for arm,condition in planned)
    assert cutoff-time.time()>=required,'whole bounded pilot plus per-arm publication does not fit'
    first=next(iter(proofs.values()));uuids=[s['gpu_uuid'] for s in sessions.values()]
    assert len(set(uuids))==2
    for arm,proof in proofs.items():
        assert proof['arm']==arm and proof['allocated_GPU_UUIDs']==uuids
        assert [(r['prompt_token_ids'],r['expected_output_ids']) for r in proof['requests']]==[(r['prompt_token_ids'],r['expected_output_ids']) for r in first['requests']]
        assert proof['references']==first['references']
        assert proof['engine_settings']==first['engine_settings'] and proof['effective_native_transport']==first['effective_native_transport']
    for signum in (signal.SIGTERM,signal.SIGINT):signal.signal(signum,lambda n,f:(_ for _ in ()).throw(SystemExit(128+n)))
    with contextlib.ExitStack() as locks:
        for session in sessions.values():
            handle=locks.enter_context((Path(session['workspace'])/'producer.lock').open('a'));fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        idle_pair(sessions)
        root.mkdir()
        for name in ('environment','results','logs','analysis'):(root/name).mkdir()
        write(root/'environment/admission.json',dict(source=admitted,allocation=allocation,required_s=required,bounds=bounds,
            proof_sha256={arm:sha(path) for arm,path in proof_paths.items()},source_sessions=source_paths))
        (root/'environment/controller_source.py').write_bytes(SOURCE_AT_IMPORT)
        (root/'analysis/report.md').write_text('# Clean eager worker host-call pilot\n\nPilot only:3warmup/3timed per document,2documents,1acquisition. Every completed arm is checkpointed before the next. Host engine-call intervals, first consumer handoff and62later calls remain separate; no GPU-event latency, loaded TTFT/goodput, physical traffic or energy admission. Fresh3acquisition/10timed comparison and independent clock/isolation/placement review remain required.\n')
        outcome=dict(status='running_pilot',question=args.question,mode='pilot',planned=planned,captures=[],
            clean_timing_qualified=False,serving_qualified=False,primary_J_per_token=None)
        write(root/'results/worker_outcome.json',outcome)
        manifest=dict(protocol=PROTOCOL,mode='pilot',cases=[dict(index=i,arm=a,condition=c,status='pending') for i,(a,c) in enumerate(planned)])
        write(root/'case_manifest.json',manifest)
        publishing=False
        try:
            for index,(arm,condition) in enumerate(planned):
                phase_name=f'p{index}_{condition}_{arm}';proof=proofs[arm]
                assert sha(proof_paths[arm])==proof_digests[arm], 'functional proof changed after admission'
                manifest['cases'][index].update(status='running',phase=phase_name)
                write(root/'case_manifest.json',manifest)
                outcome['active_phase']=phase_name;write(root/'results/worker_outcome.json',outcome)
                allocation=live_allocation(sessions,current);cutoff=allocation['effective_launch_cutoff_unix_s']
                remaining=sum(bounds[a]+75+600 for a,c in planned[index:])
                assert cutoff-time.time()>=remaining,'remaining complete pilot budget no longer fits'
                idle_pair(sessions)
                documents=[dict(document_index=i,reference_run=r['source'],reference_run_sha256=r['source_sha256'],strict_HF_reference=r['HF_reference'],strict_HF_reference_sha256=r['HF_reference_sha256']) for i,r in enumerate(proof['references'])]
                pair=dict(protocol=PROTOCOL,synthetic_payload=False,job_id=allocation['job_id'],hostname=allocation['hostname'],host='127.0.0.1',
                    consumer_control=arm,context=4096,generated_tokens=64,mode='pilot',warmup_trials=3,timed_trials=3,acquisition=0,
                    request_prefix='h200_clean_'+allocation['job_id']+'_'+str(time.time_ns()),documents=documents,
                    functional_proof=str(Path(proof_paths[arm]).resolve()),functional_proof_sha256=sha(proof_paths[arm]),
                    roles={r:dict(gpu_uuid=sessions[r]['gpu_uuid'],port=p) for r,p in zip(('producer','consumer'),choose_ports())},
                    deadline_unix_s=min(cutoff,time.time()+bounds[arm]))
                for role,session in sessions.items():
                    bound_session=dict(session,allocated_GPU_UUIDs=uuids)
                    bind_documents(proof,pair,bound_session,role,allocation,time.time())
                phase_root=root/phase_name;phase_root.mkdir()
                records=capture_phase(repository,phase_root,pair,sessions,proof,condition,bounds[arm],cutoff)
                assert sha(proof_paths[arm])==proof_digests[arm], 'functional proof changed during pilot'
                outcome['captures'].append(dict(arm=arm,condition=condition,phase=str(phase_root),records=records))
                outcome['active_phase']=None
                manifest['cases'][index]['status']='closed_lifecycles_pending_independent_review'
                write(root/'case_manifest.json',manifest)
                if index==len(planned)-1:outcome['status']='pilot_captured_pending_independent_review'
                outcome['next_required']='Independent source/closed monitor/placement/clock/isolation review; pilot runtime budgets only, then fresh3acquisitions/10timed per document/control. Separate serving goodput remains pending.'
                write(root/'results/worker_outcome.json',outcome)
                with (root/'analysis/report.md').open('a') as stream:stream.write('\nCompleted '+phase_name+' lifecycle; independent measurement review pending.\n')
                publishing=True;checkpoint(repository,root,phase_name);publishing=False
        except BaseException as error:
            outcome.update(status='partial_or_failed_pilot',error=repr(error),traceback=traceback.format_exc())
            for case in manifest['cases']:
                if case['status']=='running':case.update(status='partial_or_failed',error=repr(error))
            write(root/'case_manifest.json',manifest)
            write(root/'results/worker_outcome.json',outcome);limitation(repository,root,error)
            if not publishing:checkpoint(repository,root,'failure')
            raise
    return outcome

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--question',choices=('decoder_full_vs_restricted','producer_connector_penalty'),required=True)
    parser.add_argument('--proof',action='append',required=True,help='arm=closed functional proof JSON')
    parser.add_argument('--source-session',action='append',required=True,help='producer=path or consumer=path')
    main(parser.parse_args())
