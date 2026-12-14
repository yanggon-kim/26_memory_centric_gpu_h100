"""Inactive owner bridge: closed placement -> bounded pilot -> fixed cohort.

No submission. Every GPU launch requires registered canonical/frozen source,
fresh allocation/idle/time checks and thermal guards on the owned UUID pair.
Parent roots remain sealed; all driver/inspection outputs use new siblings.
"""
import contextlib
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback

ENTRY='h200_eager_worker_host_role.py'
PILOT='h200_eager_worker_host_campaign.py'
READER='h200_review_eager_worker_host.py'
QUANT='h200_eager_worker_host_quant.py'
QUANT_READER='h200_review_eager_worker_quant.py'
PLACEMENT='h200_closed_worker_admission.py'


def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)
def module(p):
    spec=importlib.util.spec_from_file_location('owner_bridge_'+sha(p),p)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def live_end(job,hostname,uid):
    raw=subprocess.check_output(['timeout','25s','scontrol','show','job','-o',job],text=True)
    fields=dict(v.split('=',1) for v in raw.split() if '=' in v)
    assert fields['JobId']==job and fields['JobState']=='RUNNING'
    assert fields['UserId'].endswith('('+str(uid)+')') and fields['NodeList']==hostname.split('.')[0]
    tres=dict(v.split('=',1) for v in fields['AllocTRES'].split(',') if '=' in v)
    assert int(tres['gres/gpu'])==int(tres['gres/gpu:h200'])==2
    return dt.datetime.fromisoformat(fields['EndTime']).timestamp(),raw


def owned_candidate(pid,session,base,job,identity):
    """Positive actor/supervisor job/session/source/UID/group identity only."""
    assert type(pid) is int and pid>1
    proc=Path('/proc')/str(pid)
    fields=(proc/'stat').read_text().rsplit(')',1)[1].split()
    if fields[0] in ('Z','X'):return None
    assert proc.stat().st_uid==os.getuid() and os.getpgid(pid)==pid
    args=[a.decode(errors='replace') for a in (proc/'cmdline').read_bytes().split(b'\0') if a]
    env=dict(p.decode(errors='replace').split('=',1) for p in (proc/'environ').read_bytes().split(b'\0') if b'=' in p)
    assert env.get('SLURM_JOB_ID')==job and env.get('H200_SESSION_CONFIG')==str(base/'session.json')
    assert session['slurm_job_id']==job and session['frozen_source_identity']==identity
    scripts=Path(session['frozen_source_root'])/'scripts'
    assert len(args)>=2 and Path(args[0]).resolve()==Path(session['python']).resolve()
    entry=Path(args[1]);assert entry in (scripts/ENTRY,scripts/'h200_session.py')
    if entry.name==ENTRY:
        assert args.count('--gpu-uuid')==1 and args[args.index('--gpu-uuid')+1]==session['gpu_uuid']
        assert args.count('--output')==1 and args[args.index('--output')+1]==str(base/'runs/timing')
    else:
        assert args.count('--root')==1 and args[args.index('--root')+1]==str(base)
    return dict(pid=pid,start_ticks=int(fields[19]),entry=str(entry))


def stop_case_roles(root,job,identity):
    """Cleanup leftover owned role groups; stale/unrelated PIDs are not killed."""
    root=Path(root);candidates={};skipped=[];signalled=[]
    if not root.exists():return dict(cleanup_complete=True,signalled=[],remaining=[],skipped=[])
    for session_path in root.rglob('session.json'):
        base=session_path.parent;session=load(session_path)
        paths=list((base/'results/processes').glob('matched_eager_worker_host.json'))
        current=base/'results/current_process.json'
        if current.exists():paths.append(current)
        for path in paths:
            value=load(path);pid=value.get('pid')
            if type(pid) is not int or pid<=1:continue
            try:
                candidate=owned_candidate(pid,session,base,job,identity)
                if candidate:
                    candidates[pid]=(candidate,session,base)
                    fields=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
                    parent=int(fields[1])
                    try:
                        ancestor=owned_candidate(parent,session,base,job,identity)
                        if ancestor:candidates[parent]=(ancestor,session,base)
                    except (AssertionError,FileNotFoundError,ProcessLookupError,PermissionError):pass
            except (FileNotFoundError,ProcessLookupError):pass
            except (AssertionError,PermissionError):skipped.append(pid)
    def alive():
        found=[]
        for pid,(original,session,base) in candidates.items():
            try:
                # Arguments/environment were positively verified before any
                # signal. /proc/environ can become unreadable during exit;
                # liveness now follows the same PID/start identity and group.
                fields=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
                if fields[0] in ('Z','X'):continue
                assert int(fields[19])==original['start_ticks'], 'owned PID was recycled'
                assert int(fields[2])==pid and os.getpgid(pid)==pid, 'owned process changed group'
                found.append(pid)
            except (FileNotFoundError,ProcessLookupError):pass
        return found
    for number,budget in ((signal.SIGTERM,10),(signal.SIGKILL,5)):
        for pid in alive():
            try:os.killpg(pid,number);signalled.append(dict(pid=pid,signal=int(number)))
            except ProcessLookupError:pass
        until=time.monotonic()+budget
        while alive() and time.monotonic()<until:time.sleep(.05)
        if not alive():break
    remaining=alive();assert not remaining,'owned role groups remain live; do not seal'
    return dict(cleanup_complete=True,signalled=signalled,remaining=remaining,skipped=sorted(set(skipped)),scope='Only positively matched owned role groups. Unverified/stale PIDs remain untouched; fresh NVML idle checks still gate all later launches.')


def run_command(repository,coordinator,label,command,deadline,*,case=None,identity=None,thermal=None,sessions=None):
    """Bound driver and any separate role sessions before closing its receipt."""
    from h200_process_group import stop
    receipt=coordinator/'results'/(label+'_process.json');assert not receipt.exists()
    limit=min(600 if case is None else 12*3600,max(0,int(deadline-time.time())))
    assert limit>0,'no protected driver window remains'
    state=dict(status='starting',command=list(map(str,command)),timeout_s=limit,case=str(case) if case else None)
    write(receipt,state);process=None;guards=[];failure=None
    try:
        if thermal is not None:
            assert sessions is not None and case is not None
            for i,session in enumerate(sessions):
                guard=thermal.Guard(session,coordinator/'thermal'/(label+'_gpu'+str(i)));guards.append(guard)
                guard.case=case;guard.start()
        with (coordinator/'logs'/(label+'.log')).open('x') as stream:
            process=subprocess.Popen(state['command'],cwd=repository,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            state.update(pid=process.pid);write(receipt,state)
            assert process.wait(timeout=limit)==0,'owned '+label+' returned nonzero'
        assert all(guard.blocked is None for guard in guards),'thermal monitor rejected owned case'
        state.update(status='completed',returncode=0)
    except BaseException as error:
        failure=error;state.update(status='partial_or_failed',error=repr(error),traceback=traceback.format_exc());raise
    finally:
        try:
            if process is not None:
                if process.poll() is None:
                    os.killpg(process.pid,signal.SIGTERM)
                    try:process.wait(timeout=75)
                    except subprocess.TimeoutExpired:pass
                state['driver_cleanup']=stop(process,grace_s=5,kill_grace_s=5)
            if case is not None:state['role_cleanup']=stop_case_roles(case,os.environ['SLURM_JOB_ID'],identity)
            if state['status']=='completed':
                assert not state.get('driver_cleanup',{}).get('initial_live_pids'), 'driver returned with live owned writers'
                assert not state.get('role_cleanup',{}).get('signalled'), 'driver returned with live owned roles'
        except BaseException as cleanup_error:
            state.update(status='cleanup_failed',cleanup_error=repr(cleanup_error),cleanup_traceback=traceback.format_exc())
            raise
        finally:
            closes=[]
            for guard in guards:
                try:guard.close();closes.append(dict(stopped=True,blocked=guard.blocked))
                except BaseException as error:closes.append(dict(stopped=False,error=repr(error)));state.update(status='cleanup_failed');failure=error
            state['thermal']=closes;state['finished_unix_s']=time.time();write(receipt,state)
            if any(not row['stopped'] for row in closes):raise RuntimeError('thermal writer still active; do not seal')


def placement_ready(reports,proofs,question,identity,job,hostname,uuids):
    expected={'green132','green112'} if question=='decoder_full_vs_restricted' else {'stock'}
    assert question in ('decoder_full_vs_restricted','producer_connector_penalty')
    assert set(reports)==set(proofs)==expected
    for arm,report in reports.items():
        assert report['protocol']=='owned_closed_eager_worker_observations_v1'
        proof=load(proofs[arm])
        assert report['source']['implementation_sha256']==proof['numerical_files']['scripts/'+PLACEMENT]
        assert all(report[k] is False for k in ('actual_decoder_kernel_restriction_qualified','trace_completeness_qualified','clean_timing_qualified','performance_qualified','serving_qualified'))
        assert report['status']=='closed_worker_joint_observations_passed' and report['bounded_clean_capture_observations_ready'] is True
        assert report['job_id']==job and report['hostname']==hostname and report['numerical_identity']==identity
        assert report['allocated_GPU_UUIDs']==uuids
        assert report['functional_proof_sha256']==sha(proofs[arm])
        assert report['archive']['every_member_verified'] is True and report['archive']['live_tree_matches_archive'] is True
        assert report['inputs_unchanged'] is True and report['terminal_accounting_performed'] is False
        assert all(row['joint_module_launch_and_context_checks_observed'] is True for row in report['observations'].values())
        assert all(sha(path)==digest for path,digest in report['input_sha256'].items()),'placement input changed'
    return True


def launch(repository,here,coordinator,parent,visibility,end,question,identity,files):
    """Called only by the future activated owner after functional root closure."""
    repository=Path(repository);here=Path(here);coordinator=Path(coordinator);parent=Path(parent)
    assert question in ('decoder_full_vs_restricted','producer_connector_penalty')
    job=os.environ['SLURM_JOB_ID'];hostname=socket.gethostname();uuids=visibility['gpu_uuids']
    assert visibility['slurm_job_id']==job and visibility['hostname']==hostname and len(set(uuids))==2
    for name in ('closed_finite_proof.py',PLACEMENT,PILOT,READER,QUANT,QUANT_READER):assert sha(repository/'scripts'/name)==files['scripts/'+name]
    pilot=module(repository/'scripts'/PILOT);builder=module(repository/'scripts/closed_finite_proof.py')
    arms=['green132','green112'] if question=='decoder_full_vs_restricted' else ['stock']
    outcome=dict(status='preparing_closed_admission',question=question,proofs={},placement={},pilot_root=None,quant_root=None,
        clean_timing_qualified=False,performance_qualified=False,serving_qualified=False,primary_J_per_token=None)
    path=coordinator/'results/clean_followup.json';assert not path.exists();write(path,outcome)
    primary=parent/('eager_worker_'+arms[0])/'pair'
    session_paths={role:primary/role/'session.json' for role in ('producer','consumer')}
    sessions={role:dict(load(p),_base=str(p.parent)) for role,p in session_paths.items()}
    proofs={};reports={}
    try:
        actual_end,raw=live_end(job,hostname,os.getuid());end=min(end,actual_end)
        for arm in arms:
            assert end-time.time()>1200+600,'closed admission does not fit protected time'
            proof=builder.review(parent/('eager_worker_'+arm),files,identity,job,uuids)
            proof_path=coordinator/'results'/('functional_'+arm+'.json');assert not proof_path.exists();write(proof_path,proof)
            proofs[arm]=proof_path;outcome['proofs'][arm]=str(proof_path)
            report_path=coordinator/'results'/('placement_'+arm+'.json')
            command=[sys.executable,'-B',repository/'scripts'/PLACEMENT,'--repository',repository,'--parent',parent,'--proof',proof_path,'--arm',arm]
            run_command(repository,coordinator,'placement_'+arm,command,min(end-1200,time.time()+600))
            # CLI stdout is JSON only. Keep the driver's log immutable and copy
            # its parsed result into a separate owner report before publication.
            report=load(coordinator/'logs'/('placement_'+arm+'.log'));write(report_path,report)
            reports[arm]=report;outcome['placement'][arm]=str(report_path);write(path,outcome)
        placement_ready(reports,proofs,question,identity,job,hostname,uuids)
        current=[load(p.parent/'results/current_process.json') for p in session_paths.values()]
        allocation=pilot.live_allocation(sessions,current);cutoff=min(end-1200,allocation['effective_launch_cutoff_unix_s'])
        bounds={arm:pilot.pilot_timeout(load(proofs[arm])) for arm in arms}
        required=sum(bounds[arm]+75+600 for arm,condition in pilot.phases(question))
        if cutoff-time.time()<required:
            outcome.update(status='deferred_pilot_budget',required_s=required,available_s=cutoff-time.time());write(path,outcome);return outcome
        pilot_root=parent.with_name(parent.name+'_clean_'+question+'_pilot');outcome['pilot_root']=str(pilot_root);write(path,outcome)
        arguments=['--repository',repository,'--question',question]
        for arm,p in proofs.items():arguments+=['--proof',arm+'='+str(p)]
        for role,p in session_paths.items():arguments+=['--source-session',role+'='+str(p)]
        thermal=module(here/'thermal_guard.py')
        assert ENTRY in thermal.ENTRIES,'thermal watcher does not recognize clean actor'
        run_command(repository,coordinator,'clean_pilot',[sys.executable,'-u',repository/'scripts'/PILOT,'--root',pilot_root,*arguments],cutoff,
            case=pilot_root,identity=identity,thermal=thermal,sessions=list(sessions.values()))
        pilot.idle_pair(sessions)
        reader=module(repository/'scripts'/READER);reviewed=reader.review(pilot_root)
        review_path=coordinator/'results/clean_pilot_review.json';write(review_path,reviewed)
        outcome.update(pilot_review=str(review_path),pilot_review_sha256=sha(review_path))
        if not reviewed['capture_complete_and_correct'] or not reviewed['clock_envelopes_passed'] or not reviewed['all_runtime_bounds_within_900s']:
            outcome.update(status='blocked_pilot_review',reason='Source/output/completeness/clock/runtime admission rejected; no unchanged quantitative retry');write(path,outcome)
            write(pilot_root/'results/owner_disposition.json',dict(status='blocked_pilot_review',reason=outcome['reason'],review=str(review_path),review_sha256=sha(review_path),performance_qualified=False))
            with (pilot_root/'analysis/report.md').open('a') as stream:stream.write('\nOwner review: '+outcome['reason']+'. Evidence: '+str(review_path)+'.\n')
            return outcome
        quant=module(repository/'scripts'/QUANT);estimate=quant.runtime_admission(reviewed,question,files,load(proofs[arms[0]]))
        placement_ready(reports,proofs,question,identity,job,hostname,uuids)
        actual_end,raw=live_end(job,hostname,os.getuid());end=min(end,actual_end)
        allocation=pilot.live_allocation(sessions,current);cutoff=min(end-1200,allocation['effective_launch_cutoff_unix_s'])
        if cutoff-time.time()<estimate['full_comparison_required_s']:
            outcome.update(status='deferred_fixed_cohort_budget',estimate=estimate,available_s=cutoff-time.time());write(path,outcome);return outcome
        quant_root=parent.with_name(parent.name+'_clean_'+question+'_fixed3x10');outcome['quant_root']=str(quant_root);write(path,outcome)
        run_command(repository,coordinator,'clean_quant',[sys.executable,'-u',repository/'scripts'/QUANT,'--root',quant_root,'--pilot-root',pilot_root,*arguments],cutoff,
            case=quant_root,identity=identity,thermal=thermal,sessions=list(sessions.values()))
        pilot.idle_pair(sessions)
        statistics=module(repository/'scripts'/QUANT_READER).review(quant_root)
        statistics_path=coordinator/'results/clean_fixed3x10_review.json';write(statistics_path,statistics)
        outcome.update(status='fixed_cohort_captured_final_admission_pending',quant_review=str(statistics_path),quant_review_sha256=sha(statistics_path))
        return outcome
    except BaseException as error:
        outcome.update(status='partial_or_failed_clean_followup',error=repr(error),traceback=traceback.format_exc());raise
    finally:
        outcome['next_required']='Terminal/private-source/archive/semantic/intrusion admission; retain every partial/rejected case. Continue eligible full-GPU cases when restricted/clock/time prerequisites do not pass.'
        outcome['publication_roots']=[str(Path(p).with_name(Path(p).name+'_publication')) for p in (outcome['pilot_root'],outcome['quant_root']) if p]
        write(path,outcome)
        if outcome['status'] in ('blocked_pilot_review','partial_or_failed_clean_followup'):
            from h200_priority_campaign import limitation
            limitation(coordinator,'clean_followup',outcome.get('reason',outcome.get('error')),'results/clean_followup.json',
                'Closed placement checks, registered source, live allocation/idle/thermal/time gates and bounded owned drivers; no pilot sample reuse or unchanged clock-failing retry',outcome['next_required'])
