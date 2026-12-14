"""Unsubmitted paired supervisor for the intrusive finite native pilot.

Uses the existing allocation/isolation supervisors. No Slurm submission,
reference generation, numerical performance admission or installed edits.
"""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import traceback
from h200_nsight_toolchain import resolve as nsight_binary


def ready_start(pair, digest, ready, job, hostname, monotonic_ns):
    assert pair['job_id']==job and pair['hostname']==hostname
    assert set(ready)=={'producer','consumer'}
    for role,value in ready.items():
        assert value['pair_sha256']==digest and value['job_id']==job
        assert value['gpu_uuid']==pair['roles'][role]['gpu_uuid']
    return dict(pair_sha256=digest,job_id=job,hostname=hostname,
                start_monotonic_ns=monotonic_ns+5_000_000_000)


"""Prospective finite-pair profiling helpers; inline before frozen promotion."""


def eager_profile_command(command, session, root):
    command = list(map(str, command))
    assert command.count('--') == 1
    split = command.index('--')
    child = command[split+1:]
    scripts = Path(session['frozen_source_root'])/'scripts'
    assert child[:2] == [str(session['python']), str(scripts/'native_finite_actor.py')]
    assert '--gpu' in command[:split] and '--finite-completion' not in command[:split]
    child[1] = str(scripts/'h200_eager_native_capture.py')
    profile = [nsight_binary(session), 'profile',
        '--sample=none', '--cpuctxsw=none', '--trace=cuda,nvtx', '--cuda-graph-trace=node',
        '--capture-range=cudaProfilerApi', '--capture-range-end=stop',
        '--output='+str(Path(root)/'profiles/eager_worker')]
    return command[:split]+['--finite-completion','--']+profile+child


def export_eager_trace(root, session, cutoff):
    import sqlite3
    from h200_priority_campaign import write, sha
    from h200_process_group import members, stop
    assert cutoff-time.time()>210, 'complete CPU export/cleanup bound does not fit'
    root = Path(root)
    report = root/'profiles/eager_worker.nsys-rep'
    database = root/'profiles/eager_worker.sqlite'
    assert report.is_file() and report.stat().st_size>0 and not database.exists()
    log = root/'logs/eager_worker_export.log'
    receipt = root/'results/eager_worker_export.json'
    assert not receipt.exists()
    report_sha = sha(report)
    command = [nsight_binary(session),'export','--type=sqlite',
        '--output='+str(database),str(report)]
    state = dict(status='starting',command=command,timeout_s=180,
        report=str(report),report_sha256=report_sha,actual_kernel_placement_qualified=False,
        clean_timing_qualified=False,serving_qualified=False)
    write(receipt,state)
    process = None
    try:
        with log.open('x') as stream:
            try:
                process = subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                state['pid'] = process.pid
                write(receipt,state)
                assert process.wait(timeout=180)==0, 'Nsight CPU export failed'
                assert not members(process.pid), 'export launcher exited with live descendants'
            finally:
                if process is not None:
                    state['cleanup'] = stop(process,grace_s=5,kill_grace_s=5)
        assert sha(report)==report_sha, 'closed Nsight report changed during export'
        assert database.is_file() and database.stat().st_size>0
        connection = sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)
        try:
            counts = {table:connection.execute('SELECT COUNT(*) FROM '+table).fetchone()[0]
                for table in ('CUPTI_ACTIVITY_KIND_KERNEL','NVTX_EVENTS')}
        finally:
            connection.close()
        assert all(value>0 for value in counts.values()), 'empty CUDA/NVTX capture'
        state.update(status='nonempty_export_external_kernel_review_pending',
            database=str(database),database_sha256=sha(database),table_counts=counts)
        return state
    except BaseException as error:
        state.update(status='partial_or_failed',error=repr(error))
        raise
    finally:
        if log.exists():state['log_sha256']=sha(log)
        if process is not None:state['returncode']=process.returncode
        write(receipt,state)


def run(root, pair, timeout, cutoff, *, profile_eager=False):
    # Promotion into a source snapshot is mandatory before real execution.
    from native_finite_actor import pair_frozen_guard
    from native_actor_inputs import validate
    from h200_native_functional_campaign import supervised_command
    from h200_native_transport_pair import stop_owned_role
    from h200_priority_campaign import load, write, sha
    root=Path(root)
    sessions={role:load(root/role/'session.json') for role in ('producer','consumer')}
    source_admission=pair_frozen_guard(__file__,sessions)
    write(root/'results/controller_source_admission.json',source_admission)
    assert sessions['producer']['frozen_source_identity']==sessions['consumer']['frozen_source_identity']
    assert sessions['producer']['python']==sessions['consumer']['python']
    assert type(profile_eager) is bool
    assert 0<timeout<=660 and cutoff-time.time()>timeout+(480 if profile_eager else 60)
    assert 0<pair['trace_timeout_s']<=300 and type(pair['payload_proof']) is bool
    inputs={role:validate(pair,session,role,session['gpu_uuid'],os.environ['SLURM_JOB_ID'],socket.gethostname())
            for role,session in sessions.items()}
    if profile_eager:
        from h200_eager_native_capture import scope, PROTOCOL
        assert pair.get('eager_worker_profile')==PROTOCOL
        assert pair.get('finite_completion_protocol')=='native_eager_finite_v1'
        for role in sessions:scope(pair,inputs[role])
    metadata_admission=None
    if not pair['payload_proof']:
        from native_metadata_certificate import validate as certificate_gate
        metadata_admission=certificate_gate(pair,sessions['producer'],inputs['producer'])
    shared=Path(pair['shared_directory']); shared.mkdir(mode=0o700,parents=True,exist_ok=False)
    pair=dict(pair,deadline_unix_s=min(cutoff,time.time()+timeout))
    path=root/'finite_pair.json';assert not path.exists();write(path,pair);digest=sha(path)
    state=dict(status='starting',pair_sha256=digest,commands={},roles={},
               performance_qualified=False,actual_GPU_validation=False)
    def save():write(root/'results/finite_pair_supervision.json',state)
    processes={}
    save()
    with contextlib.ExitStack() as stack:
        try:
            for role in ('producer','consumer'):
                subroot=root/role
                command,env=supervised_command(subroot,'native_distinct_finite',
                    'native_finite_actor.py',['--pair-config',path,'--role',role,
                    '--gpu-uuid',pair['roles'][role]['gpu_uuid'],'--output',subroot/'runs/finite'],timeout)
                if profile_eager:
                    (subroot/'profiles').mkdir(exist_ok=False)
                    command=eager_profile_command(command,sessions[role],subroot)
                state['commands'][role]=command;save()
                log=stack.enter_context((root/'logs'/(role+'_finite_supervisor.log')).open('x'))
                processes[role]=subprocess.Popen(command,cwd=root,env=env,stdout=log,
                    stderr=subprocess.STDOUT,start_new_session=True)
            started=False
            while any(process.poll() is None for process in processes.values()):
                assert all(process.poll() in (None,0) for process in processes.values()), 'finite native actor failed; stop peer'
                assert time.time()<pair['deadline_unix_s']+30, 'finite paired supervision deadline'
                if not started:
                    ready={role:load(shared/(role+'_model_ready.json')) for role in processes
                           if (shared/(role+'_model_ready.json')).exists()}
                    if len(ready)==2:
                        # Preserve full offered window; do not shorten on cold startup.
                        assert time.time()+5+pair['trace_timeout_s']<pair['deadline_unix_s']
                        start=ready_start(pair,digest,ready,os.environ['SLURM_JOB_ID'],socket.gethostname(),time.monotonic_ns())
                        write(shared/'finite_start.json',start)
                        state.update(status='offered_trace_started',start=start);save();started=True
                time.sleep(.2)
            assert started and all(process.returncode==0 for process in processes.values())
            runs={}
            for role in processes:
                subroot=root/role
                process_path=subroot/'results/processes/native_distinct_finite.json'
                process=load(process_path)
                assert process['status']=='complete' and process['exit_code']==0 and not process['monitor']['failure']
                assert process['source_freeze_identity']==sessions[role]['frozen_source_identity']
                if profile_eager:
                    from h200_actor_completion import verify as verify_completion
                    samples=[json.loads(line) for line in Path(process['monitor']['source']).read_text().splitlines() if line.strip()]
                    verify_completion(process,samples,sessions[role])
                run_path=subroot/'runs/finite/run.json'; value=load(run_path)
                assert value['status']=='functional_capture_complete_pair_review_pending' and value['pair_sha256']==digest
                assert not value.get('cleanup_errors')
                runs[role]=value
                state['roles'][role]=dict(process=str(process_path),process_sha256=sha(process_path),
                    run=str(run_path),run_sha256=sha(run_path))
            from native_finite_review import review
            if pair['payload_proof']:
                reviewed=review(runs['producer'],runs['consumer'],inputs['producer']['requests'],digest)
            else:
                from native_metadata_review import review as review_metadata
                reviewed=review_metadata(runs['producer'],runs['consumer'],inputs['producer']['requests'],digest,metadata_admission)
            review_path=root/'results/finite_pair_artifact_review.json';write(review_path,reviewed)
            if profile_eager:
                state['profiles']={role:export_eager_trace(root/role,sessions[role],cutoff) for role in sessions}
                if pair.get('finite_semantic_protocol') is not None:
                    from h200_finite_eager_semantics import profile_diagnostics
                    from h200_priority_campaign import limitation
                    quality = {}
                    for role in sessions:
                        base = root/role
                        gate = load(base/'runs/finite/eager_worker_capture_gate.json')
                        semantic_path = base/'runs/finite/finite_semantic_modules.json'
                        semantic = load(semantic_path)
                        assert pair['finite_semantic_protocol'] == semantic['protocol'] == gate['finite_semantic_protocol']
                        assert gate['semantic_collector_closed'] is True and gate['semantic_receipt_sha256'] == sha(semantic_path)
                        assert semantic['actor_pid'] == gate['actor_pid']
                        assert semantic['collector']['hooks_removed'] is True and semantic['collector']['open_range_count'] == 0
                        diagnostic = profile_diagnostics(state['profiles'][role]['database'], gate['actor_pid'])
                        diagnostic_path = base/'results/eager_trace_diagnostics.json'
                        write(diagnostic_path, diagnostic)
                        callbacks = semantic['coverage']['all_expected_callbacks_observed']
                        quality[role] = dict(diagnostics=str(diagnostic_path), diagnostics_sha256=sha(diagnostic_path),
                            semantic_receipt=str(semantic_path), semantic_receipt_sha256=sha(semantic_path),
                            blocking_diagnostics=len(diagnostic['blocking_diagnostics']), callbacks_complete=callbacks,
                            actual_decoder_kernel_restriction_qualified=False, trace_completeness_qualified=False)
                        if diagnostic['blocking_diagnostics'] or not callbacks:
                            limitation(root, 'finite_eager_semantic_' + role,
                                'Actor/global profiler diagnostics or incomplete module callbacks prevent semantic/trace admission',
                                str(diagnostic_path) + ' and ' + str(semantic_path),
                                'Explicit2026profiler and complete eager module map; retain functional outputs and all diagnostics',
                                'Inspect process-attributed diagnostics/module counts; no unchanged capture retry or clean timing claim')
                    state['semantic_diagnostics'] = quality
            state.update(status=reviewed['status'],
                         artifact_review=str(review_path),artifact_review_sha256=sha(review_path));save()
            return state
        except BaseException as error:
            state.update(status='partial_or_failed',error=repr(error),traceback=traceback.format_exc());save();raise
        finally:
            for role,process in processes.items():stop_owned_role(process,root/role)
