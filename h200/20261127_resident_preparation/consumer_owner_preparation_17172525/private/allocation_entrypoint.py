"""Prospective semantic eager worker owner and closed placement and clean worker continuation. Requires a separately activated declaration."""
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
import traceback

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text())


def source_gate(repository,here,declaration):
    assert declaration['status']=='activated_for_future_submission'
    assert declaration['preceding_job']=='17172525'
    actual={str(p.relative_to(repository)):sha(p) for folder in ('scripts','configs','patches')
        for p in (repository/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
        and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    assert len(actual)==358 and actual==declaration['numerical_files']
    required=('worker_host_clock.py','closed_finite_proof.py','h200_eager_worker_host_role.py',
        'h200_eager_worker_host_campaign.py','h200_review_eager_worker_host.py',
        'h200_eager_worker_host_quant.py','h200_review_eager_worker_quant.py','h200_closed_worker_admission.py')
    assert all('scripts/'+name in actual for name in required), 'clean worker numerical adapters are not registered'
    identity=hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()
    assert identity==declaration['numerical_identity']
    private={str(p.relative_to(here)):sha(p) for p in here.rglob('*') if p.is_file()
        and '__pycache__' not in p.parts and p.suffix in ('.py','.sh')}
    assert private==declaration['orchestration_files'] and len(private)==5
    return identity


def allocation_gate(fields,job,hostname,uid,now):
    assert fields['JobId']==job and fields['JobState']=='RUNNING'
    assert uid==3449576 and fields['UserId'].endswith('('+str(uid)+')')
    assert fields['NodeList']==hostname.split('.')[0]
    tres=dict(v.split('=',1) for v in fields['AllocTRES'].split(',') if '=' in v)
    assert int(tres['gres/gpu'])==int(tres['gres/gpu:h200'])==2
    end=dt.datetime.fromisoformat(fields['EndTime']).timestamp()
    assert end-now>1200+3780, 'component and first arm cannot fit before closeout'
    return end


def main(args):
    declaration=load(HERE/'results/activation.json')
    identity=source_gate(REPO,HERE,declaration)
    assets=Path(os.environ['H200_LOCAL_ASSET_PLAN'])
    assert sha(assets)=='8a4e0f95d39a288a4d4a4d15ddfcdd83e77138dd809c6565cba1ae6fade0e380'
    if args.verify_source_only:
        print(json.dumps(dict(status='activated_source_verified_no_GPU_work',numerical_identity=identity)))
        return
    assert args.preceding_job==declaration['preceding_job']
    job=os.environ['SLURM_JOB_ID'];hostname=socket.gethostname()
    state=subprocess.check_output(['timeout','25s','scontrol','show','job','-o',job],text=True)
    fields=dict(v.split('=',1) for v in state.split() if '=' in v)
    end=allocation_gate(fields,job,hostname,os.getuid(),time.time())
    progress=load(REPO/'h200/20261127_resident_preparation/results/campaign_progress.json')
    assert args.preceding_job in progress['closed_job_ids'] and progress['current_job_id']==job
    assert progress['current_source_identity_expected']==identity
    visibility=load(os.environ['H200_VISIBILITY_MANIFEST'])
    assert visibility['slurm_job_id']==job and visibility['hostname']==hostname
    assert len(set(visibility['gpu_uuids']))==2
    assert visibility['selected_cuda_visible_devices']==os.environ['CUDA_VISIBLE_DEVICES']
    assert not list((REPO/'h200').glob('*_job'+job+'_eager_owner')), 'owner already started for job'
    coordinator=REPO/'h200'/f'{dt.datetime.now():%Y%m%d}_job{job}_eager_owner'
    for folder in ('results','analysis','environment','logs'):(coordinator/folder).mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(REPO/'scripts'))
    import publication as publication_support
    assert Path(publication_support.__file__).resolve()==HERE/'publication.py'
    Publications,write=publication_support.Publications,publication_support.write
    manager=Publications(REPO,coordinator)
    import h200_priority_campaign as priority
    previous_publish=priority.publish;priority.publish=manager.publish
    outcome=dict(status='starting',job_id=job,numerical_identity=identity,actual_allocated_UUIDs=visibility['gpu_uuids'],
        actual_end_unix_s=end,clean_timing_qualified=False,serving_qualified=False,primary_J_per_token=None)
    write(coordinator/'environment/admission.json',dict(slurm=state,source_declaration_sha256=sha(HERE/'results/activation.json'),visibility=visibility))
    (coordinator/'analysis/report.md').write_text('# Eager worker owner\n\nClosed intrusive placement observations precede a prospectively declared consumer-only post-prompt host-call pilot/fixed cohort. Producer penalty, GPU-event step time and loaded serving remain separate unfinished requirements. Actual allocation/source/idle/thermal/time gates apply. Final terminal/private-source/archive/semantic/intrusion/timing and serving admission remain external.\n')
    write(coordinator/'results/outcome.json',outcome)
    failure=None
    try:
        import h200_native_functional_campaign as functional
        assert Path(functional.PYTHON).resolve()==Path(sys.executable).resolve()
        from types import SimpleNamespace
        import thermal_guard
        guards=[]
        try:
            for index,uuid in enumerate(visibility['gpu_uuids']):
                guard=thermal_guard.Guard(dict(gpu_uuid=uuid,slurm_job_id=job),coordinator/'environment'/('functional_thermal_gpu'+str(index)))
                guards.append(guard)
                guard.case=REPO/'h200'/f'{dt.datetime.now():%Y%m%d}_job{job}_native_functional_c4096_eagerref_finite_eager_workers'
                guard.start()
            result=functional.main(SimpleNamespace(preceding_job=args.preceding_job,root=None,context=4096,
            reference_engine='eager',spare_native_counter=False,monitor_spool_protocol='node_local_jsonl_v1',
            flashinfer_cache_protocol='per_worker_node_local_flashinfer_v2',
            finite_distinct_first=False,finite_eager_workers=True,finite_eager_module_semantics=True,
            nsight_toolchain_plan=REPO/'configs/h200_nsight_2026_cli.json',
            nsight_toolchain_sha256=sha(REPO/'configs/h200_nsight_2026_cli.json')))
            assert all(guard.blocked is None for guard in guards),'functional thermal guard rejected case'
        finally:
            records=[]
            for guard in guards:
                guard.close();records.append(dict(stopped=True,blocked=guard.blocked))
            write(coordinator/'results/functional_thermal_cleanup.json',records)
        outcome.update(status='parent_returned_external_measurement_review_pending',parent_root=str(result))
        # The functional parent is now closed and may already be archived.
        # Continue only in a new sibling root and a fresh interpreter/session.
        write(coordinator/'results/outcome.json',outcome)
        import clean_followup
        assert Path(clean_followup.__file__).resolve()==HERE/'clean_followup.py'
        outcome['clean_followup']=clean_followup.launch(REPO,HERE,coordinator,Path(result),visibility,end,
            args.clean_question,identity,declaration['numerical_files'])
    except BaseException as error:
        failure=error;outcome.update(status='partial_or_failed',error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        try:
            manager.assert_stopped()
            bundle=manager.snapshot_closed(coordinator.with_name(coordinator.name+'_publication_evidence'))
            outcome.update(publication_evidence=str(bundle),publication_evidence_sha256=sha(bundle/'results/evidence.json'),
                closed_publisher_roots=list(manager.records),terminal_sealing_required=True,
                final_publication_root=str(manager.next_root()),
                next_command='Inspect this owner and parent after all job/step states are terminal; preserve source and strictly verify archives before final admission.')
            write(coordinator/'results/outcome.json',outcome)
            # Closeout evidence stays open for terminal observer sealing. This
            # avoids modifying the already sealed parent's archive inputs.
            if end-time.time()>330 and not isinstance(failure,(SystemExit,KeyboardInterrupt)):
                manager.publish(coordinator,'H200 eager worker owner: actual completed and unresolved controls')
                manager.assert_stopped()
            else:print('Owner closeout retained locally; terminal publication/sealing required',flush=True)
        finally:priority.publish=previous_publish


def record_entry_failure(error):
    """Fresh sibling only; do not import numerical code after a source failure."""
    import fcntl
    job=os.environ.get('SLURM_JOB_ID','unknown')
    if not job.isdigit():job='unknown'
    root=REPO/'h200'/f'{dt.datetime.now():%Y%m%d}_job{job}_entrypoint_failure_{time.time_ns()}'
    for folder in ('results','analysis'):(root/folder).mkdir(parents=True,exist_ok=False)
    detail=dict(status='entrypoint_failed',job_id=job,hostname=socket.gethostname(),error=repr(error),
        traceback=traceback.format_exc(),source=str(Path(__file__).resolve()),source_sha256=sha(__file__),
        clean_timing_qualified=False,serving_qualified=False,primary_J_per_token=None,
        resume='Inspect source/allocation/startup or closed driver failure; preserve all active/partial roots. No unchanged retry or scientific admission from Slurm exit status.')
    (root/'results/failure.json').write_text(json.dumps(detail,indent=2)+'\n')
    (root/'analysis/report.md').write_text('# Owner entrypoint failure\n\n'+json.dumps(detail)+'\n')
    note='\nOwner entrypoint limitation: '+str(root.relative_to(REPO))+' '+json.dumps(detail)+'\n'
    try:
        with (REPO/'.git/h200_checkpoint.lock').open('a') as checkpoint:
            fcntl.flock(checkpoint,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with (REPO/'.git/h200_limitations.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with (REPO/'docs/h200_measurement_limitations_20261125.md').open('a') as stream:stream.write(note)
    except BlockingIOError:(root/'results/pending_central_limitation.txt').write_text(note)
    return root


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-source-only',action='store_true')
    parser.add_argument('--preceding-job')
    parser.add_argument('--clean-question',choices=('decoder_full_vs_restricted',),default='decoder_full_vs_restricted')
    arguments=parser.parse_args()
    try:main(arguments)
    except BaseException as error:
        try:record_entry_failure(error)
        except BaseException as journal_error:print('Failure journal retained in Slurm stderr only: '+repr(journal_error),file=sys.stderr,flush=True)
        raise
