"""One sequential two-H200 continuation after terminal R30 and published source."""
import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
BASE=HERE.parent


def load(path):return json.loads(path.read_text())
def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    attempt=HERE/'results/submission_attempt.json'
    with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert not attempt.exists(),'recorded or uncertain attempt: inspect scheduler, never duplicate'
        assert subprocess.check_output(['git','--no-optional-locks','branch','--show-current'],text=True).strip()=='codex/h200-phase01'
        state=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','16495807','-o','JobIDRaw,State,ExitCode'],text=True)
        rows=[row.split('|') for row in state.splitlines() if row.split('|')[0]=='16495807']
        assert len(rows)==1 and rows[0][1:3]==['FAILED','1:0']
        qualified=load(BASE/'longoutput4096_review_16473859/results/external_review.json')
        assert qualified['qualified_timing_baseline'] is True and qualified['generated_tokens']==4096
        closeout=load(BASE/'allocation_closeout_16495807/results/closeout.json')
        assert closeout['terminal_state']=='FAILED' and len(closeout['verified_archives'])==3 and closeout['pilot_GPU_roles_launched']==0
        for archive in closeout['verified_archives']:
            path=Path(archive['archive'])
            assert hashlib.sha256(path.read_bytes()).hexdigest()==archive['archive_sha256']
            assert archive['members_verified']>0
        queue=subprocess.check_output(['timeout','25s','squeue','-u','jkim4112','-h','-o','%i|%j|%T'],text=True)
        assert not any('|yg-h200-' in row for row in queue.splitlines()),'preserve existing campaign job'
        activation=load(HERE/'results/activation.json');checks=load(HERE/'results/CPU_checks.json')
        assert checks['tests']==17 and checks['passed'] is True
        files={str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*')
            if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
        assert files==activation['files'],'complete numerical tree changed after checks'
        assert hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()==activation['new_identity']
        prep=HERE
        private=load(prep/'results/CPU_checks.json');assert private['tests']==17 and private['passed'] is True
        for name,digest in private['source_sha256'].items():
            assert hashlib.sha256((prep/name).read_bytes()).hexdigest()==digest
        for ancestor in ('7843c845','f2bc4f90'):
            subprocess.run(['git','--no-optional-locks','merge-base','--is-ancestor',ancestor,'HEAD'],check=True)
        commit=subprocess.check_output(['git','--no-optional-locks','rev-parse','HEAD'],text=True).strip()
        remote=subprocess.check_output(['git','--no-optional-locks','ls-remote','origin','refs/heads/codex/h200-phase01'],text=True,timeout=25).split()[0]
        assert remote==commit,'publish source before submitting'
        batch=prep/'conditioned_producer.sbatch.sh'
        assert hashlib.sha256(batch.read_bytes()).hexdigest()==checks['batch_sha256']
        subprocess.run(['bash','-n',str(batch)],check=True)
        assets=REPO/'h200/20261129_locality_launch_preparation/results/node_asset_plan.json'
        command=['sbatch','--parsable','--export=ALL,H200_LOCAL_ASSET_PLAN='+str(assets),str(batch),'--preceding-job','16495807']
        record=dict(status='attempt_started_do_not_duplicate',started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            command=command,source_commit=commit,numerical_identity=activation['new_identity'],
            batch_sha256=hashlib.sha256(batch.read_bytes()).hexdigest(),submitter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),preceding_accounting=state,user_queue_before=queue,
            requested_GPUs=2,time_max='03:00:00',time_min='02:30:00',preemption_possible_after_first_hour=True)
        if sys.argv[1:]==['--check-only']:
            print(json.dumps(dict(status='all_submission_guards_passed_no_submission',**{k:v for k,v in record.items() if k!='status'})))
            return
        assert not sys.argv[1:],'unsupported submitter arguments'
        with attempt.open('x') as stream:json.dump(record,stream,indent=2)
        try:
            result=subprocess.run(command,cwd=REPO,text=True,capture_output=True,timeout=60)
        except BaseException as error:
            record.update(status='submission_uncertain_do_not_duplicate',error=repr(error));save(attempt,record);raise
        record.update(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
        save(attempt,record);assert result.returncode==0,'inspect scheduler before any retry'
        job=result.stdout.strip().split(';')[0];assert job.isdigit()
        record.update(status='submitted',job_id=job,submitted_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        save(HERE/'results/submission.json',record)
        progress=BASE/'results/campaign_progress.json';data=load(progress)
        data.update(updated_utc=record['submitted_utc'],current_job_id=job,current_state='PENDING',current_job_state='PENDING',
            current_observed_state='SUBMITTED_PENDING_LIVE_OBSERVATION',current_allocation_active=False,
            current_allocation_running=False,current_allocated_gpu_count=0,current_requested_GPU_count=2,
            current_GPU_UUIDs=[],current_gpu_uuids=[],current_UUID_roles_verified=False,current_allocation_UUIDs_verified=False,
            current_submitted_source_commit=commit,current_frozen_numerical_source_identity=None,
            next_numerical_source_identity=activation['new_identity'],current_source_frozen=False,
            current_source_freeze_verification=None,current_source_commit_at_freeze=None,
            current_actual_end=None,current_allocation_start=None,current_start_utc=None,current_allocation_end=None,
            current_launch_cutoff=None,current_first_preemption_eligible=None,current_preemption_eligible=None,
            current_node=None,current_queue_reason='Awaiting live scheduler observation',current_children=[],
            current_stage='queued_no_measurements',current_expected_end_utc=None,current_parent_results=None,
            current_requested_time_max='03:00:00',current_requested_time_min='02:30:00',
            current_scheduler_estimated_start=None,current_queue_priority=None,
            observer_current_children=[],current_workers={},current_startup_status='queued_no_measurements',
            current_submission=str((HERE/'results/submission.json').relative_to(REPO)),
            current_scheduler_observation=str((BASE/'results'/('live_scheduler_'+job+'.json')).relative_to(REPO)),
            current_expected_root='h200/*_job'+job+'_native_functional_c16384',
            current_results='h200/*_job'+job+'_conditioned_producer',current_bootstrap='h200/*_job'+job+'_locality_stage',
            current_scope='Fresh16Kgraph/full64pair controls; bounded producer_prequeue_memory_v1 stock/native-realKV/stock pilot; only passed original pilot gates and actual measured budget admit fresh3x10. Separate host timing from clean decoder latency/serving/energy. No rejected32Kwindow retry or qualified4096recapture.',
            current_comparison_disposition='Queued: actualGPUvisibility/ownership/fresh16Kfull64HF/source/conditionedpilot/clock/drift qualification pending.',
            previous_allocation_closeout='h200/20261127_resident_preparation/allocation_closeout_16495807/analysis/report.md',
            next_exact_command="timeout 25s squeue -h -j "+job+" -o '%i|%T|%l|%Q|%M|%R'",
            next_command_context='Preserve queued source and job. Monitor5minutes; inspect actual allocation and fresh gates onRUNNING.',
            latest_status='R31submitted conditioned16Kproducer pilot-first comparison after missing-lifecycle admission repair and verifiedR30closeout;29percent rough qualified coverage.')
        for key in ('current_native_functional_disposition','current_native_service_disposition','current_2048_disposition',
                    'current_32K_physical_disposition','current_4096_reference_disposition','current_prerequisite_evidence',
                    'current_accounting_state','current_accounting_evidence','current_hardware_inventory',
                    'current_4096_timing_disposition','current_window32K_disposition','current_native_metadata_disposition'):
            data[key]=None
        data['next_command']=data['next_exact_command']
        data['next_job_id']=job;data['next_job_state']='PENDING'
        save(progress,data)
        with (HERE/'analysis/report.md').open('a') as stream:
            stream.write('\nSubmitted job'+job+' after terminalR30 and empty campaign queue; see results/submission.json for exact command, source and batchSHA. Queue admission is not GPUqualification.\n')
        print(json.dumps({k:v for k,v in record.items() if k not in ('preceding_accounting','user_queue_before')}))


if __name__=='__main__':main()
