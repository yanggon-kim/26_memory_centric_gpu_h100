"""Submit the reviewed sequential two-H200 continuation exactly once."""
import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
BASE=HERE.parent


def load(path):return json.loads(path.read_text())
def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    attempt=HERE/'results/submission_attempt.json'
    assert not attempt.exists(),'never resubmit an uncertain or recorded attempt; inspect scheduler first'
    with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='codex/h200-phase01'
        state=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','16382256',
            '-o','JobIDRaw,State,ExitCode'],text=True)
        rows=[line.split('|') for line in state.splitlines() if line.split('|')[0]=='16382256']
        assert len(rows)==1 and rows[0][1:3]==['COMPLETED','0:0']
        queue=subprocess.check_output(['timeout','25s','squeue','-u','jkim4112','-h','-o','%i|%j|%T'],text=True)
        assert not any('|yg-h200-' in row for row in queue.splitlines()),'preserve an active/queued campaign job'
        activation=load(BASE/'source_activation_16378164/results/activation.json')
        checks=load(BASE/'source_activation_16378164/results/CPU_checks.json')
        assert checks['total']==93 and checks['status']=='all_CPU_checks_passed_GPU_validation_pending'
        for name,digest in activation['files'].items():
            assert hashlib.sha256((REPO/name).read_bytes()).hexdigest()==digest,'source changed after qualification'
        assert hashlib.sha256(json.dumps(activation['files'],sort_keys=True).encode()).hexdigest()==activation['new_identity']
        preparation=BASE/'window_complete_preparation_16382256'
        preparation_checks=load(preparation/'results/CPU_checks.json')
        assert preparation_checks['tests']==16
        for name,digest in preparation_checks['files'].items():
            assert hashlib.sha256((preparation/name).read_bytes()).hexdigest()==digest,'private launcher changed after tests'
        assert '#SBATCH --exclude=atl1-1-02-014-9-0,atl1-1-02-012-23-0' in (preparation/'guarded_windows.sbatch.sh').read_text()
        for ancestor in ('7843c845','f2bc4f90'):
            subprocess.run(['git','merge-base','--is-ancestor',ancestor,'HEAD'],check=True)
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        # Verify the exact source checkpoint is already remote before enqueue.
        remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/codex/h200-phase01'],text=True,timeout=25).split()[0]
        assert remote==commit,'publish and verify source before submission'
        batch=BASE/'window_complete_preparation_16382256/guarded_windows.sbatch.sh'
        text=batch.read_text();assert '#SBATCH --gres=gpu:H200:2' in text
        assert '#SBATCH --time=02:30:00' in text and '#SBATCH --time-min=02:00:00' in text
        subprocess.run(['bash','-n',str(batch)],check=True)
        assets=REPO/'h200/20261129_locality_launch_preparation/results/node_asset_plan.json'
        command=['sbatch','--parsable','--export=ALL,H200_LOCAL_ASSET_PLAN='+str(assets),
                 str(batch),'--preceding-job','16382256']
        record=dict(status='attempt_started_do_not_duplicate',started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            command=command,source_commit=commit,numerical_identity=activation['new_identity'],
            batch_sha256=hashlib.sha256(batch.read_bytes()).hexdigest(),preceding_accounting=state,user_queue_before=queue,
            requested_GPUs=2,time_max='02:30:00',time_min='02:00:00',preemption_possible_after_first_hour=True)
        save(attempt,record)
        result=subprocess.run(command,cwd=REPO,text=True,capture_output=True)
        record.update(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
        save(attempt,record);assert result.returncode==0,'inspect scheduler before any retry'
        job=result.stdout.strip().split(';')[0];assert job.isdigit()
        record.update(status='submitted',job_id=job,submitted_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        save(HERE/'results/submission.json',record)
        progress=BASE/'results/campaign_progress.json';data=load(progress)
        data.update(updated_utc=record['submitted_utc'],current_job_id=job,current_job_state='PENDING',
            current_observed_state='SUBMITTED_PENDING_LIVE_OBSERVATION',current_allocation_active=False,
            current_allocation_running=False,current_allocated_gpu_count=0,current_requested_GPU_count=2,
            current_GPU_UUIDs=[],current_gpu_uuids=[],current_UUID_roles_verified=False,
            current_allocation_UUIDs_verified=False,current_submitted_source_commit=commit,
            current_frozen_numerical_source_identity=None,next_numerical_source_identity=activation['new_identity'],
            current_source_frozen=False,current_source_freeze_verification=None,current_source_commit_at_freeze=None,
            current_actual_end=None,current_allocation_start=None,current_start_utc=None,current_allocation_end=None,
            current_launch_cutoff=None,current_first_preemption_eligible=None,current_preemption_eligible=None,
            current_node=None,current_queue_reason='Awaiting live scheduler observation',current_children=[],
            observer_current_children=[],current_workers={},current_startup_status='queued_no_measurements',
            current_submission=str((HERE/'results/submission.json').relative_to(REPO)),
            current_scheduler_observation=str((BASE/'results'/('live_scheduler_'+job+'.json')).relative_to(REPO)),
            current_expected_root='h200/*_job'+job+'_native_functional_eagerref',
            current_results='h200/*_job'+job+'_guarded_windows',current_bootstrap='h200/*_job'+job+'_locality_stage',
            current_scope='Fresh C128 pair controls, then thermal-guarded independent4K/32K pilots, actual coverage and complete3x10intrusion comparisons if budgets fit.',
            current_comparison_disposition='Queued; GPU UUIDs, topology, deadline and all fresh gates pending actual allocation.',
            previous_allocation_closeout='h200/20261127_resident_preparation/allocation_closeout_16382256/analysis/report.md',
            next_exact_command="timeout 25s squeue -h -j "+job+" -o '%i|%T|%l|%Q|%M|%R'",
            latest_status='R27submitted job'+job+';R26closed after thermal stop; all evidence sealed; healthy hardware attempt;28%rough qualified coverage.')
        for key in ('current_native_functional_disposition','current_native_service_disposition','current_2048_disposition',
                    'current_32K_physical_disposition','current_4096_reference_disposition','current_prerequisite_evidence'):
            data[key]=None
        save(progress,data)
        (HERE/'analysis/report.md').write_text('# Sequential two-H200 submission\n\nJob'+job+' submitted after confirmedCOMPLETED0:0predecessor and empty live campaign queue. '
            'TwoH200s,two-hour minimum/2h30maximum, actual deadline admission and15minute closeout reserve. '
            'New source is published remotely;93canonical CPUchecks plus16private orchestration contracts passed. No GPUmeasurement or correctness claim follows from queue admission. '
            'See results/submission.json for exact command/source identity and batch hash. '
            'Keep the job and source unchanged while nonterminal; poll visibly about every5minutes.\n')
        print(json.dumps({k:v for k,v in record.items() if k not in ('preceding_accounting','user_queue_before')}))


if __name__=='__main__':main()
