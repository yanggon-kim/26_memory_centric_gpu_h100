"""Submit one short R38 native-clock job after sealed R37; never duplicate uncertain attempts."""
import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
PREP=HERE.parent.parent
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')

def previous_closeout_gate(data):
    assert data['status']=='reviewed_closed' and data['job_id']=='16710860'
    assert data['qualified_16K_contention'] is True and data['qualified_32K_physical_prefill'] is True
    assert data['all_six_archives_verified'] is True and data['source_epoch_sealed'] is True
    proofs=data['archives']+data['completed_unit_archives']
    assert len(proofs)==6 and len({p['root'] for p in proofs})==6
    return proofs

def main():
    with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        attempt=HERE/'results/submission_attempt.json'
        assert not attempt.exists(),'Recorded or uncertain attempt: inspect Slurm; never duplicate'
        assert subprocess.check_output(['git','--no-optional-locks','branch','--show-current'],text=True).strip()=='codex/h200-phase01'
        raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','16710860','-o','JobIDRaw,State,ExitCode'],text=True)
        rows=[r.split('|') for r in raw.splitlines() if r.strip()]
        assert {r[0] for r in rows}=={'16710860','16710860.batch','16710860.extern','16710860.0'}
        assert all(r[1:3]==['COMPLETED','0:0'] for r in rows)
        closed=load(PREP/'allocation_closeout_16710860/results/closeout.json')
        for proof in previous_closeout_gate(closed):assert sha(Path(proof['archive']))==proof['archive_sha256']
        for path,expected in closed['reviewed_inputs'].items():assert sha(REPO/path)==expected
        handoff=load(PREP/'results/R37_final_handoff.json');pulled=load(PREP/'results/R37_safe_ff_pull.json')
        assert pulled['status']=='completed' and pulled['returncode']==0 and pulled['cleanup_complete']
        assert handoff['status']=='R37_closeout_archived_and_receipt_published'
        assert sha(Path(handoff['closeout_archive']['archive']))==handoff['closeout_archive']['archive_sha256']
        subprocess.run(['git','--no-optional-locks','merge-base','--is-ancestor',handoff['remote_commit'],'HEAD'],check=True)
        queue=subprocess.check_output(['timeout','25s','squeue','-h','-u','jkim4112','-o','%i|%j|%T'],text=True)
        assert not queue.strip(),'Preserve active/queued job; overlapping submissions forbidden'
        activation=load(HERE/'results/activation.json')
        actual={str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*')
            if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
        assert actual==activation['numerical_files']
        assert hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()==activation['numerical_identity']
        checks=load(HERE/'results/CPU_checks.json')
        assert checks['status']=='passed' and checks['tests']>=33 and checks['GPU_execution'] is False
        for name,expected in activation['orchestration_files'].items():assert sha(HERE/name)==expected
        for ancestor in ('7843c845','f2bc4f90'):
            subprocess.run(['git','--no-optional-locks','merge-base','--is-ancestor',ancestor,'HEAD'],check=True)
        commit=subprocess.check_output(['git','--no-optional-locks','rev-parse','HEAD'],text=True).strip()
        remote=subprocess.check_output(['git','--no-optional-locks','ls-remote','origin','refs/heads/codex/h200-phase01'],text=True,timeout=25).split()[0]
        assert remote==commit,'Publish complete source before submitting'
        batch=HERE/'paired_pipeline.sbatch.sh';subprocess.run(['bash','-n',str(batch)],check=True)
        assets=REPO/'h200/20261129_locality_launch_preparation/results/node_asset_plan.json'
        assert sha(assets)=='8a4e0f95d39a288a4d4a4d15ddfcdd83e77138dd809c6565cba1ae6fade0e380'
        command=['sbatch','--parsable','--export=ALL,H200_LOCAL_ASSET_PLAN='+str(assets),str(batch),'--preceding-job','16710860']
        record=dict(status='attempt_started_do_not_duplicate',command=command,source_commit=commit,
            numerical_identity=activation['numerical_identity'],started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            previous_terminal=raw,user_queue_before=queue,requested_GPUs=2,time_max='01:00:00',time_min='01:00:00',
            scope='Two independent board-specific native clock-response pilots only; no model/serving or quantitative producer ratio')
        if sys.argv[1:]==['--check-only']:
            print(json.dumps(dict(record,status='all_submission_guards_passed_no_submission')));return
        assert not sys.argv[1:]
        with attempt.open('x') as stream:json.dump(record,stream,indent=2)
        try:result=subprocess.run(command,cwd=REPO,text=True,capture_output=True,timeout=60)
        except BaseException as error:
            record.update(status='submission_uncertain_do_not_duplicate',error=repr(error));save(attempt,record);raise
        record.update(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr);save(attempt,record)
        assert result.returncode==0,'Inspect Slurm before any retry'
        job=result.stdout.strip().split(';')[0];assert job.isdigit()
        record.update(status='submitted',job_id=job,submitted_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        save(HERE/'results/submission.json',record)
        mp=PREP/'results/campaign_progress.json';m=load(mp)
        m['previous_allocation_manifest_state']={k:v for k,v in m.items() if k.startswith('current_')}
        for key in list(m):
            if key.startswith('current_'):m[key]=None
        m.update(updated_utc=record['submitted_utc'],current_job_id=job,next_job_id=job,current_job_state='PENDING',current_state='PENDING',next_job_state='PENDING',
            current_observed_state='SUBMITTED_PENDING_LIVE_OBSERVATION',current_allocation_active=False,current_allocation_running=False,
            current_allocated_gpu_count=0,current_requested_GPU_count=2,current_requested_time_max='01:00:00',current_requested_time_min='01:00:00',
            current_GPU_UUIDs=[],current_gpu_uuids=[],current_uuid_roles={},current_children=[],observer_current_children=[],
            current_source_frozen=False,current_submitted_source_commit=commit,current_source_identity_expected=activation['numerical_identity'],
            current_submission=str((HERE/'results/submission.json').relative_to(REPO)),current_launch_preparation=str(HERE.relative_to(REPO)),
            current_results='h200/*_job'+job+'_paired_pipeline',current_expected_root='h200/*_job'+job+'_paired_pipeline',
            current_bootstrap='h200/*_job'+job+'_locality_stage',current_stage='queued_no_measurements',
            current_scope=record['scope'],next_numerical_source_identity=activation['numerical_identity'],next_scheduler_poll_interval_s=300,
            next_exact_command="timeout 25s squeue -h -j "+job+" -o '%i|%T|%l|%Q|%M|%R'",
            next_required_action='Observe this one submitted job; inspect actual UUIDs/deadline and board-specific native pilot gates; no duplicate submission')
        save(mp,m);print(json.dumps(record))

if __name__=='__main__':main()
