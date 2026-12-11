"""One guarded sequential compiler-repair and32K4096 submission; uncertain attempts never repeat."""
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PREP=HERE.parent.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')

def main():
    with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        attempt=HERE/'results/submission_attempt.json'
        assert not attempt.exists(),'Recorded or uncertain attempt; inspect Slurm, never duplicate'
        assert subprocess.check_output(['git','--no-optional-locks','branch','--show-current'],text=True).strip()=='codex/h200-phase01'
        raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','16915213','-o','JobIDRaw,State,ExitCode'],text=True)
        sys.path.insert(0,str(PREP/'compiler_repair16K_review_preparation_16891958'));import physical_common as previous
        previous.terminal(raw)
        closed=load(PREP/'allocation_closeout_16915213/results/closeout.json')
        assert closed['status']=='reviewed_closed' and closed['all_eight_archives_verified'] and closed['source_epoch_sealed']
        assert closed['physical_comparisons_qualified'] and closed['completed_contexts']==[16384] and closed['chunk_budget']==4096
        assert closed['compiler_failure_verified'] and closed['compiler_origin_qualified'] is False and closed['compiler_completed_trials']==0
        for path,digest in closed['independent_review_sha256'].items():assert sha(REPO/path)==digest
        spec=importlib.util.spec_from_file_location('R45_previous_strict_archive',PREP/'allocation_closeout_16473859/review.py')
        reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
        proofs=closed['archives']+closed['completed_unit_archives'];assert len(proofs)==8
        handoff=load(PREP/'results/R45_final_handoff.json')
        assert handoff['status']=='R45_reviewed_closed_archived_remote_verified' and handoff['strict_archive_count']==9
        proofs.append(handoff['closeout_archive'])
        assert len({p['root'] for p in proofs})==9
        for proof in proofs:
            actual=reader.verify_archive((REPO/proof['root']).resolve())
            assert actual['archive_sha256']==proof['archive_sha256'] and actual['manifest_sha256']==proof['manifest_sha256']
        preserved=PREP/'source_epoch_preservation_707c_16915213'
        for row in load(preserved/'results/preservation.json')['records']:assert sha(preserved/row['preserved'])==row['sha256']
        pull=load(PREP/'results/R45_safe_ff_pull.json')
        assert pull['status']=='completed' and pull['returncode']==0 and pull['cleanup_complete'] and not pull['remaining_pids']
        for ancestor in ('7843c845','f2bc4f90',handoff['remote_commit']):
            subprocess.run(['git','--no-optional-locks','merge-base','--is-ancestor',ancestor,'HEAD'],check=True)
        queue=subprocess.check_output(['timeout','25s','squeue','-h','-u','jkim4112','-o','%i|%j|%T'],text=True)
        assert not queue.strip(),'Preserve active/queued job; no overlapping submissions'
        activation=load(HERE/'results/activation.json')
        actual={str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*')
            if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
        assert actual==activation['numerical_files']
        assert hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()==activation['numerical_identity']
        for name,digest in activation['orchestration_files'].items():assert sha(HERE/name)==digest
        checks=load(HERE/'results/CPU_checks.json')
        assert checks['status']=='passed' and checks['tests']>=16 and checks['GPU_execution'] is False
        assert checks['numerical_identity']==activation['numerical_identity'] and checks['orchestration_files']==activation['orchestration_files']
        assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
        commit=subprocess.check_output(['git','--no-optional-locks','rev-parse','HEAD'],text=True).strip()
        remote=subprocess.check_output(['git','--no-optional-locks','ls-remote','origin','refs/heads/codex/h200-phase01'],text=True,timeout=25).split()[0]
        assert commit==remote,'Publish source before submission'
        for path in [*actual,*[str((HERE/n).relative_to(REPO)) for n in activation['orchestration_files']]]:
            digest=subprocess.check_output(['git','--no-optional-locks','show','HEAD:'+path])
            assert hashlib.sha256(digest).hexdigest()==sha(REPO/path),'Source differs from published commit'
        assets=REPO/'h200/20261129_locality_launch_preparation/results/node_asset_plan.json'
        assert sha(assets)=='8a4e0f95d39a288a4d4a4d15ddfcdd83e77138dd809c6565cba1ae6fade0e380'
        batch=HERE/'paired_pipeline.sbatch.sh';subprocess.run(['bash','-n',str(batch)],check=True)
        command=['sbatch','--parsable','--export=ALL,H200_LOCAL_ASSET_PLAN='+str(assets),str(batch),'--preceding-job','16915213']
        record=dict(status='attempt_started_do_not_duplicate',command=command,source_commit=commit,
            numerical_identity=activation['numerical_identity'],started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            previous_terminal=raw,user_queue_before=queue,requested_GPUs=2,time_max='02:00:00',time_min='01:50:00',
            scope='Bounded cache-policy B1/C1024compiler-origin pilot on GPU0 after hidden-GPU CPU API gate; fresh32Kwhole/chunk4096three-pair cohort on GPU1. Full64dualHF, fresh compiler caches, bounded exports, synchronized request/tick metadata; selected-only physical replay and node-local closed monitor/source/thermal/isolation gates. No connector/priming repeat, clean timing, bandwidth, serving or energy qualification; no crossUUID pooling.')
        if sys.argv[1:]==['--check-only']:
            print(json.dumps(dict(record,status='all_submission_guards_passed_no_submission')));return
        assert not sys.argv[1:]
        with attempt.open('x') as f:json.dump(record,f,indent=2)
        try:result=subprocess.run(command,cwd=REPO,text=True,capture_output=True,timeout=60)
        except BaseException as error:
            record.update(status='submission_uncertain_do_not_duplicate',error=repr(error));save(attempt,record);raise
        record.update(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr);save(attempt,record)
        assert result.returncode==0,'Inspect scheduler before any retry'
        job=result.stdout.strip().split(';')[0];assert job.isdigit()
        record.update(status='submitted',job_id=job,submitted_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        save(HERE/'results/submission.json',record)
        mp=PREP/'results/campaign_progress.json';m=load(mp)
        assert '16915213' in m['closed_job_ids']
        m['previous_allocation_manifest_state']={k:v for k,v in m.items() if k.startswith('current_')}
        for key in list(m):
            if key.startswith('current_'):m[key]=None
        m.update(updated_utc=record['submitted_utc'],current_job_id=job,next_job_id=job,current_job_state='PENDING',current_state='PENDING',next_job_state='PENDING',
            current_observed_state='SUBMITTED_PENDING_LIVE_OBSERVATION',current_allocation_active=False,current_allocation_running=False,
            current_allocated_gpu_count=0,current_requested_GPU_count=2,current_requested_time_max='02:00:00',current_requested_time_min='01:50:00',
            current_GPU_UUIDs=[],current_gpu_uuids=[],current_uuid_roles={},current_children=[],observer_current_children=[],
            current_source_frozen=True,current_submitted_source_commit=commit,current_source_identity_expected=activation['numerical_identity'],
            current_submission=str((HERE/'results/submission.json').relative_to(REPO)),current_launch_preparation=str(HERE.relative_to(REPO)),
            current_results='h200/*_job'+job+'_compiler4096*',current_expected_root='h200/*_job'+job+'_compiler4096',
            current_bootstrap='h200/*_job'+job+'_locality_stage',current_stage='queued_no_measurements',current_scope=record['scope'],
            next_numerical_source_identity=activation['numerical_identity'],next_scheduler_poll_interval_s=300,
            next_exact_command="timeout 25s squeue -h -j "+job+" -o '%i|%T|%l|%Q|%M|%R'",
            next_required_action='Observe this one job. Inspect actual UUIDs/deadline, fresh references and compiler metadata and chunk4096 cohort. No duplicate submission; independently review terminal complete contrasts before qualification.')
        m['next_command']=m['next_exact_command'];m['R46_preparation']=dict(root=str(HERE.parent.relative_to(REPO)),source_commit=commit,numerical_identity=activation['numerical_identity'],job_id=job,submitted=True,GPU_execution=False)
        save(mp,m);print(json.dumps(record))

if __name__=='__main__':main()
