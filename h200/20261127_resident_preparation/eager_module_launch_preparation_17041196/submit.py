"""One guarded sequential two-H200 eager-worker submission; never duplicate uncertainty."""
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
CANDIDATE=HERE/'candidate'
TARGET='0cc870847ff14b2fc332422382c35847f8aa1710529a83d8b75b34fcccede996'
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def main():
    assert sys.argv[1:] in ([],['--check-only'])
    with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        attempt=HERE/'results/submission_attempt.json'
        assert not attempt.exists(),'Recorded or uncertain attempt; inspect Slurm, never duplicate'
        assert subprocess.check_output(['git','--no-optional-locks','branch','--show-current'],text=True).strip()=='codex/h200-phase01'
        raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','17041196','-o','JobIDRaw,State,ExitCode'],text=True)
        rows=[r.split('|') for r in raw.splitlines() if r.strip()]
        assert len(rows)==4 and {r[0] for r in rows}=={'17041196','17041196.batch','17041196.extern','17041196.0'} and all(r[1] in ('FAILED','COMPLETED') for r in rows)
        closed=load(PREP/'allocation_closeout_17041196/results/closeout.json');final=load(PREP/'final_handoff_17041196/results/handoff.json')
        assert closed['status']=='reviewed_closed_semantics_and_clean_comparisons_pending' and closed['source_epoch_sealed']
        assert closed['underlying_strict_archive_count']==16 and final['archive_count']==17
        pull=load(PREP/'pending_handoff_17041196/results/R49_safe_ff_pull.json');assert pull['status']=='completed' and pull['returncode']==0 and pull['cleanup_complete'] and not pull['remaining_pids']
        for ancestor in ('7843c845','f2bc4f90',final['comparison_remote_commit']):subprocess.run(['git','--no-optional-locks','merge-base','--is-ancestor',ancestor,'HEAD'],check=True)
        queue=subprocess.check_output(['timeout','25s','squeue','-h','-u','jkim4112','-o','%i|%j|%T'],text=True)
        assert not queue.strip(),'Preserve active/queued job; no overlapping submissions'
        activation=load(CANDIDATE/'results/activation.json')
        assert activation['status']=='activated_for_future_submission' and activation['numerical_identity']==TARGET
        evidence=load(HERE/'results/activation_attempt.json');assert evidence['status']=='activated_exact_source_verified_no_GPU_not_submitted'
        actual={str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
        assert len(actual)==345 and actual==activation['numerical_files']
        assert hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()==TARGET
        private={str(p.relative_to(CANDIDATE)):sha(p) for p in CANDIDATE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh')}
        assert len(private)==5 and private==activation['orchestration_files']
        assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
        commit=subprocess.check_output(['git','--no-optional-locks','rev-parse','HEAD'],text=True).strip()
        remote=subprocess.check_output(['git','--no-optional-locks','ls-remote','origin','refs/heads/codex/h200-phase01'],text=True,timeout=25).split()[0]
        assert commit==remote,'Publish source before submission'
        paths=[*actual,*[str((CANDIDATE/n).relative_to(REPO)) for n in private],str((CANDIDATE/'results/activation.json').relative_to(REPO)),str(Path(__file__).relative_to(REPO)),*[str(p.relative_to(REPO)) for p in (PREP/'eager_semantic_review_preparation_17041196').glob('*.py')]]
        data=subprocess.check_output(['git','--no-optional-locks','cat-file','--batch'],input=''.join('HEAD:'+p+'\n' for p in paths).encode())
        offset=0
        for path in paths:
            end=data.index(b'\n',offset);header=data[offset:end].split();assert len(header)==3 and header[1]==b'blob', 'Unpublished/nonblob source: '+path
            size=int(header[2]);start=end+1;blob=data[start:start+size];assert data[start+size:start+size+1]==b'\n'
            assert hashlib.sha256(blob).hexdigest()==sha(REPO/path),'Source differs from published commit: '+path
            offset=start+size+1
        assert offset==len(data)
        assets=REPO/activation['node_asset_plan'];assert sha(assets)==activation['node_asset_plan_sha256']=='8a4e0f95d39a288a4d4a4d15ddfcdd83e77138dd809c6565cba1ae6fade0e380'
        batch=CANDIDATE/'paired_pipeline.sbatch.sh';subprocess.run(['bash','-n',batch],check=True)
        exclude='atl1-1-02-014-9-0,atl1-1-02-012-23-0,atl1-1-02-012-2-0'
        command=['sbatch','--parsable','--exclude='+exclude,'--export=ALL,H200_LOCAL_ASSET_PLAN='+str(assets),str(batch),'--preceding-job','17041196']
        record=dict(status='attempt_started_do_not_duplicate',command=command,source_commit=commit,numerical_identity=TARGET,started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),previous_terminal=raw,user_queue_before=queue,requested_GPUs=2,time_max='02:00:00',time_min='01:50:00',excluded_nodes=exclude,exclusion_reason='Retain prior excluded nodes and avoid R46 actual86C thermal-stop node for this next reservation; persistent hardware cause is not proven.',scope='R49 explicit2026profiler and finite module NVTX repair; fresh references and two-H200 real-KV instrumented pilot: stock, eagerGreen132, eagerGreen112 consumer; producer full/eager. Same2distinctC4096 documents/full64 outputs, pinned BF16 model/seed, full64dualHF, positive owned drain/monitor, Nsight context/launch evidence. Clean decoder time, steady serving, SLO goodput and primary energy remain separate gates; preserve all failed and deferred arms. After the paired parent closes, use available time for a fresh C1024 whole/chunk256 physical DRAM/L2 three-pair cohort; both GPUs idle, fresh full64dualHF, thermal/source/closed-monitor gates and20minute reserve required.')
        if sys.argv[1:]==['--check-only']:print(json.dumps(dict(record,status='all_submission_guards_passed_no_submission')));return
        with attempt.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
        try:result=subprocess.run(command,cwd=REPO,text=True,capture_output=True,timeout=60)
        except BaseException as error:record.update(status='submission_uncertain_do_not_duplicate',error=repr(error));save(attempt,record);raise
        record.update(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr);save(attempt,record)
        assert result.returncode==0,'Inspect scheduler before any retry'
        job=result.stdout.strip().split(';')[0];assert job.isdigit()
        record.update(status='submitted',job_id=job,submitted_utc=dt.datetime.now(dt.timezone.utc).isoformat());save(attempt,record);save(HERE/'results/submission.json',record)
        mp=PREP/'results/campaign_progress.json';m=load(mp);assert '17041196' in m['closed_job_ids']
        m['previous_allocation_manifest_state']={k:v for k,v in m.items() if k.startswith('current_')}
        for key in list(m):
            if key.startswith('current_'):m[key]=None
        m.update(updated_utc=record['submitted_utc'],current_job_id=job,next_job_id=job,current_job_state='PENDING',current_state='PENDING',next_job_state='PENDING',current_observed_state='SUBMITTED_PENDING_LIVE_OBSERVATION',current_allocation_active=False,current_allocation_running=False,current_allocated_gpu_count=0,current_requested_GPU_count=2,current_requested_time_max='02:00:00',current_requested_time_min='01:50:00',current_GPU_UUIDs=[],current_gpu_uuids=[],current_uuid_roles={},current_children=[],observer_current_children=[],current_source_frozen=True,current_submitted_source_commit=commit,current_source_identity_expected=TARGET,current_submission=str((HERE/'results/submission.json').relative_to(REPO)),current_launch_preparation=str(CANDIDATE.relative_to(REPO)),current_results='h200/*_job'+job+'_native_functional*',current_expected_root='h200/*_job'+job+'_eager_owner',current_bootstrap='h200/*_job'+job+'_locality_stage',current_stage='queued_no_measurements',current_scope=record['scope'],next_numerical_source_identity=TARGET,next_scheduler_poll_interval_s=300,next_exact_command="timeout 25s squeue -h -j "+job+" -o '%i|%T|%l|%Q|%M|%R'",next_required_action='Observe this single job every300s; verify UUIDs/deadline, explicit profiler, transport, strict reference, source-bound module/kernel coverage and eligible1Kphysical continuation. No duplicate or numerical source changes while pending/running. Review all terminal evidence before qualification.')
        m['next_command']=m['next_exact_command'];m['R49_preparation']=dict(root=str(HERE.relative_to(REPO)),source_commit=commit,numerical_identity=TARGET,job_id=job,submitted=True,GPU_execution=False)
        save(mp,m);print(json.dumps(record))
if __name__=='__main__':main()
