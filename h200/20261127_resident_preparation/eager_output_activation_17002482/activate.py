"""Promote the one-file R47 repair after fourteen sealed terminal units."""
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
BASE='be6e5dea085bc5ef69b4a696b0c0c52de655d53f14d71a363b1ac026b297f982'
TARGET='b4fa6089376328d0383d1b492dcd3d50b9120fd61c85048a9ac0b7a7f6ab6a6a'
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def numerical():return {str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def main():
    assert not sys.argv[1:]
    attempt=HERE/'results/activation_attempt.json';assert not attempt.exists()
    candidate=PREP/'eager_output_launch_17002482/candidate';assert not (candidate/'results/activation.json').exists()
    with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert subprocess.check_output(['git','--no-optional-locks','branch','--show-current'],text=True).strip()=='codex/h200-phase01'
        raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','17002482','-o','JobIDRaw,State,ExitCode'],text=True)
        contracts=module('r48_terminal',PREP/'eager_terminal_review_preparation_16951498/contracts.py');contracts.terminal(raw,'17002482')
        assert not subprocess.check_output(['timeout','25s','squeue','-h','-u','jkim4112','-o','%i|%T'],text=True).strip()
        final=load(PREP/'results/R47_final_handoff.json');closed=load(PREP/'allocation_closeout_17002482/results/closeout.json')
        assert final['status']=='R47_reviewed_closed_archived_remote_verified' and final['strict_archive_count']==14
        assert closed['status']=='reviewed_closed' and closed['all_thirteen_underlying_archives_verified'] and closed['source_epoch_sealed']
        pull=load(PREP/'results/R47_safe_ff_pull.json');assert pull['status']=='completed' and pull['returncode']==0 and pull['cleanup_complete'] and not pull['remaining_pids']
        for ancestor in ('7843c845','f2bc4f90',final['remote_commit']):subprocess.run(['git','--no-optional-locks','merge-base','--is-ancestor',ancestor,'HEAD'],check=True)
        seal=module('r48_sealer',PREP/'pipeline_review_16726763/read_phase_provenance.py').seal
        arch=module('r48_archive',PREP/'allocation_closeout_16473859/review.py')
        proofs=final['underlying_archives']+[final['closeout_archive']]
        assert len({p['root'] for p in proofs})==14
        for proof in proofs:
            got,_=seal((REPO/proof['root']).resolve(),arch);assert got==proof
        old=load(PREP/'eager_launch_preparation_16951498/candidate/results/activation.json')
        actual=numerical();assert len(actual)==342 and actual==old['numerical_files']
        assert hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()==BASE
        proposal=load(candidate.parent/'results/source_declaration_draft.json')
        assert proposal['status']=='draft_not_activated_not_submitted' and proposal['preceding_job']=='17002482'
        assert proposal['numerical_identity']==TARGET and len(proposal['numerical_files'])==342
        assert hashlib.sha256(json.dumps(proposal['numerical_files'],sort_keys=True).encode()).hexdigest()==TARGET
        changed=[name for name in actual if actual[name]!=proposal['numerical_files'][name]]
        assert changed==['scripts/h200_eager_native_capture.py']
        repair=PREP/'eager_output_repair_17002482'
        assert load(repair/'results/regression.json')['status']=='original_regression_reproduced_candidate_four_tests_passed'
        assert load(HERE/'results/lifecycle.json')['tests']==6
        source=REPO/proposal['repair_source'];assert sha(source)==proposal['repair_source_sha256']==proposal['numerical_files'][changed[0]]
        private={str(p.relative_to(candidate)):sha(p) for p in candidate.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh')}
        assert len(private)==3 and private==proposal['orchestration_files']
        subprocess.run(['bash','-n',candidate/'paired_pipeline.sbatch.sh'],check=True)
        state=dict(status='activation_started_no_GPU',observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            previous_identity=BASE,numerical_identity=TARGET,changed_files=changed,preceding_job='17002482',
            strict_archives_verified=14,CPU_tests=10,GPU_execution=False,submission_attempted=False)
        with attempt.open('x') as f:json.dump(state,f,indent=2);f.write('\n')
        try:
            shutil.copyfile(source,REPO/changed[0]);assert numerical()==proposal['numerical_files']
            declaration=dict(proposal,status='activated_for_future_submission',activated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                activation_script_sha256=sha(__file__),preceding_closeout=str(PREP/'allocation_closeout_17002482/results/closeout.json'),
                preceding_closeout_sha256=sha(PREP/'allocation_closeout_17002482/results/closeout.json'))
            (candidate/'results').mkdir(exist_ok=False)
            with (candidate/'results/activation.json').open('x') as f:json.dump(declaration,f,indent=2);f.write('\n')
            env=dict(os.environ,H200_LOCAL_ASSET_PLAN=str(REPO/proposal['node_asset_plan']),CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
            result=subprocess.run([sys.executable,'-B',candidate/'allocation_entrypoint.py','--verify-source-only'],env=env,capture_output=True,text=True,timeout=90)
            (HERE/'results/source_only_verification.log').write_text(result.stdout+result.stderr);assert result.returncode==0
            state.update(status='activated_exact_source_verified_no_GPU_not_submitted',numerical_files=342,private_files=private,source_only_verification_returncode=0)
        except BaseException as error:
            state.update(status='partial_activation_preserved_no_submission',error=repr(error),traceback=traceback.format_exc());raise
        finally:attempt.write_text(json.dumps(state,indent=2)+'\n')
        (HERE/'analysis/report.md').write_text('# R48 eager capture output admission activation\n\nAfter all4R47terminal states,14strict seals, remote closeout and safe ff-only pull, promoted exactly one numerical file: exclusive output mkdir after unchanged wrapper guards.342numerical/3private declaration and actual no-GPU source-only entrypoint passed. Original regression reproduced;4entrypoint and6lifecycle CPU tests passed. Fresh GPU references, actor/drain/monitor/output/Nsight context review remain mandatory. No GPU result or submission is claimed.\n')
        print(json.dumps({k:state[k] for k in ['status','numerical_identity','numerical_files','GPU_execution']}))
if __name__=='__main__':main()
