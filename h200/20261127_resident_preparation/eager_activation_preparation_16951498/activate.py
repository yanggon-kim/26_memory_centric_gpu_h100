"""Promote the reviewed eager-worker source only after sealed R46 closeout."""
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
BASE='576bc1e7fc78ba6a93f61abc36f10ccd830ac19e78405cb91f5872030c346af6'
TARGET='be6e5dea085bc5ef69b4a696b0c0c52de655d53f14d71a363b1ac026b297f982'
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def numerical():return {str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def main():
    assert not sys.argv[1:]
    assert not (HERE/'results/activation_attempt.json').exists()
    candidate=PREP/'eager_launch_preparation_16951498/candidate'
    assert not (candidate/'results/activation.json').exists()
    with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert subprocess.check_output(['git','--no-optional-locks','branch','--show-current'],text=True).strip()=='codex/h200-phase01'
        raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','16951498','-o','JobIDRaw,State,ExitCode'],text=True)
        rows=[r.split('|') for r in raw.splitlines() if r.strip()]
        assert len(rows)==4 and {r[0] for r in rows}=={'16951498','16951498.batch','16951498.extern','16951498.0'}
        assert all(r[1:3]==['COMPLETED','0:0'] for r in rows)
        queue=subprocess.check_output(['timeout','25s','squeue','-h','-u','jkim4112','-o','%i|%T'],text=True)
        assert not queue.strip(), 'Preserve every active or queued allocation'
        closed=load(PREP/'allocation_closeout_16951498/results/closeout.json')
        final=load(PREP/'results/R46_final_handoff.json')
        pull=load(PREP/'results/R46_safe_ff_pull.json')
        assert closed['status']=='reviewed_closed' and closed['all_nine_archives_verified'] and closed['source_epoch_sealed']
        assert final['status']=='R46_reviewed_closed_archived_remote_verified' and final['strict_archive_count']==10
        assert pull['status']=='completed' and pull['returncode']==0 and pull['cleanup_complete'] and not pull['remaining_pids']
        for ancestor in ('7843c845','f2bc4f90',final['remote_commit']):subprocess.run(['git','--no-optional-locks','merge-base','--is-ancestor',ancestor,'HEAD'],check=True)
        seal=module('R47_activation_seal',PREP/'pipeline_review_16726763/read_phase_provenance.py').seal
        arch=module('R47_activation_archive',PREP/'allocation_closeout_16473859/review.py')
        proofs=closed['archives']+closed['completed_unit_archives']+[final['closeout_archive']]
        assert len({p['root'] for p in proofs})==10
        for proof in proofs:
            got,_=seal(REPO/proof['root'],arch)
            assert got['archive_sha256']==proof['archive_sha256'] and got['manifest_sha256']==proof['manifest_sha256']
        preview_root=PREP/'eager_source_preview_16951498'
        seal(preview_root,arch)
        preview=load(preview_root/'results/preview.json')
        assert preview['status']=='CPU_assembled_source_interfaces_and_legacy_tests_passed_not_activated'
        assert preview['total_legacy_CPU_tests']==25 and preview['canonical339andprivate21_unchanged']
        assert preview['future_numerical_identity']==TARGET
        old=load(PREP/'compiler_cache32K_preparation_16915213/candidate/results/activation.json')
        actual=numerical();assert len(actual)==339 and actual==old['numerical_files']
        assert hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()==BASE
        assert all(sha(PREP/'compiler_cache32K_preparation_16915213/candidate'/name)==value for name,value in old['orchestration_files'].items())
        proposal_path=PREP/'eager_launch_preparation_16951498/results/source_declaration_draft.json'
        proposal=load(proposal_path);assert proposal['status']=='draft_not_activated_not_submitted'
        assert proposal['preceding_job']=='16951498' and proposal['numerical_identity']==TARGET
        assert len(proposal['numerical_files'])==342
        assert hashlib.sha256(json.dumps(proposal['numerical_files'],sort_keys=True).encode()).hexdigest()==TARGET
        sources=load(PREP/'eager_owner_preparation_16951498/results/prospective_sources.json')
        assert sources['numerical_files']==proposal['numerical_files']
        overrides={row['destination']:row for row in sources['files']};assert len(overrides)==11
        private={str(p.relative_to(candidate)):sha(p) for p in candidate.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh')}
        assert len(private)==3 and private==proposal['orchestration_files']
        for name,value in proposal['numerical_files'].items():assert sha(preview_root/'future_repository'/name)==value
        for name,value in private.items():assert sha(preview_root/'future_orchestration'/name)==value
        assert not load(PREP/'eager_tokenizer_preflight_16951498/results/preflight.json')['CUDA_initialized']
        for row in overrides.values():assert sha(REPO/row['source'])==proposal['numerical_files'][row['destination']]
        (HERE/'results').mkdir(exist_ok=True);(HERE/'analysis').mkdir(exist_ok=True)
        state=dict(status='activation_started_no_GPU',observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),previous_identity=BASE,numerical_identity=TARGET,changed_files=sorted(overrides),preceding_job='16951498',accounting=raw,strict_archives_verified=10,assembled_preview_seal_verified=True,source_proposal_sha256=sha(proposal_path),GPU_execution=False,submission_attempted=False,source_published=False,selection='Two-H200 stock/eagerGreen132/eagerGreen112 real-KV functional worker comparison after qualified32K traffic. Existing eager curve retained; clean timing/serving qualification separate.')
        attempt=HERE/'results/activation_attempt.json'
        with attempt.open('x') as f:json.dump(state,f,indent=2);f.write('\n')
        try:
            for name in sorted(overrides):
                target=REPO/name;target.parent.mkdir(parents=True,exist_ok=True)
                if name in actual:assert sha(target)==actual[name]
                else:assert not target.exists()
                shutil.copyfile(preview_root/'future_repository'/name,target)
                assert sha(target)==proposal['numerical_files'][name]
            assert numerical()==proposal['numerical_files']
            declaration=dict(proposal,status='activated_for_future_submission',activated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),activation_script_sha256=sha(__file__),preceding_closeout=str(PREP/'allocation_closeout_16951498/results/closeout.json'),preceding_closeout_sha256=sha(PREP/'allocation_closeout_16951498/results/closeout.json'),GPU_execution=False,submission_attempted=False)
            (candidate/'results').mkdir(exist_ok=True)
            with (candidate/'results/activation.json').open('x') as f:json.dump(declaration,f,indent=2);f.write('\n')
            env=dict(os.environ,H200_LOCAL_ASSET_PLAN=str(REPO/proposal['node_asset_plan']),CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
            result=subprocess.run([sys.executable,'-B',candidate/'allocation_entrypoint.py','--verify-source-only'],env=env,capture_output=True,text=True,timeout=90)
            (HERE/'results/source_only_verification.log').write_text(result.stdout+result.stderr)
            assert result.returncode==0
            state.update(status='activated_exact_source_verified_no_GPU_not_submitted',private_files=private,numerical_files=342,source_only_verification_returncode=0)
        except BaseException as error:
            state.update(status='partial_activation_preserved_no_submission',error=repr(error),traceback=traceback.format_exc());raise
        finally:attempt.write_text(json.dumps(state,indent=2)+'\n')
        (HERE/'analysis/report.md').write_text('# R47 eager worker source activation\n\nAfter exact terminal accounting,10strict sealed R46 archives, safe ff-only pull,25assembled CPU regressions and pinned-tokenizer admission, promoted11declared candidate overrides. Exact342numerical/3private source declaration and no-GPU owner entrypoint source-only verification passed. No GPU execution or submission occurred. Scientific qualification remains separate.\n')
        print(json.dumps({k:state[k] for k in ('status','numerical_identity','numerical_files','GPU_execution','submission_attempted')}))
if __name__=='__main__':main()
