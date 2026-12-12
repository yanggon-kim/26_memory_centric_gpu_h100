"""Complete the recorded partial activation by pinning its actual predecessor."""
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def module(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def main():
    result_path=HERE/'results/activation_completion.json';assert not result_path.exists()
    old=load(HERE/'results/activation_attempt.json')
    assert old['status']=='partial_activation_preserved_no_submission' and old['submission_attempted'] is False
    candidate=PREP/'eager_output_launch_17002482/candidate'
    proposal_path=candidate.parent/'results/source_declaration_draft.json'
    declaration_path=candidate/'results/activation.json';decl=load(declaration_path)
    assert decl['preceding_job']=='17002482' and decl['numerical_identity']==old['numerical_identity']
    contracts=module('r48_complete_terminal',PREP/'eager_terminal_review_preparation_16951498/contracts.py')
    contracts.terminal(subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','17002482','-o','JobIDRaw,State,ExitCode'],text=True),'17002482')
    assert not subprocess.check_output(['timeout','25s','squeue','-h','-u','jkim4112','-o','%i|%T'],text=True).strip()
    actual={str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    assert actual==decl['numerical_files'] and len(actual)==342
    assert hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()==old['numerical_identity']
    entry=candidate/'allocation_entrypoint.py';text=entry.read_text()
    before="assert declaration['preceding_job']=='16951498'"
    assert text.count(before)==1
    assert sha(entry)==decl['orchestration_files']['allocation_entrypoint.py']
    historical=HERE/'historical_private_predecessor';historical.mkdir(exist_ok=False)
    shutil.copyfile(entry,historical/'allocation_entrypoint.py')
    shutil.copyfile(declaration_path,HERE/'results/partial_activation_declaration.json')
    shutil.copyfile(proposal_path,HERE/'results/partial_source_declaration_draft.json')
    entry.write_text(text.replace(before,"assert declaration['preceding_job']=='17002482'"))
    private={str(p.relative_to(candidate)):sha(p) for p in candidate.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh')}
    assert len(private)==3
    proposal=load(proposal_path);proposal['orchestration_files']=private
    proposal_path.write_text(json.dumps(proposal,indent=2)+'\n')
    decl.update(orchestration_files=private,activation_completion_script_sha256=sha(__file__),
        predecessor_guard='Exactly17002482; all4terminal states and14strict archives required by activation/closeout.')
    declaration_path.write_text(json.dumps(decl,indent=2)+'\n')
    env=dict(os.environ,H200_LOCAL_ASSET_PLAN=str(REPO/decl['node_asset_plan']),CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
    run=subprocess.run([sys.executable,'-B',entry,'--verify-source-only'],env=env,capture_output=True,text=True,timeout=90)
    (HERE/'results/source_only_completion.log').write_text(run.stdout+run.stderr)
    assert run.returncode==0
    state=dict(status='activated_exact_source_verified_no_GPU_not_submitted',
        observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),numerical_identity=decl['numerical_identity'],
        numerical_files=342,private_files=private,source_only_verification_returncode=0,
        original_partial_attempt_sha256=sha(HERE/'results/activation_attempt.json'),
        GPU_execution=False,submission_attempted=False,preceding_job='17002482')
    with result_path.open('x') as f:json.dump(state,f,indent=2);f.write('\n')
    (HERE/'analysis/report.md').write_text('# R48 source activation completion\n\nR47all4terminal/14strict seals, safe ff-only pull and10CPUtests preceded activation. One numerical repair creates exclusive actor output after unchanged guards. Source-only admission caught stale private predecessor16951498; original partial attempt/declaration/entrypoint retained. Private guard now requires exactly17002482. Actual source-only check passes342numerical/3private; no GPU work or submission. Runtime correctness/drain/monitor/kernel review remains mandatory.\n')
    print(json.dumps({k:state[k] for k in ['status','numerical_identity','numerical_files']}))
if __name__=='__main__':main()
