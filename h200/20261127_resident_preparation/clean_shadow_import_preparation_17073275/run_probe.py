"""One-shot isolated source assembly; no campaign activation or submission."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time

HERE=Path(__file__).resolve().parent;PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text())
def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')

output=HERE/'results/joint_import.json';assert not output.exists()
active_path=PREP/'outer_forward_launch_preparation_17061439/candidate/results/activation.json'
active=load(active_path);proposal_path=PREP/'owner_integration_preparation_17073275/results/source_preview.json'
proposal=load(proposal_path)
assert len(active['numerical_files'])==345 and len(active['orchestration_files'])==5
assert proposal['numerical_files']==353 and proposal['private_files']==5
def pending_unchanged():
    assert all(sha(REPO/name)==digest for name,digest in active['numerical_files'].items())
    assert all(sha(active_path.parent.parent/name)==digest for name,digest in active['orchestration_files'].items())
pending_unchanged()
assert all(sha(Path(path))==digest for path,digest in proposal['source_sha256'].items())
future_private=PREP/'owner_integration_preparation_17073275/private'
assert all(sha(future_private/name)==digest for name,digest in proposal['private_sha256'].items())
state=dict(status='assembling_isolated_CPU_import_probe',observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    proposal_sha256=sha(proposal_path),proposed_identity=proposal['proposed_identity'],
    pending_identity=active['numerical_identity'],GPU_execution=False,source_activated=False,submitted_jobs=0,
    script_sha256={name:sha(HERE/name) for name in ('run_probe.py','probe.py')})
write(output,state);started=time.monotonic()
try:
    with tempfile.TemporaryDirectory(prefix='joint_import_',dir=HERE/'results') as folder:
        shadow=Path(folder);(shadow/'.git').mkdir()
        for name in active['numerical_files']:
            target=shadow/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(REPO/name,target)
        for source in proposal['source_sha256']:
            path=Path(source);shutil.copyfile(path,shadow/'scripts'/path.name)
        private=shadow/'h200/staged_owner/private';private.mkdir(parents=True)
        for name in proposal['private_sha256']:shutil.copyfile(future_private/name,private/name)
        actual={str(p.relative_to(shadow)):sha(p) for directory in ('scripts','configs','patches') for p in (shadow/directory).rglob('*')
            if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
        assert actual==proposal['numerical_sha256'] and len(actual)==353
        assert {p.name:sha(p) for p in private.iterdir()}==proposal['private_sha256']
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
        for name in ('SLURM_JOB_ID','H200_SESSION_CONFIG','PYTHONPATH','PYTHONHOME','H200_LOCAL_RUNTIME_PYTHON'):env.pop(name,None)
        command=['/storage/scratch1/6/jkim4112/envs/h200_priority_20261125/bin/python','-B',str(HERE/'probe.py'),str(shadow)]
        result=subprocess.run(command,cwd=shadow,env=env,capture_output=True,text=True,timeout=60)
        state.update(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,numerical_files=len(actual),private_files=len(proposal['private_sha256']))
        write(output,state)
        assert result.returncode==0,(result.stdout,result.stderr)
        evidence=json.loads(result.stdout);assert evidence['status']=='isolated_joint_import_and_phase_checks_passed'
        state.update(status='isolated_joint_import_passed_GPU_validation_pending',evidence=evidence)
except BaseException as error:
    state.update(status='isolated_joint_import_rejected',error=repr(error));raise
finally:
    pending_unchanged()
    state.update(pending_source_unchanged=True,temporary_shadow_removed=True,elapsed_s=time.monotonic()-started)
    write(output,state)
print(json.dumps({key:state[key] for key in ('status','returncode','numerical_files','private_files','pending_source_unchanged','GPU_execution','source_activated','submitted_jobs','elapsed_s')}))
