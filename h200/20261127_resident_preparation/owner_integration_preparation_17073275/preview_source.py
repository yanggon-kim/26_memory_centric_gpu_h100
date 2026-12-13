"""Isolated CPU assembly/source-only smoke; never campaign activation."""
from pathlib import Path
import datetime,hashlib,json,os,shutil,subprocess,tempfile,time
HERE=Path(__file__).resolve().parent;PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,value):Path(p).write_text(json.dumps(value,indent=2)+'\n')
active_path=PREP/'outer_forward_launch_preparation_17061439/candidate/results/activation.json'
active=json.loads(active_path.read_text());assert len(active['numerical_files'])==345
sources={}
for name in ('h200_eager_worker_host_role.py','worker_host_clock.py','closed_finite_proof.py','h200_actor_completion.py','h200_session.py'):
 sources['scripts/'+name]=PREP/'native_clean_lifecycle_preparation_17073275/candidate'/name
for name,preparation in (
 ('h200_eager_worker_host_campaign.py','clean_controller_preparation_17073275'),
 ('h200_review_eager_worker_host.py','clean_reader_preparation_17073275'),
 ('h200_eager_worker_host_quant.py','clean_quant_preparation_17073275'),
 ('h200_review_eager_worker_quant.py','clean_quant_preparation_17073275'),
 ('h200_closed_worker_admission.py','closed_owner_preparation_17073275')):
 sources['scripts/'+name]=PREP/preparation/'candidate'/name
assert all(sha(REPO/name)==digest for name,digest in active['numerical_files'].items())
private_old=active_path.parent.parent
assert all(sha(private_old/name)==digest for name,digest in active['orchestration_files'].items())
output=HERE/'results/source_preview.json';assert not output.exists()
started=time.monotonic()
with tempfile.TemporaryDirectory(prefix='source_preview_',dir=HERE/'results') as folder:
 shadow=Path(folder);(shadow/'.git').mkdir()
 for name in active['numerical_files']:
  target=shadow/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(REPO/name,target)
 for name,source in sources.items():shutil.copyfile(source,shadow/name)
 private=shadow/'h200/staged_owner/private';(private/'results').mkdir(parents=True)
 for source in (HERE/'private').glob('*'):
  if source.suffix in ('.py','.sh'):shutil.copyfile(source,private/source.name)
 actual={str(p.relative_to(shadow)):sha(p) for folder in ('scripts','configs','patches') for p in (shadow/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
 code={str(p.relative_to(private)):sha(p) for p in private.rglob('*') if p.is_file() and p.suffix in ('.py','.sh')}
 assert len(actual)==353 and len(code)==5
 identity=hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()
 declaration=dict(status='activated_for_future_submission',preceding_job='17073275',numerical_files=actual,numerical_identity=identity,orchestration_files=code)
 write(private/'results/activation.json',declaration)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',H200_LOCAL_ASSET_PLAN=str(PREP/'../20261129_locality_launch_preparation/results/node_asset_plan.json'))
 env['H200_LOCAL_ASSET_PLAN']=str(REPO/'h200/20261129_locality_launch_preparation/results/node_asset_plan.json')
 for key in ('SLURM_JOB_ID','H200_SESSION_CONFIG','PYTHONPATH','PYTHONHOME'):env.pop(key,None)
 command=['/storage/scratch1/6/jkim4112/envs/h200_priority_20261125/bin/python','-B',str(private/'allocation_entrypoint.py'),'--verify-source-only']
 result=subprocess.run(command,cwd=shadow,env=env,capture_output=True,text=True,timeout=60)
 state=dict(classification='Isolated CPU source assembly only; artificial shadow declaration is not campaign activation',actual_canonical_activated=False,GPU_execution=False,submitted_jobs=0,
  observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,
  numerical_files=len(actual),private_files=len(code),proposed_identity=identity,actual_pending_identity=active['numerical_identity'],
  source_sha256={str(p):sha(p) for p in sources.values()},private_sha256=code,numerical_sha256=actual,elapsed_s=time.monotonic()-started)
 write(output,state)
 assert result.returncode==0,(result.stdout,result.stderr)
 parsed=json.loads(result.stdout);assert parsed['status']=='activated_source_verified_no_GPU_work' and parsed['numerical_identity']==identity
assert all(sha(REPO/name)==digest for name,digest in active['numerical_files'].items())
assert all(sha(private_old/name)==digest for name,digest in active['orchestration_files'].items())
state.update(temporary_shadow_removed=True,pending_source_unchanged=True);write(output,state)
print(json.dumps({key:state[key] for key in ('returncode','numerical_files','private_files','actual_canonical_activated','GPU_execution','temporary_shadow_removed','pending_source_unchanged','elapsed_s')}))
