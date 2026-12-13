"""Promote protocol-v2 only after37old seals and exact CPU/source admissions."""
from pathlib import Path
import datetime as dt,fcntl,hashlib,importlib.util,json,os,shutil,subprocess,sys,traceback
HERE=Path(__file__).resolve().parent;PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir());CANDIDATE=HERE/'candidate'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def module(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def numerical():return {str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
def main():
 assert not sys.argv[1:]
 attempt=HERE/'results/activation_attempt.json';assert not attempt.exists() and not (CANDIDATE/'results/activation.json').exists()
 with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  assert subprocess.check_output(['git','--no-optional-locks','branch','--show-current'],text=True).strip()=='codex/h200-phase01'
  contracts=module('R50_terminal',PREP/'outer_forward_review_preparation_17061439/contracts.py')
  raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','17061439','-o','JobIDRaw,State,ExitCode'],text=True);contracts.terminal(raw,'17061439')
  assert not subprocess.check_output(['timeout','25s','squeue','-h','-u','jkim4112','-o','%i|%T'],text=True).strip()
  final=load(PREP/'final_handoff_17061439/results/handoff.json');assert final['status']=='R49_reviewed_closed_archived' and final['archive_count']==37
  closed=load(PREP/'allocation_closeout_17061439/results/closeout.json');assert closed['source_epoch_sealed'] and closed['underlying_strict_archive_count']==36
  pull=load(HERE/'results/safe_ff_pull_v2.json');assert pull['status']=='completed' and pull['returncode']==0 and pull['cleanup_complete'] and not pull['remaining_pids']
  for ancestor in ('7843c845','f2bc4f90',final['comparison_remote_commit']):subprocess.run(['git','--no-optional-locks','merge-base','--is-ancestor',ancestor,'HEAD'],check=True)
  sealer=module('R50_sealer',PREP/'pipeline_review_16726763/read_phase_provenance.py');checker=module('R50_archive',PREP/'allocation_closeout_16473859/review.py')
  assert len({p['root'] for p in final['archives']})==37
  for proof in final['archives']:
   got,_=sealer.seal((REPO/proof['root']).resolve(),checker);assert got==proof
  source=load(HERE/'results/source_proposal.json');old=load(PREP/'eager_module_launch_preparation_17041196/candidate/results/activation.json')
  actual=numerical();assert len(actual)==345 and actual==old['numerical_files']
  assert source['preceding_numerical_identity']==old['numerical_identity']
  files=source['numerical_files'];assert len(files)==345 and hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()==source['numerical_identity']
  changes={n for n in set(actual)|set(files) if actual.get(n)!=files.get(n)};assert len(changes)==5 and changes==set(source['changed_files'])
  for name in changes:assert sha(HERE/'numerical'/name)==files[name]
  private={p.name:sha(p) for p in CANDIDATE.iterdir() if p.suffix in ('.py','.sh')};assert len(private)==5 and private==source['orchestration_files']
  preview=load(HERE/'results/source_preview.json')
  assert preview['status']=='six_actual_no_GPU_source_admission_cases_passed' and preview['numerical_identity']==source['numerical_identity']
  assert preview['entrypoint_sha256']==private['allocation_entrypoint.py']
  assert load(HERE/'results/owner_six_CPU_guards.json')['status']=='passed'
  outer=load(PREP/'outer_forward_repair_preparation_17061439/results/cpu_suite_closed.json');assert outer['tests']==9 and outer['returncode']==0 and outer['cleanup']['cleanup_complete']
  assert files['scripts/h200_finite_eager_semantics.py']==sha(PREP/'outer_forward_repair_preparation_17061439/candidate/h200_finite_eager_semantics.py')
  imported=load(PREP/'prefill_import_repair_preparation_17061439/results/proposal.json');assert private['prefill1k.py']==imported['candidate_sha256']
  assert load(PREP/'prefill_import_repair_preparation_17061439/results/verification.json')['tests']==3
  assert load(PREP/'outer_forward_review_preparation_17061439/results/CPU_guards.json')['status']=='passed'
  assert load(PREP/'outer_forward_owner_recovery_preparation_17061439/results/CPU_guards.json')['status']=='passed'
  subprocess.run(['bash','-n',CANDIDATE/'paired_pipeline.sbatch.sh'],check=True)
  state=dict(status='activation_started_no_GPU',preceding_job='17061439',strict_archives_verified=37,numerical_identity=source['numerical_identity'],changed_files=sorted(changes),GPU_execution=False,submission_attempted=False,started_utc=dt.datetime.now(dt.timezone.utc).isoformat())
  with attempt.open('x') as f:json.dump(state,f,indent=2);f.write('\n')
  try:
   for name in changes:shutil.copyfile(HERE/'numerical'/name,REPO/name)
   assert numerical()==files
   declaration=dict(status='activated_for_future_submission',preceding_job='17061439',numerical_files=files,numerical_identity=source['numerical_identity'],orchestration_files=private,activation_script_sha256=sha(__file__),node_asset_plan='h200/20261129_locality_launch_preparation/results/node_asset_plan.json',node_asset_plan_sha256='8a4e0f95d39a288a4d4a4d15ddfcdd83e77138dd809c6565cba1ae6fade0e380',preceding_closeout_sha256=sha(PREP/'allocation_closeout_17061439/results/closeout.json'),activated_utc=dt.datetime.now(dt.timezone.utc).isoformat())
   (CANDIDATE/'results').mkdir();save(CANDIDATE/'results/activation.json',declaration)
   env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',H200_LOCAL_ASSET_PLAN=str(REPO/declaration['node_asset_plan']))
   result=subprocess.run([sys.executable,'-B',str(CANDIDATE/'allocation_entrypoint.py'),'--verify-source-only'],env=env,capture_output=True,text=True,timeout=90)
   (HERE/'logs/activated_source_only.log').write_text(result.stdout+result.stderr);assert result.returncode==0
   state.update(status='activated_exact_source_verified_no_GPU_not_submitted',numerical_file_count=345,private_files=private,source_only_verification_returncode=0)
  except BaseException as error:state.update(status='partial_activation_preserved_no_submission',error=repr(error),traceback=traceback.format_exc());raise
  finally:save(attempt,state)
  print(json.dumps({k:v for k,v in state.items() if k!='private_files'}))
if __name__=='__main__':main()
