"""Promote the reviewed R49 source after terminal accounting and17strict seals."""
import datetime as dt
import fcntl,hashlib,importlib.util,json,os,shutil,subprocess,sys,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent;PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
CANDIDATE=HERE/'candidate'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def numerical():return {str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
def main():
 assert not sys.argv[1:]
 attempt=HERE/'results/activation_attempt.json';assert not attempt.exists()
 assert not (CANDIDATE/'results/activation.json').exists()
 with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  assert subprocess.check_output(['git','--no-optional-locks','branch','--show-current'],text=True).strip()=='codex/h200-phase01'
  contracts=module('r49_terminal',PREP/'eager_semantic_review_preparation_17041196/contracts.py')
  accounting=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','17041196','-o','JobIDRaw,State,ExitCode'],text=True)
  contracts.terminal(accounting,'17041196')
  assert not subprocess.check_output(['timeout','25s','squeue','-h','-u','jkim4112','-o','%i|%T'],text=True).strip()
  final=load(PREP/'final_handoff_17041196/results/handoff.json')
  assert final['status']=='R48_reviewed_closed_archived' and final['archive_count']==17
  closed=load(PREP/'allocation_closeout_17041196/results/closeout.json')
  assert closed['source_epoch_sealed'] and closed['underlying_strict_archive_count']==16
  pull=load(PREP/'pending_handoff_17041196/results/R49_safe_ff_pull.json')
  assert pull['status']=='completed' and pull['returncode']==0 and pull['cleanup_complete'] and not pull['remaining_pids']
  for ancestor in ('7843c845','f2bc4f90',final['comparison_remote_commit']):subprocess.run(['git','--no-optional-locks','merge-base','--is-ancestor',ancestor,'HEAD'],check=True)
  sealer=module('r49_strict_sealer',PREP/'pipeline_review_16726763/read_phase_provenance.py')
  archiver=module('r49_strict_archive',PREP/'allocation_closeout_16473859/review.py')
  assert len({proof['root'] for proof in final['archives']})==17
  for proof in final['archives']:
   got,_=sealer.seal((REPO/proof['root']).resolve(),archiver);assert got==proof
  source=load(PREP/'eager_module_preparation_17041196/results/source_proposal.json')
  old=load(PREP/'eager_output_launch_17002482/candidate/results/activation.json')
  actual=numerical();assert len(actual)==342 and actual==old['numerical_files']
  assert source['canonical_source_identity']==old['numerical_identity']
  assert source['numerical_file_count']==345
  assert hashlib.sha256(json.dumps(source['numerical_files'],sort_keys=True).encode()).hexdigest()==source['numerical_identity']
  replacements={('configs/' if Path(p).suffix=='.json' else 'scripts/')+Path(p).name:REPO/p for p in source['candidate_files']}
  assert len(replacements)==8
  assert {name for name in set(actual)|set(source['numerical_files']) if actual.get(name)!=source['numerical_files'].get(name)}==set(replacements)
  for name,path in replacements.items():assert sha(path)==source['numerical_files'][name]
  private={p.name:sha(p) for p in CANDIDATE.iterdir() if p.suffix in ('.py','.sh')}
  assert len(private)==5 and private==load(HERE/'results/private_source_proposal.json')['orchestration_files']
  preview=load(HERE/'results/source_preview.json');assert preview['status']=='six_actual_no_GPU_source_admission_cases_passed'
  assert preview['entrypoint_sha256']==private['allocation_entrypoint.py']
  assert load(HERE/'results/owner_six_CPU_guards.json')['status']=='passed'
  assert load(PREP/'eager_semantic_review_preparation_17041196/results/reader_33_CPU_guards.json')['status']=='passed'
  subprocess.run(['bash','-n',CANDIDATE/'paired_pipeline.sbatch.sh'],check=True)
  state=dict(status='activation_started_no_GPU',preceding_job='17041196',strict_archives_verified=17,
   numerical_identity=source['numerical_identity'],changed_files=list(replacements),GPU_execution=False,submission_attempted=False,
   started_utc=dt.datetime.now(dt.timezone.utc).isoformat())
  with attempt.open('x') as stream:json.dump(state,stream,indent=2);stream.write('\n')
  try:
   for name,path in replacements.items():shutil.copyfile(path,REPO/name)
   assert numerical()==source['numerical_files']
   declaration=dict(status='activated_for_future_submission',preceding_job='17041196',numerical_files=source['numerical_files'],
    numerical_identity=source['numerical_identity'],orchestration_files=private,activation_script_sha256=sha(__file__),
    node_asset_plan='h200/20261129_locality_launch_preparation/results/node_asset_plan.json',
    node_asset_plan_sha256='8a4e0f95d39a288a4d4a4d15ddfcdd83e77138dd809c6565cba1ae6fade0e380',
    preceding_closeout_sha256=sha(PREP/'allocation_closeout_17041196/results/closeout.json'),
    activated_utc=dt.datetime.now(dt.timezone.utc).isoformat())
   (CANDIDATE/'results').mkdir();save(CANDIDATE/'results/activation.json',declaration)
   env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',H200_LOCAL_ASSET_PLAN=str(REPO/declaration['node_asset_plan']))
   checked=subprocess.run([sys.executable,'-B',CANDIDATE/'allocation_entrypoint.py','--verify-source-only'],env=env,capture_output=True,text=True,timeout=90)
   (HERE/'logs/activated_source_only.log').write_text(checked.stdout+checked.stderr);assert checked.returncode==0
   state.update(status='activated_exact_source_verified_no_GPU_not_submitted',numerical_file_count=345,private_files=private,source_only_verification_returncode=0)
  except BaseException as error:
   state.update(status='partial_activation_preserved_no_submission',error=repr(error),traceback=traceback.format_exc());raise
  finally:save(attempt,state)
  print(json.dumps({k:v for k,v in state.items() if k!='private_files'}))
if __name__=='__main__':main()
