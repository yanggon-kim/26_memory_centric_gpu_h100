"""Exercise the actual private no-GPU entrypoint on exact proposed source bytes."""
import ast,hashlib,json,os,shutil,subprocess,tempfile,time
from pathlib import Path
BASE=Path(__file__).resolve().parent
REPO=next(p for p in BASE.parents if (p/'.git').is_dir())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2)+'\n')
def main():
 proposal=json.loads((BASE.parent/'eager_module_preparation_17041196/results/source_proposal.json').read_text())
 private=json.loads((BASE/'results/private_source_proposal.json').read_text())
 replacements={('configs/' if Path(p).suffix=='.json' else 'scripts/')+Path(p).name:REPO/p for p in proposal['candidate_files']}
 started=time.monotonic();results=[]
 with tempfile.TemporaryDirectory(prefix='h200_R49_source_preview_') as directory:
  root=Path(directory);(root/'.git').mkdir()
  for relative,digest in proposal['numerical_files'].items():
   source=replacements.get(relative,REPO/relative)
   assert sha(source)==digest
   target=root/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
  capsule=root/'capsule';capsule.mkdir()
  for name,digest in private['orchestration_files'].items():
   source=BASE/'candidate'/name;assert sha(source)==digest
   shutil.copyfile(source,capsule/name)
   if source.suffix=='.py':ast.parse(source.read_text())
  declaration=dict(status='activated_for_future_submission',preceding_job='17041196',
   numerical_files=proposal['numerical_files'],numerical_identity=proposal['numerical_identity'],
   orchestration_files=private['orchestration_files'],scope='Temporary preview only; canonical source not activated')
  write(capsule/'results/activation.json',declaration)
  env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',
   H200_LOCAL_ASSET_PLAN=str(REPO/'h200/20261129_locality_launch_preparation/results/node_asset_plan.json'))
  command=['/usr/bin/python3','-B',str(capsule/'allocation_entrypoint.py'),'--verify-source-only']
  def check(label,expected):
   run=subprocess.run(command,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=45)
   assert (run.returncode==0)==expected,(label,run.stdout)
   results.append(dict(case=label,returncode=run.returncode,expected_admitted=expected,output=run.stdout))
  check('exact345_numerical_plus5private',True)
  target=root/'scripts/h200_prefill_replay.py';saved=target.read_bytes();target.write_bytes(saved+b'\n# altered\n')
  check('reject_altered_numerical_source_before_GPU_work',False);target.write_bytes(saved)
  target=capsule/'prefill1k.py';saved=target.read_bytes();target.write_bytes(saved+b'\n# altered\n')
  check('reject_altered_private_continuation_before_GPU_work',False);target.write_bytes(saved)
  declaration['preceding_job']='17002482';write(capsule/'results/activation.json',declaration)
  check('reject_stale_allocation_lineage',False)
  declaration['preceding_job']='17041196';write(capsule/'results/activation.json',declaration)
  extra=capsule/'untracked_driver.py';extra.write_text('raise RuntimeError()\n')
  check('reject_undeclared_private_driver',False);extra.unlink()
  env['H200_LOCAL_ASSET_PLAN']=str(root/'missing_assets.json')
  check('reject_missing_asset_plan_before_GPU_work',False)
 result=dict(status='six_actual_no_GPU_source_admission_cases_passed',numerical_identity=proposal['numerical_identity'],
  numerical_files=345,private_files=5,cases=results,elapsed_s=time.monotonic()-started,
  entrypoint_sha256=private['orchestration_files']['allocation_entrypoint.py'],GPU_execution=False,temporary_preview_removed=True)
 write(BASE/'results/source_preview.json',result)
 print(json.dumps({k:v for k,v in result.items() if k!='cases'}))
if __name__=='__main__':main()
