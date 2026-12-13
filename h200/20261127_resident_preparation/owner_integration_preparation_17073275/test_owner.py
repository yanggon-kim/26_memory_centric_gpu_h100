"""CPU-only future owner bridge and owned-process boundary fixtures."""
from pathlib import Path
from types import SimpleNamespace as S,ModuleType
import copy,hashlib,importlib.util,json,os,signal,socket,subprocess,sys,tempfile,time,unittest
from unittest.mock import patch
HERE=Path(__file__).resolve().parent;REPO=next(p for p in HERE.parents if (p/'.git').is_dir());sys.path.insert(0,str(REPO/'scripts'))
def module(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=module(HERE/'private/clean_followup.py','future_owner_CPU');entry=module(HERE/'private/allocation_entrypoint.py','future_entrypoint_CPU')
class Owner(unittest.TestCase):
 def setUp(self):self.tmp=tempfile.TemporaryDirectory(dir=HERE/'results');self.root=Path(self.tmp.name)
 def tearDown(self):self.tmp.cleanup()
 def coordinator(self):
  root=self.root/'owner'
  for folder in ('results','logs','analysis'):(root/folder).mkdir(parents=True)
  return root
 def worker(self,root=None):
  root=root or self.root/'case';base=root/'role'
  for folder in ('results/processes','runs/timing'):(base/folder).mkdir(parents=True)
  frozen=self.root/'frozen';(frozen/'scripts').mkdir(parents=True,exist_ok=True)
  script=frozen/'scripts'/m.ENTRY;script.write_text("import sys,time\nfrom pathlib import Path\nPath(sys.argv[sys.argv.index('--output')+1]).parent.joinpath('CPU_ready').touch()\ntime.sleep(60)\n")
  session=dict(slurm_job_id='CPU_job',gpu_uuid='GPU_CPU_fixture',frozen_source_identity='CPU_source',frozen_source_root=str(frozen),python=sys.executable)
  session_path=base/'session.json';m.write(session_path,session)
  process=subprocess.Popen([sys.executable,str(script),'--gpu-uuid',session['gpu_uuid'],'--output',str(base/'runs/timing')],env=dict(os.environ,SLURM_JOB_ID='CPU_job',H200_SESSION_CONFIG=str(session_path)),start_new_session=True)
  until=time.monotonic()+5
  while not (base/'runs/CPU_ready').exists():
   self.assertLess(time.monotonic(),until);time.sleep(.005)
  m.write(base/'results/processes/matched_eager_worker_host.json',dict(pid=process.pid))
  return process,base,session
 def test_owned_role_cleanup_uses_exact_job_session_source_and_command(self):
  process,base,session=self.worker()
  try:
   identity=m.owned_candidate(process.pid,session,base,'CPU_job','CPU_source');self.assertEqual(identity['pid'],process.pid)
   for job,source in [('other','CPU_source'),('CPU_job','other')]:
    with self.assertRaises(AssertionError):m.owned_candidate(process.pid,session,base,job,source)
   result=m.stop_case_roles(base.parent,'CPU_job','CPU_source');self.assertTrue(result['cleanup_complete']);self.assertTrue(result['signalled']);self.assertEqual(result['remaining'],[])
   process.wait(timeout=3)
  finally:
   if process.poll() is None:os.killpg(process.pid,signal.SIGKILL)
   process.wait(timeout=3)
 def test_stale_metadata_does_not_kill_unrelated_live_process(self):
  process=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],start_new_session=True)
  base=self.root/'case/role';(base/'results/processes').mkdir(parents=True)
  m.write(base/'session.json',dict(slurm_job_id='CPU_job',frozen_source_identity='CPU_source',frozen_source_root='/CPU_missing',python=sys.executable,gpu_uuid='GPU_CPU'))
  m.write(base/'results/processes/matched_eager_worker_host.json',dict(pid=process.pid))
  try:
   result=m.stop_case_roles(base.parent,'CPU_job','CPU_source');self.assertEqual(result['signalled'],[]);self.assertIn(process.pid,result['skipped']);self.assertIsNone(process.poll())
  finally:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=3)
 def test_bounded_CPU_command_closes_external_log_and_receipt(self):
  coordinator=self.coordinator();m.run_command(self.root,coordinator,'CPU_ok',[sys.executable,'-c',"print('CPU fixture')"],time.time()+10)
  value=m.load(coordinator/'results/CPU_ok_process.json');self.assertEqual(value['status'],'completed');self.assertTrue(value['driver_cleanup']['cleanup_complete'])
 def test_nonzero_CPU_command_preserves_failure_without_restart(self):
  coordinator=self.coordinator()
  with self.assertRaisesRegex(AssertionError,'nonzero'):m.run_command(self.root,coordinator,'CPU_bad',[sys.executable,'-c','raise SystemExit(7)'],time.time()+10)
  value=m.load(coordinator/'results/CPU_bad_process.json');self.assertEqual(value['status'],'partial_or_failed');self.assertTrue(value['driver_cleanup']['cleanup_complete'])
  with self.assertRaises(AssertionError):m.run_command(self.root,coordinator,'CPU_bad',[sys.executable,'-c','pass'],time.time()+10)
 def test_early_driver_exit_with_live_writer_is_cleanup_failure(self):
  coordinator=self.coordinator();code="import subprocess,sys; subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])"
  with self.assertRaisesRegex(AssertionError,'live owned writers'):m.run_command(self.root,coordinator,'CPU_orphan',[sys.executable,'-c',code],time.time()+10)
  value=m.load(coordinator/'results/CPU_orphan_process.json');self.assertEqual(value['status'],'cleanup_failed');self.assertEqual(value['driver_cleanup']['remaining_live_pids'],[])
 def test_startup_failure_uses_new_root_and_records_limitation(self):
  repo=self.root/'repo';(repo/'.git').mkdir(parents=True);(repo/'docs').mkdir();(repo/'docs/h200_measurement_limitations_20261125.md').write_text('CPU fixture\n')
  with patch.object(entry,'REPO',repo),patch.dict(os.environ,SLURM_JOB_ID='CPU_not_numeric'):
   try:raise RuntimeError('CPU source rejected')
   except RuntimeError as error:root=entry.record_entry_failure(error)
  self.assertTrue(root.is_relative_to(repo/'h200'));self.assertIn('_jobunknown_entrypoint_failure_',root.name)
  value=m.load(root/'results/failure.json');self.assertFalse(value['clean_timing_qualified']);self.assertIn('CPU source rejected',value['error']);self.assertIn('CPU source rejected',(repo/'docs/h200_measurement_limitations_20261125.md').read_text())
 def test_draft_batch_keeps_two_GPUs_and_never_submits(self):
  text=(HERE/'private/paired_pipeline.sbatch.sh').read_text();self.assertIn('--gres=gpu:H200:2',text);self.assertIn('--time=04:00:00',text);self.assertIn('--time-min=01:50:00',text)
  self.assertNotIn('sbatch ',text);self.assertNotIn('scancel ',text)
  result=subprocess.run(['bash','-n',str(HERE/'private/paired_pipeline.sbatch.sh')],capture_output=True,text=True);self.assertEqual(result.returncode,0,result.stderr)
 def test_thermal_guard_recognizes_registered_clean_actor(self):
  guard=module(HERE/'private/thermal_guard.py','future_thermal_CPU');self.assertIn(m.ENTRY,guard.ENTRIES)
 def launch_fixture(self,clock=True,budget=10000,placement=True,fail=None):
  repo=self.root/'repo';(repo/'scripts').mkdir(parents=True);parent=repo/'h200/parent';parent.mkdir(parents=True)
  coordinator=self.coordinator();here=HERE/'private';files={}
  for name in ('closed_finite_proof.py',m.PLACEMENT,m.PILOT,m.READER,m.QUANT,m.QUANT_READER):
   p=repo/'scripts'/name;p.write_text('CPU fixture '+name);files['scripts/'+name]=m.sha(p)
  uuids=['GPU_CPU_producer','GPU_CPU_consumer'];host=socket.gethostname();job='12345678';identity='CPU_source'
  base=parent/'eager_worker_green132/pair'
  for role,uuid in zip(('producer','consumer'),uuids):
   root=base/role;(root/'results').mkdir(parents=True);m.write(root/'session.json',dict(gpu_uuid=uuid,slurm_job_id=job,frozen_source_identity=identity))
   m.write(root/'results/current_process.json',dict(status='idle'))
  visibility=dict(slurm_job_id=job,hostname=host,gpu_uuids=uuids)
  allocation=dict(effective_launch_cutoff_unix_s=time.time()+budget)
  pilot=S(phases=lambda q:[('green132','native'),('green112','native')],live_allocation=lambda *a:allocation,pilot_timeout=lambda p:300,idle_pair=lambda *a:None)
  builder=S(review=lambda case,*a:dict(arm=case.name.removeprefix('eager_worker_'),classification='CPU fixture only',numerical_files=files))
  reviewed=dict(capture_complete_and_correct=True,clock_envelopes_passed=clock,all_runtime_bounds_within_900s=True)
  reader=S(review=lambda p:reviewed)
  quant=S(runtime_admission=lambda *a:dict(full_comparison_required_s=1000))
  stats=S(review=lambda p:dict(performance_qualified=False,source_clock_trial_structure_passed=True))
  thermal=S(ENTRIES={m.ENTRY});commands=[];limitations=[]
  def modules(path):return {'closed_finite_proof.py':builder,m.PILOT:pilot,m.READER:reader,m.QUANT:quant,m.QUANT_READER:stats,'thermal_guard.py':thermal}[Path(path).name]
  def run(repository,coord,label,command,deadline,**kw):
   commands.append(label)
   if fail==label:raise RuntimeError('CPU fixture driver failed')
   if label.startswith('placement_'):
    arm=label.removeprefix('placement_');proof=coord/'results'/('functional_'+arm+'.json')
    value=dict(protocol='owned_closed_eager_worker_observations_v1',source=dict(implementation_sha256=files['scripts/'+m.PLACEMENT]),actual_decoder_kernel_restriction_qualified=False,trace_completeness_qualified=False,clean_timing_qualified=False,performance_qualified=False,serving_qualified=False,status='closed_worker_joint_observations_passed',bounded_clean_capture_observations_ready=placement,job_id=job,hostname=host,numerical_identity=identity,allocated_GPU_UUIDs=uuids,functional_proof_sha256=m.sha(proof),archive=dict(every_member_verified=True,live_tree_matches_archive=True),inputs_unchanged=True,terminal_accounting_performed=False,observations={r:dict(joint_module_launch_and_context_checks_observed=placement) for r in ('producer','consumer')},input_sha256={str(proof):m.sha(proof)})
    m.write(coord/'logs'/(label+'.log'),value)
   else:
    case=Path(kw['case']);(case/'analysis').mkdir(parents=True);(case/'results').mkdir();(case/'analysis/report.md').write_text('CPU fixture only\n')
  priority=ModuleType('h200_priority_campaign');priority.limitation=lambda *a:limitations.append(a)
  with patch.dict(sys.modules,{'h200_priority_campaign':priority}),patch.dict(os.environ,SLURM_JOB_ID=job),patch.object(m,'module',side_effect=modules),patch.object(m,'live_end',return_value=(time.time()+budget+1200,'CPU Slurm fixture')),patch.object(m,'run_command',side_effect=run):
   if not placement or fail:
    with self.assertRaises((AssertionError,RuntimeError)):m.launch(repo,here,coordinator,parent,visibility,time.time()+budget+1200,'decoder_full_vs_restricted',identity,files)
   else:result=m.launch(repo,here,coordinator,parent,visibility,time.time()+budget+1200,'decoder_full_vs_restricted',identity,files)
  outcome=m.load(coordinator/'results/clean_followup.json');self.assertFalse(outcome['performance_qualified']);self.assertFalse(outcome['clean_timing_qualified']);self.assertIsNone(outcome['primary_J_per_token'])
  return outcome,commands,limitations
 def test_closed_placement_then_pilot_then_full_cohort_keeps_admission_pending(self):
  outcome,commands,limits=self.launch_fixture();self.assertEqual(commands,['placement_green132','placement_green112','clean_pilot','clean_quant']);self.assertEqual(outcome['status'],'fixed_cohort_captured_final_admission_pending');self.assertEqual(limits,[])
 def test_bad_placement_prevents_GPU_pilot(self):
  outcome,commands,limits=self.launch_fixture(placement=False);self.assertEqual(commands,['placement_green132','placement_green112']);self.assertEqual(outcome['status'],'partial_or_failed_clean_followup');self.assertTrue(limits)
 def test_clock_rejected_pilot_prevents_unchanged_quantitative_retry(self):
  outcome,commands,limits=self.launch_fixture(clock=False);self.assertNotIn('clean_quant',commands);self.assertEqual(outcome['status'],'blocked_pilot_review');self.assertTrue(limits)
  self.assertTrue((Path(outcome['pilot_root'])/'results/owner_disposition.json').exists())
 def test_short_budget_runs_no_GPU_driver(self):
  outcome,commands,limits=self.launch_fixture(budget=1000);self.assertEqual(outcome['status'],'deferred_pilot_budget');self.assertFalse(any(c.startswith('clean_') for c in commands))
 def test_driver_failure_is_retained_and_not_restarted(self):
  outcome,commands,limits=self.launch_fixture(fail='clean_pilot');self.assertEqual(commands.count('clean_pilot'),1);self.assertNotIn('clean_quant',commands);self.assertEqual(outcome['status'],'partial_or_failed_clean_followup');self.assertTrue(limits)
 def source_fixture(self):
  repo=self.root/'source_repo';(repo/'scripts').mkdir(parents=True);(repo/'configs').mkdir()
  required=('worker_host_clock.py','closed_finite_proof.py','h200_eager_worker_host_role.py','h200_eager_worker_host_campaign.py','h200_review_eager_worker_host.py','h200_eager_worker_host_quant.py','h200_review_eager_worker_quant.py','h200_closed_worker_admission.py')
  for name in required:(repo/'scripts'/name).write_text('CPU fixture '+name)
  for i in range(345):(repo/'configs'/('CPU_'+str(i)+'.txt')).write_text('CPU fixture')
  (repo/'patches').mkdir();private=self.root/'private_copy';private.mkdir()
  for source in (HERE/'private').glob('*'):
   if source.suffix in ('.py','.sh'):(private/source.name).write_bytes(source.read_bytes())
  actual={str(p.relative_to(repo)):m.sha(p) for folder in ('scripts','configs','patches') for p in (repo/folder).rglob('*') if p.is_file()}
  code={p.name:m.sha(p) for p in private.iterdir()};identity=hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()
  declaration=dict(status='activated_for_future_submission',preceding_job='17073275',numerical_files=actual,numerical_identity=identity,orchestration_files=code)
  return repo,private,declaration
 def test_future_source_epoch_has_all_eight_new_adapters_and_exact_five_private_files(self):
  repo,private,declaration=self.source_fixture();self.assertEqual(len(declaration['numerical_files']),353);self.assertEqual(len(declaration['orchestration_files']),5)
  self.assertEqual(entry.source_gate(repo,private,declaration),declaration['numerical_identity'])
  (private/'clean_followup.py').write_text('changed')
  with self.assertRaises(AssertionError):entry.source_gate(repo,private,declaration)
 def test_old_or_unregistered_epoch_cannot_start_future_owner(self):
  repo,private,declaration=self.source_fixture()
  changed=copy.deepcopy(declaration);changed['preceding_job']='17061439'
  with self.assertRaises(AssertionError):entry.source_gate(repo,private,changed)
  (repo/'scripts/h200_closed_worker_admission.py').unlink();replacement=repo/'configs/CPU_replacement.txt';replacement.write_text('CPU fixture')
  changed=copy.deepcopy(declaration);del changed['numerical_files']['scripts/h200_closed_worker_admission.py'];changed['numerical_files']['configs/CPU_replacement.txt']=m.sha(replacement);changed['numerical_identity']=hashlib.sha256(json.dumps(changed['numerical_files'],sort_keys=True).encode()).hexdigest()
  with self.assertRaisesRegex(AssertionError,'not registered'):entry.source_gate(repo,private,changed)
 def test_no_GPU_library_imported(self):self.assertNotIn('torch',sys.modules);self.assertNotIn('pynvml',sys.modules)
if __name__=='__main__':unittest.main(verbosity=2)
