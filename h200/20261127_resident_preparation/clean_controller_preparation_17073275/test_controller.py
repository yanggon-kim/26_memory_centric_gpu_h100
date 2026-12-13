"""Prospective controller safety checks; CPU subprocesses only."""
from pathlib import Path
from types import SimpleNamespace as S,ModuleType
import copy,hashlib,importlib.util,json,os,signal,socket,subprocess,sys,tempfile,time,unittest
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir());sys.path.insert(0,str(REPO/'scripts'))
p=HERE/'candidate/h200_eager_worker_host_campaign.py';spec=importlib.util.spec_from_file_location('clean_controller_CPU',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Controller(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(dir=HERE/'results');self.root=Path(self.tmp.name)
 def tearDown(self):self.tmp.cleanup()
 def fixture(self):
  repository=self.root/'repo';(repository/'.git').mkdir(parents=True);(repository/'scripts').mkdir()
  files={}
  for name in m.REQUIRED:
   data=m.SOURCE_AT_IMPORT if name=='h200_eager_worker_host_campaign.py' else ('CPU fixture '+name).encode()
   (repository/'scripts'/name).write_bytes(data);files['scripts/'+name]=hashlib.sha256(data).hexdigest()
  identity=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
  sessions={}
  for role in ('producer','consumer'):
   frozen=self.root/role;(frozen/'scripts').mkdir(parents=True)
   for name in m.REQUIRED:(frozen/'scripts'/name).write_bytes((repository/'scripts'/name).read_bytes())
   sessions[role]=dict(frozen_source_root=str(frozen),frozen_source_identity=identity)
  proof=dict(status='closed_finite_functional_launch_prerequisites_observed',validator_sha256=files['scripts/closed_finite_proof.py'],numerical_files=files,numerical_identity=identity,semantic_qualification_performed=False,clean_timing_qualified=False,serving_qualified=False)
  return repository,sessions,dict(stock=proof)
 def test_question_plans_keep_matched_path_and_producer_controls(self):
  self.assertEqual(m.phases('decoder_full_vs_restricted'),[('green132','native'),('green112','native')])
  self.assertEqual(m.phases('producer_connector_penalty'),[('stock','stock_before'),('stock','native'),('stock','stock_after')])
  with self.assertRaises(AssertionError):m.phases('invented_subset')
 def test_registered_canonical_controller_and_both_frozen_copies_required(self):
  repo,sessions,proofs=self.fixture();result=m.source_admission(repo/'scripts/h200_eager_worker_host_campaign.py',repo,sessions,proofs)
  self.assertTrue(result['canonical_matches_frozen'])
  p=Path(sessions['consumer']['frozen_source_root'])/'scripts/h200_eager_worker_host_role.py';p.write_text('changed')
  with self.assertRaisesRegex(AssertionError,'frozen numerical source changed'):m.source_admission(repo/'scripts/h200_eager_worker_host_campaign.py',repo,sessions,proofs)
 def test_unregistered_actor_or_controller_and_already_qualified_proof_rejected(self):
  repo,sessions,proofs=self.fixture();script=repo/'scripts/h200_eager_worker_host_campaign.py'
  for key in ('semantic_qualification_performed','clean_timing_qualified','serving_qualified'):
   changed=copy.deepcopy(proofs);changed['stock'][key]=True
   with self.assertRaises(AssertionError):m.source_admission(script,repo,sessions,changed)
  changed=copy.deepcopy(proofs);del changed['stock']['numerical_files']['scripts/h200_eager_worker_host_role.py']
  files=changed['stock']['numerical_files'];changed['stock']['numerical_identity']=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
  with self.assertRaisesRegex(AssertionError,'unregistered'):m.source_admission(script,repo,sessions,changed)
  with self.assertRaises(AssertionError):m.source_admission(HERE/'candidate'/script.name,repo,sessions,proofs)
 def test_canonical_mutation_and_changed_source_epoch_rejected(self):
  repo,sessions,proofs=self.fixture();script=repo/'scripts/h200_eager_worker_host_campaign.py'
  sessions['consumer']['frozen_source_identity']='different'
  with self.assertRaises(AssertionError):m.source_admission(script,repo,sessions,proofs)
  sessions['consumer']['frozen_source_identity']=proofs['stock']['numerical_identity']
  (repo/'scripts/worker_host_clock.py').write_text('changed')
  with self.assertRaisesRegex(AssertionError,'canonical numerical source changed'):m.source_admission(script,repo,sessions,proofs)
 def test_pilot_runtime_bound_uses_only_closed_lifecycle_and_refuses_oversized(self):
  paths=[]
  for i,value in enumerate((150.,222.)):
   p=self.root/str(i);p.write_text(json.dumps(dict(elapsed_s=value)));paths.append(p)
  proof=dict(role_proofs={r:dict(process=str(p)) for r,p in zip(('producer','consumer'),paths)})
  self.assertEqual(m.pilot_timeout(proof),453)
  paths[1].write_text(json.dumps(dict(elapsed_s=400)))
  with self.assertRaisesRegex(AssertionError,'does not fit'):m.pilot_timeout(proof)
  for value in (True,float('nan'),-1):
   paths[1].write_text(json.dumps(dict(elapsed_s=value)))
   with self.assertRaises(AssertionError):m.pilot_timeout(proof)
 def test_supervisor_command_requires_new_positive_completion_flag(self):
  base=self.root/'base';base.mkdir();m.write(base/'session.json',dict(gpu_uuid='GPU_CPU_fixture'))
  fake=ModuleType('h200_native_functional_campaign')
  def command(root,label,entry,args,timeout):return ['CPU_supervisor','--gpu','--timeout',str(timeout),'--','CPU_actor',entry,*map(str,args)],{'CPU_fixture':'yes'}
  fake.supervised_command=command
  with patch.dict(sys.modules,{'h200_native_functional_campaign':fake}):result,env=m.completion_command(base,'consumer',self.root/'pair.json',300)
  split=result.index('--');self.assertIn('--host-timing-completion',result[:split]);self.assertNotIn('--host-timing-completion',result[split+1:])
  self.assertEqual(result.count('--output'),1);self.assertEqual(env,{'CPU_fixture':'yes'})
 def test_real_failed_role_stops_waiting_peer_without_touching_unrelated_process(self):
  failed=subprocess.Popen([sys.executable,'-c','raise SystemExit(7)'],start_new_session=True)
  peer=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True)
  other=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True)
  stopped=[]
  def stop(p,base):
   stopped.append(p.pid)
   if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
   p.wait(timeout=3)
  try:
   with self.assertRaisesRegex(AssertionError,'role failed'):m.wait_roles([(failed,self.root/'failed'),(peer,self.root/'peer')],time.time()+10,stop)
   self.assertEqual(set(stopped),{failed.pid,peer.pid});self.assertIsNotNone(peer.poll());self.assertIsNone(other.poll())
  finally:
   for p in (failed,peer,other):
    if p.poll() is None:os.killpg(p.pid,signal.SIGKILL)
    p.wait(timeout=3)
 def test_real_wait_deadline_stops_owned_role(self):
  process=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True)
  def stop(p,base):
   if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
   p.wait(timeout=3)
  with self.assertRaisesRegex(AssertionError,'deadline'):m.wait_roles([(process,self.root)],time.time()+.03,stop)
  self.assertIsNotNone(process.poll())
 def test_checkpoint_writers_stay_outside_input_root_and_are_reaped(self):
  repository=self.root/'repo';(repository/'scripts').mkdir(parents=True)
  script=repository/'scripts/checkpoint_h200.py'
  script.write_text("import sys\nfrom pathlib import Path\np=Path(sys.argv[sys.argv.index('--root')+1]);assert not list(p.rglob('publication*'));print('CPU checkpoint stand-in')\n")
  root=repository/'h200/case';root.mkdir(parents=True)
  (root/'data.json').write_text('CPU fixture only')
  m.checkpoint(repository,root,'arm0')
  self.assertEqual(list(root.iterdir()),[root/'data.json'])
  receipt=m.load(root.parent/'case_publication/results/publication_arm0.json')
  self.assertEqual(receipt['status'],'completed');self.assertTrue(receipt['cleanup']['cleanup_complete'])
  self.assertEqual(receipt['cleanup']['remaining_live_pids'],[])
 def test_checkpoint_failure_retained_without_retry(self):
  repository=self.root/'repo';(repository/'scripts').mkdir(parents=True)
  (repository/'scripts/checkpoint_h200.py').write_text('raise SystemExit(8)\n')
  root=repository/'h200/case';root.mkdir(parents=True)
  with self.assertRaisesRegex(AssertionError,'checkpoint failed'):m.checkpoint(repository,root,'arm0')
  path=root.parent/'case_publication/results/publication_arm0.json';value=m.load(path)
  self.assertEqual(value['status'],'partial_or_failed');self.assertTrue(value['cleanup']['cleanup_complete'])
  with self.assertRaises(AssertionError):m.checkpoint(repository,root,'arm0')
 def run_main_fixture(self,question,fail_at):
  repository=self.root/'main_repo';(repository/'.git').mkdir(parents=True);(repository/'h200').mkdir();(repository/'docs').mkdir()
  (repository/'docs/h200_measurement_limitations_20261125.md').write_text('CPU fixture register\n')
  allocation=dict(job_id='CPU_fixture_job',hostname=socket.gethostname(),state='RUNNING',effective_launch_cutoff_unix_s=time.time()+5000,scheduler_end_unix_s=time.time()+6200)
  source_args=[]
  for i,role in enumerate(('producer','consumer')):
   base=self.root/('base_'+role);(base/'results').mkdir(parents=True);workspace=self.root/('workspace_'+role);workspace.mkdir()
   session=dict(gpu_uuid='GPU_CPU_'+role,workspace=str(workspace),frozen_source_root=str(self.root/'frozen'),frozen_source_identity='CPU_source')
   m.write(base/'session.json',session);m.write(base/'results/current_process.json',dict(status='idle'))
   source_args.append(role+'='+str(base/'session.json'))
  refs=[dict(source='CPU_reference_'+str(i),source_sha256='CPU_sha_'+str(i),HF_reference='CPU_HF_'+str(i),HF_reference_sha256='CPU_HF_sha_'+str(i)) for i in range(2)]
  proof_args=[];arms={a for a,c in m.phases(question)}
  for arm in arms:
   proofs=dict(arm=arm,allocated_GPU_UUIDs=['GPU_CPU_producer','GPU_CPU_consumer'],requests=[dict(id=arm+'_'+str(i),prompt_token_ids=[i]*4096,expected_output_ids=list(range(64))) for i in range(2)],references=refs,engine_settings={'CPU_fixture':True},effective_native_transport={'CPU_fixture':True})
   path=self.root/('proof_'+arm+'.json');m.write(path,proofs);proof_args.append(arm+'='+str(path))
  root=repository/'h200/pilot';args=S(repository=repository,root=root,question=question,proof=proof_args,source_session=source_args)
  closed=ModuleType('closed_finite_proof');closed.bind_for_actor=lambda *a:None
  actor=ModuleType('h200_eager_worker_host_role');bindings=[]
  def bind(proof,pair,session,role,allocation,now):
   self.assertEqual([d['document_index'] for d in pair['documents']],[0,1]);self.assertEqual(session['allocated_GPU_UUIDs'],['GPU_CPU_producer','GPU_CPU_consumer'])
   self.assertEqual(pair['warmup_trials'],3);self.assertEqual(pair['timed_trials'],3);self.assertEqual(pair['mode'],'pilot');bindings.append(role)
  actor.bind_documents=bind
  captures=[];published=[];idle=[]
  def capture(repo,phase_root,pair,sessions,proof,condition,timeout,cutoff):
   self.assertEqual(repo,repository);self.assertTrue(phase_root.is_dir());self.assertEqual(timeout,300)
   self.assertEqual(m.load(root/'case_manifest.json')['cases'][len(captures)]['status'],'running')
   captures.append((proof['arm'],condition))
   if fail_at is not None and len(captures)-1==fail_at:raise RuntimeError('CPU fixture injected phase failure')
   return [{'classification':'CPU fixture only','clean_timing_qualified':False}]
  def checkpoint(repo,case,tag):
   self.assertEqual(case,root);value=m.load(root/'case_manifest.json')
   self.assertFalse(any(row['status']=='running' for row in value['cases']));published.append(tag)
  mocks={'closed_finite_proof':closed,'h200_eager_worker_host_role':actor}
  with patch.dict(sys.modules,mocks),patch.object(sys,'path',list(sys.path)),patch.object(m,'source_admission',return_value={'CPU_fixture':True}),patch.object(m,'live_allocation',return_value=allocation),patch.object(m,'pilot_timeout',return_value=300),patch.object(m,'idle_pair',side_effect=lambda sessions:idle.append(True)),patch.object(m,'capture_phase',side_effect=capture),patch.object(m,'checkpoint',side_effect=checkpoint):
   if fail_at is None:
    result=m.main(args);self.assertEqual(result['status'],'pilot_captured_pending_independent_review')
   else:
    with self.assertRaisesRegex(RuntimeError,'injected phase failure'):m.main(args)
  outcome=m.load(root/'results/worker_outcome.json');manifest=m.load(root/'case_manifest.json')
  self.assertFalse(outcome['clean_timing_qualified']);self.assertFalse(outcome['serving_qualified']);self.assertIsNone(outcome['primary_J_per_token'])
  if fail_at is None:
   self.assertEqual(captures,m.phases(question));self.assertEqual(len(published),len(captures));self.assertEqual(len(bindings),2*len(captures))
   self.assertTrue(all(c['status']=='closed_lifecycles_pending_independent_review' for c in manifest['cases']))
  else:
   self.assertEqual(outcome['status'],'partial_or_failed_pilot');self.assertEqual(len(outcome['captures']),fail_at)
   self.assertEqual(manifest['cases'][fail_at]['status'],'partial_or_failed');self.assertEqual(published[-1],'failure')
   self.assertTrue(all(c['status']=='pending' for c in manifest['cases'][fail_at+1:]))
   self.assertTrue((root/'results/limitation.json').exists());self.assertIn('injected phase failure',(repository/'docs/h200_measurement_limitations_20261125.md').read_text())
 def test_full_decoder_pilot_sequence_publishes_each_closed_arm_with_distinct_request_ids(self):self.run_main_fixture('decoder_full_vs_restricted',None)
 def test_partial_producer_pilot_preserves_first_control_marks_failure_and_leaves_last_pending(self):self.run_main_fixture('producer_connector_penalty',1)
 def test_help_runs_without_allocation_or_GPU_modules(self):
  p=HERE/'candidate/h200_eager_worker_host_campaign.py'
  result=subprocess.run([sys.executable,'-B',str(p),'--help'],capture_output=True,text=True,timeout=5)
  self.assertEqual(result.returncode,0);self.assertIn('--question',result.stdout)
  self.assertNotIn('torch',sys.modules);self.assertNotIn('pynvml',sys.modules)
if __name__=='__main__':unittest.main(verbosity=2)
