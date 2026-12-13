"""CPU-only fixed-cohort planning/admission and orchestration fixtures."""
from pathlib import Path
from types import SimpleNamespace as S,ModuleType
import copy,hashlib,importlib.util,json,sys,tempfile,time,unittest
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir());sys.path.insert(0,str(REPO/'scripts'))
p=HERE/'candidate/h200_eager_worker_host_quant.py';s=importlib.util.spec_from_file_location('quant_CPU',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def write(path,value):Path(path).write_text(json.dumps(value))
class Quant(unittest.TestCase):
 def setUp(self):self.tmp=tempfile.TemporaryDirectory(dir=HERE/'results');self.root=Path(self.tmp.name)
 def tearDown(self):self.tmp.cleanup()
 def runtime_fixture(self,question='decoder_full_vs_restricted'):
  files={'scripts/'+name:hashlib.sha256(('CPU fixture '+name).encode()).hexdigest() for name in (*m.ACTOR_FILES,m.READER)}
  target=dict(engine_settings=dict(model='/CPU_new_storage',enforce_eager=True,max_num_seqs=1),versions={'CPU_fixture':True},effective_native_transport={'CPU_fixture':True},requests=[dict(prompt_token_ids=[i]*4096,expected_output_ids=list(range(64))) for i in range(2)],optional_dependencies=dict(msgpack='1.1.1',package_file_sha256={'CPU_fixture':'SHA'},module_path='/CPU_new_runtime'))
  reviewed=dict(status='pilot_artifact_checks_passed_runtime_only',capture_complete_and_correct=True,errors=[],clock_envelopes_passed=True,all_runtime_bounds_within_900s=True,pilot_samples_in_performance_estimator=0,performance_qualified=False,clean_timing_qualified=False,serving_qualified=False,actual_decoder_kernel_restriction_qualified=False,rows=[],input_sha256={},runtime_phase_timeout_s={})
  plans=[('green132','native',('producer','consumer')),('green112','native',('producer','consumer'))] if question=='decoder_full_vs_restricted' else [('stock','stock_before',('stock',)),('stock','native',('producer','consumer')),('stock','stock_after',('stock',))]
  for index,(arm,condition,roles) in enumerate(plans):
   stage=self.root/('pilot_'+str(index));stage.mkdir();proof_path=stage/'proof.json';proof=copy.deepcopy(target);proof['engine_settings']['model']='/CPU_old_storage';proof['optional_dependencies']['module_path']='/CPU_old_runtime';write(proof_path,proof)
   pair_path=stage/'pair.json';write(pair_path,dict(functional_proof=str(proof_path),functional_proof_sha256=m.sha(proof_path)))
   reviewed['input_sha256'].update({str(proof_path):m.sha(proof_path),str(pair_path):m.sha(pair_path)})
   for role in roles:
    base=stage/role
    for folder in ('runs/timing','results/processes','environment/source_snapshots'):(base/folder).mkdir(parents=True)
    run=base/'runs/timing/run.json';write(run,dict(classification='CPU fixture only'))
    process=base/'results/processes/matched_eager_worker_host.json';write(process,dict(status='complete',exit_code=0,source_freeze_identity='CPU_source',script_sha256={Path(n).name:h for n,h in files.items()}))
    write(base/'session.json',dict(frozen_source_identity='CPU_source'))
    for name in (*m.ACTOR_FILES,m.READER):(base/'environment/source_snapshots'/(files['scripts/'+name]+'.py')).write_text('CPU fixture '+name)
    reviewed['input_sha256'][str(process)]=m.sha(process)
    row=dict(arm=arm,condition=condition,role=role,run=str(run),run_sha256=m.sha(run),runtime_budget=dict(timeout_s=200,pilot_samples_in_performance_estimator=0));reviewed['rows'].append(row)
    reviewed['runtime_phase_timeout_s'][arm+'/'+condition]=200
  return reviewed,files,target
 def test_full_controls_bracket_cut_in_every_fresh_acquisition(self):
  cases=m.fixed_cases('decoder_full_vs_restricted');self.assertEqual(len(cases),9)
  for a in range(3):
   group=cases[a*3:a*3+3];self.assertEqual([c['acquisition'] for c in group],[a]*3)
   self.assertEqual([c['arm'] for c in group],['green132','green112','green132']);self.assertEqual([c['label'] for c in group],['full_before','restricted','full_after'])
  self.assertTrue(all(c['status']=='pending' for c in cases))
 def test_runtime_admission_counts_26_requests_and_all_three_acquisitions(self):
  reviewed,files,target=self.runtime_fixture();result=m.runtime_admission(reviewed,'decoder_full_vs_restricted',files,target)
  self.assertEqual(result['total_requests_per_role_per_arm'],26);self.assertEqual(result['timed_requests_per_role_per_arm'],20)
  self.assertEqual(result['acquisitions'],3);self.assertEqual(result['phase_timeout_s'],dict(full_before=200,restricted=200,full_after=200))
  self.assertEqual(result['full_comparison_required_s'],3*(600+225+600)+180);self.assertEqual(result['pilot_samples_in_performance_estimator'],0)
 def test_clock_rejected_incomplete_or_pilot_sample_reuse_is_rejected(self):
  reviewed,files,target=self.runtime_fixture()
  for field,value in [('clock_envelopes_passed',False),('capture_complete_and_correct',False),('pilot_samples_in_performance_estimator',1),('all_runtime_bounds_within_900s',False)]:
   changed=copy.deepcopy(reviewed);changed[field]=value
   with self.assertRaises(AssertionError):m.runtime_admission(changed,'decoder_full_vs_restricted',files,target)
 def test_pilot_actor_source_engine_or_transport_change_rejected(self):
  reviewed,files,target=self.runtime_fixture()
  for field in ('versions','effective_native_transport','requests'):
   changed=copy.deepcopy(target);changed[field]={'CPU_changed':True}
   with self.assertRaises((AssertionError,TypeError)):m.runtime_admission(reviewed,'decoder_full_vs_restricted',files,changed)
  changed=copy.deepcopy(target);changed['engine_settings']['max_num_seqs']=2
  with self.assertRaises(AssertionError):m.runtime_admission(reviewed,'decoder_full_vs_restricted',files,changed)
  changed=dict(files);changed['scripts/worker_host_clock.py']='changed'
  with self.assertRaisesRegex(AssertionError,'actor/reader changed'):m.runtime_admission(reviewed,'decoder_full_vs_restricted',changed,target)
 def test_mutated_pilot_input_and_oversized_bounds_rejected(self):
  reviewed,files,target=self.runtime_fixture();path=Path(next(iter(reviewed['input_sha256'])));old=path.read_text();path.write_text('changed')
  with self.assertRaisesRegex(AssertionError,'input changed'):m.runtime_admission(reviewed,'decoder_full_vs_restricted',files,target)
  path.write_text(old);reviewed['rows'][0]['runtime_budget']['timeout_s']=901
  with self.assertRaises(AssertionError):m.runtime_admission(reviewed,'decoder_full_vs_restricted',files,target)
 def test_producer_controls_have_same_fixed_counts_and_no_green_cut(self):
  reviewed,files,target=self.runtime_fixture('producer_connector_penalty');result=m.runtime_admission(reviewed,'producer_connector_penalty',files,target)
  self.assertEqual(result['phase_timeout_s'],dict(stock_before=200,native=200,stock_after=200))
  self.assertTrue(all(c['arm']=='stock' for c in m.fixed_cases('producer_connector_penalty')))
 def execute_main(self,fail_phase=None,available=10000):
  repository=self.root/'repo';(repository/'h200').mkdir(parents=True);root=repository/'h200/quant'
  session_args=[]
  for role in ('producer','consumer'):
   base=self.root/role;(base/'results').mkdir(parents=True);workspace=self.root/('workspace_'+role);workspace.mkdir()
   write(base/'session.json',dict(gpu_uuid='GPU_CPU_'+role,workspace=str(workspace),frozen_source_root=str(self.root/'CPU_frozen')))
   write(base/'results/current_process.json',dict(status='idle'));session_args.append(role+'='+str(base/'session.json'))
  proof_args=[]
  for arm in ('green132','green112'):
   proof=dict(arm=arm,allocated_GPU_UUIDs=['GPU_CPU_producer','GPU_CPU_consumer'],requests=[dict(prompt_token_ids=[i]*4096,expected_output_ids=list(range(64))) for i in range(2)],references=[dict(source='CPU_ref_'+str(i),source_sha256='CPU_SHA',HF_reference='CPU_HF_'+str(i),HF_reference_sha256='CPU_HF_SHA') for i in range(2)],engine_settings={'CPU_fixture':True},effective_native_transport={'CPU_fixture':True})
   path=self.root/(arm+'.json');write(path,proof);proof_args.append(arm+'='+str(path))
  args=S(repository=repository,root=root,pilot_root=self.root/'pilot',source_session=session_args,proof=proof_args,question='decoder_full_vs_restricted')
  allocation=dict(job_id='CPU_job',hostname='CPU_host',state='RUNNING',effective_launch_cutoff_unix_s=time.time()+available)
  captures=[];checkpoints=[];limitations=[];bound_rows=[]
  pilot=S(PROTOCOL='matched_eager_worker_host_timing_v1',live_allocation=lambda *a:allocation,idle_pair=lambda *a:None)
  def capture(repo,phase,pair,sessions,proof,condition,timeout,cutoff):
   self.assertEqual(pair['mode'],'comparison');self.assertEqual(pair['warmup_trials'],3);self.assertEqual(pair['timed_trials'],10)
   self.assertEqual([d['document_index'] for d in pair['documents']],[0,1]);self.assertTrue(phase.is_dir())
   captures.append((pair['acquisition'],pair['consumer_control']))
   if len(captures)-1==fail_phase:raise RuntimeError('CPU fixture partial acquisition')
   return [{'classification':'CPU fixture only'}]
  def checkpoint(repo,case,tag):
   manifest=m.load(case/'case_manifest.json');self.assertFalse(any(c['status']=='running' for c in manifest['cases']));checkpoints.append(tag)
  pilot.capture_phase=capture;pilot.checkpoint=checkpoint;pilot.limitation=lambda *a:limitations.append(True)
  reader=S(review=lambda *a:{'CPU_fixture':'review'})
  actor=ModuleType('h200_eager_worker_host_role');actor.bind_documents=lambda proof,pair,session,role,allocation,now:bound_rows.append((pair['acquisition'],role))
  budget=dict(phase_timeout_s=dict(full_before=200,restricted=200,full_after=200),acquisition_bound_s=1425,full_comparison_required_s=4455)
  with patch.dict(sys.modules,{'h200_eager_worker_host_role':actor}),patch.object(sys,'path',list(sys.path)),patch.object(m,'setup_source',return_value=(pilot,reader,dict(numerical_files={'CPU_fixture':True}))),patch.object(m,'runtime_admission',return_value=budget):
   if available<4455:
    with self.assertRaisesRegex(AssertionError,'does not fit'):m.main(args)
    self.assertFalse(root.exists());self.assertEqual(captures,[]);return
   if fail_phase is None:result=m.main(args);self.assertEqual(result['status'],'fixed3x10_captured_pending_independent_review')
   else:
    with self.assertRaisesRegex(RuntimeError,'partial acquisition'):m.main(args)
  result=m.load(root/'results/worker_outcome.json');manifest=m.load(root/'case_manifest.json')
  self.assertFalse(result['performance_qualified']);self.assertFalse(result['serving_qualified']);self.assertFalse(result['clean_timing_qualified']);self.assertIsNone(result['primary_J_per_token'])
  if fail_phase is None:
   self.assertEqual(captures,[(a,arm) for a in range(3) for arm in ('green132','green112','green132')]);self.assertEqual(checkpoints,['acquisition0','acquisition1','acquisition2']);self.assertEqual(len(bound_rows),18)
   self.assertTrue(all(c['status']=='closed_lifecycles_pending_independent_review' for c in manifest['cases']));self.assertEqual(limitations,[])
  else:
   self.assertEqual(result['status'],'partial_or_failed_fixed3x10');self.assertEqual(len(result['captures']),fail_phase);self.assertEqual(manifest['cases'][fail_phase]['status'],'partial_or_failed');self.assertTrue(all(c['status']=='pending' for c in manifest['cases'][fail_phase+1:]));self.assertEqual(checkpoints,['acquisition0','failure']);self.assertEqual(limitations,[True])
 def test_complete_fixed_cohort_three_process_acquisitions_checkpointed(self):self.execute_main()
 def test_preemption_like_failure_keeps_complete_acquisition_and_partial_arm(self):self.execute_main(fail_phase=4)
 def test_short_allocation_does_not_start_a_partial_comparison(self):self.execute_main(available=4000)
 def source_fixture(self):
  repository=self.root/'source_repo';(repository/'.git').mkdir(parents=True);(repository/'scripts').mkdir()
  pilot_path=HERE.parent/'clean_controller_preparation_17073275/candidate/h200_eager_worker_host_campaign.py'
  pilot=m.module(pilot_path)
  names=set(pilot.REQUIRED)|{'h200_eager_worker_host_quant.py',m.READER,m.QUANT_READER}
  files={}
  for name in names:
   if name=='h200_eager_worker_host_quant.py':data=m.SOURCE_AT_IMPORT
   elif name==m.QUANT_READER:data=(HERE/'candidate'/name).read_bytes()
   elif name==m.PILOT:data=pilot_path.read_bytes()
   elif name==m.READER:data=(HERE.parent/'clean_reader_preparation_17073275/candidate'/name).read_bytes()
   elif name in m.ACTOR_FILES:data=(HERE.parent/'native_clean_lifecycle_preparation_17073275/candidate'/name).read_bytes()
   else:data=(REPO/'scripts'/name).read_bytes()
   (repository/'scripts'/name).write_bytes(data);files['scripts/'+name]=hashlib.sha256(data).hexdigest()
  identity=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest();sessions={}
  for role in ('producer','consumer'):
   frozen=self.root/('frozen_'+role);(frozen/'scripts').mkdir(parents=True)
   for name in names:(frozen/'scripts'/name).write_bytes((repository/'scripts'/name).read_bytes())
   sessions[role]=dict(frozen_source_root=str(frozen),frozen_source_identity=identity)
  proof=dict(status='closed_finite_functional_launch_prerequisites_observed',numerical_files=files,numerical_identity=identity,validator_sha256=files['scripts/closed_finite_proof.py'],semantic_qualification_performed=False,clean_timing_qualified=False,serving_qualified=False)
  return repository,sessions,dict(green132=proof,green112=copy.deepcopy(proof))
 def test_quantitative_controller_requires_registered_pilot_reader_and_matching_frozen_source(self):
  repository,sessions,proofs=self.source_fixture();script=repository/'scripts/h200_eager_worker_host_quant.py'
  pilot,reader,admission=m.setup_source(script,repository,sessions,proofs)
  self.assertTrue(admission['canonical_matches_frozen']);self.assertEqual(reader.SOURCE_AT_IMPORT,(repository/'scripts'/m.READER).read_bytes())
  with self.assertRaises(AssertionError):m.setup_source(HERE/'candidate'/script.name,repository,sessions,proofs)
  (Path(sessions['producer']['frozen_source_root'])/'scripts'/m.READER).write_text('changed')
  with self.assertRaises(AssertionError):m.setup_source(script,repository,sessions,proofs)
 def test_unregistered_quantitative_source_is_rejected_before_module_loading(self):
  repository,sessions,proofs=self.source_fixture()
  for proof in proofs.values():del proof['numerical_files']['scripts/h200_eager_worker_host_quant.py']
  with patch.object(m,'module',side_effect=AssertionError('must not load')) as imported:
   with self.assertRaises(AssertionError):m.setup_source(repository/'scripts/h200_eager_worker_host_quant.py',repository,sessions,proofs)
   imported.assert_not_called()
 def test_no_GPU_library_imported(self):self.assertNotIn('torch',sys.modules);self.assertNotIn('pynvml',sys.modules)
if __name__=='__main__':unittest.main(verbosity=2)
