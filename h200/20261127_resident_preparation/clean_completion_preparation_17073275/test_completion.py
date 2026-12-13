"""CPU lifecycle fixtures; no CUDA, NVML, Slurm or scientific measurements."""
from pathlib import Path
import copy,importlib.util,json,os,subprocess,sys,tempfile,time,unittest
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('prospective_completion',HERE/'candidate/h200_actor_completion.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def fixture(role='consumer',mode='pilot'):
 timed=3 if mode=='pilot' else 10
 stamp=time.time_ns()-100000000
 rows=[]
 for trial in range(3+timed):
  for doc in range(2):
   rid=f'CPU_fixture_{trial}_{doc}';warm=trial<3
   phases=['handoff_first_query']+['post_prompt_decode']*62 if role=='consumer' else ['prefill_and_first_token']
   steps=[dict(phase=p,host_elapsed_ns=1000,start_unix_ns=stamp,end_unix_ns=stamp+1000,logical_input_queries=1 if role=='consumer' else 4096) for p in phases]
   value=dict(protocol='native_eager_B1C4096_host_step_calibration_v1',status='exact_outputs_and_logical_queries_passed_external_gates_pending',role=role,request_id=rid,warmup=warm,prompt_tokens=4096,canonical_generated_tokens=64,expected_role_outputs=len(phases),output_ids=list(range(len(phases))),active_call=None,engine_request_preemptions=0,observer_present=warm,clean_timing_qualified=False,serving_qualified=False,decoder_GPU_event_ms=None,end_to_end_goodput=None,primary_J_per_token=None,steps=steps,post_prompt_decode_call_host_ms=[.001]*62 if role=='consumer' else [],first_handoff_call_host_ms=.001 if role=='consumer' else None,producer_first_observation=dict(request_id=rid) if role=='consumer' else None)
   row=dict(trial=trial,document_index=doc,warmup=warm,request_id=rid,status='exact_output_and_query_checks_passed',calibration=value,completed_unix_ns=stamp+1001)
   if warm:value['warmup_observer_closed']=True;row['warmup_scheduler_rows']=[{'CPU_fixture':True}]
   rows.append(row)
 return dict(protocol='matched_eager_worker_host_timing_v1',status='complete_pending_independent_review',job_id='CPU_fixture_job',gpu_uuid='GPU_CPU_fixture',source_identity='CPU_fixture_source',actor_pid=os.getpid(),current_trial=None,clean_timing_qualified=False,serving_qualified=False,transfer_drain_qualified=False,decoder_GPU_event_ms=None,end_to_end_goodput=None,primary_J_per_token=None,mode=mode,warmup_trials=3,timed_trials=timed,role=role,consumer_control='green112',trials=rows,native_buffers=dict(receive_store_entries=0,allocated_host_tensor_blocks=0),cleanup_completed_unix_ns=stamp+2000)

class Completion(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(dir=HERE/'results');self.root=Path(self.tmp.name)
  (self.root/'results').mkdir();(self.root/'runs').mkdir();self.output=self.root/'runs/actor'
  self.session=dict(slurm_job_id='CPU_fixture_job',gpu_uuid='GPU_CPU_fixture',frozen_source_identity='CPU_fixture_source')
  self.path,self.spec=m.create(self.root,'CPU_fixture',self.session,self.output,time.time()+25,kind='native_eager_host_timing_v1')
  self.output.mkdir();self.run=fixture();self.store()
 def tearDown(self):self.tmp.cleanup()
 def store(self):
  (self.output/'run.json').write_text(json.dumps(self.run))
  (self.output/'cleanup.json').write_text(json.dumps(dict(status='complete',errors=[],distributed_initialized_after=False)))
 def test_all_roles_pilot_and_comparison_lifecycle_counts(self):
  for role in ('stock','producer','consumer'):
   for mode in ('pilot','comparison'):
    self.run=fixture(role,mode);self.store();self.assertGreater(m.host_timing_outputs(self.spec,os.getpid()),0)
 def test_partial_contaminated_or_mislabelled_records_rejected(self):
  original=copy.deepcopy(self.run)
  changes=[lambda r:r['trials'].pop(),lambda r:r.update(clean_timing_qualified=True),lambda r:r.update(job_id='different'),lambda r:r.update(actor_pid=os.getpid()+1),lambda r:r.update(current_trial={}),lambda r:r['trials'][6]['calibration'].update(observer_present=True),lambda r:r['trials'][0]['calibration'].update(warmup_observer_closed=False),lambda r:r['trials'][2].update(document_index=1),lambda r:r['trials'][6]['calibration']['steps'][0].update(phase='post_prompt_decode'),lambda r:r['trials'][6]['calibration'].update(post_prompt_decode_call_host_ms=[]),lambda r:r['trials'][6]['calibration'].update(engine_request_preemptions=1),lambda r:r['native_buffers'].update(receive_store_entries=1),lambda r:r.update(cleanup_completed_unix_ns=1),lambda r:r['trials'][6]['calibration']['steps'][0].update(host_elapsed_ns=True)]
  for change in changes:
   self.run=copy.deepcopy(original);change(self.run);self.store()
   with self.assertRaises(AssertionError):m.host_timing_outputs(self.spec,os.getpid())
 def test_cleanup_failure_rejected(self):
  (self.output/'cleanup.json').write_text(json.dumps(dict(status='failed',errors=['CPU_fixture'],distributed_initialized_after=True)))
  with self.assertRaises(AssertionError):m.host_timing_outputs(self.spec)
 def test_admission_binds_source_uuid_job_and_output_before_GPU_import(self):
  with patch.dict(os.environ,{m.VARIABLE:str(self.path)}):
   self.assertEqual(m.host_timing_admission(self.output,self.session),self.spec)
   for key in self.session:
    changed=dict(self.session,**{key:'wrong'})
    with self.assertRaises(AssertionError):m.host_timing_admission(self.output,changed)
   with self.assertRaises(AssertionError):m.host_timing_admission(self.output/'wrong',self.session)
 def child(self):
  code="""import importlib.util,json,os,sys
from pathlib import Path
s=importlib.util.spec_from_file_location('completion',sys.argv[1]);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
p=Path(sys.argv[2]);r=json.loads((p/'run.json').read_text());r['actor_pid']=os.getpid();(p/'run.json').write_text(json.dumps(r))
m.host_timing_complete(p,lambda:None)
"""
  return subprocess.Popen([sys.executable,'-B','-c',code,str(HERE/'candidate/h200_actor_completion.py'),str(self.output)],env=dict(os.environ,**{m.VARIABLE:str(self.path)}),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 def wait_ready(self,process):
  until=time.monotonic()+5
  while not Path(self.spec['ready']).exists():
   if process.poll() is not None:self.fail('CPU actor exited before ready: '+str(process.communicate()))
   if time.monotonic()>until:self.fail('CPU actor completion ready timed out')
   time.sleep(.005)
  return m.load(self.spec['ready'])
 def test_real_owned_CPU_process_waits_for_strict_sample_then_ack(self):
  process=self.child()
  try:
   ready=self.wait_ready(process);self.assertIsNone(process.poll())
   sample=dict(unix_ns=time.time_ns(),owned_ancestry={str(process.pid):True})
   owned=lambda pid:pid==process.pid and process.poll() is None
   self.assertIsNone(m.inspect_ready(self.spec,sample,owned,set()))
   with self.assertRaises(AssertionError):m.inspect_ready(self.spec,sample,lambda pid:False,{process.pid})
   with self.assertRaises(AssertionError):m.inspect_ready(self.spec,dict(sample,rejection='CPU_fixture_foreign'),owned,{process.pid})
   self.assertIsNone(m.inspect_ready(self.spec,dict(sample,unix_ns=0),owned,{process.pid}))
   checked=m.inspect_ready(self.spec,sample,owned,{process.pid});self.assertEqual(checked,ready)
   proof=m.acknowledge(self.path,self.spec,ready,sample)
   out,err=process.communicate(timeout=5);self.assertEqual(process.returncode,0,(out,err))
   sample.update(completion_actor_pid=process.pid,completion_actor_owned=True,completion_actor_start_ticks=ready['actor_start_ticks'],completion_ready_sha256=proof['ready_sha256'])
   row=dict(actor_completion_required=True,actor_completion_kind='native_eager_host_timing_v1',actor_completion_spec=str(self.path),monitor=dict(completion_boundary=proof),label='CPU_fixture',command=['CPU_fixture','--output',str(self.output)])
   self.assertEqual(m.verify(row,[sample],self.session),proof)
  finally:
   if process.poll() is None:process.kill()
   process.communicate(timeout=5)
 def test_ready_hash_detects_output_mutation(self):
  process=self.child()
  try:
   self.wait_ready(process);self.run['status']='changed_after_ready';self.store()
   sample=dict(unix_ns=time.time_ns(),owned_ancestry={str(process.pid):True})
   with self.assertRaisesRegex(AssertionError,'output changed'):m.inspect_ready(self.spec,sample,lambda pid:pid==process.pid,{process.pid})
  finally:
   process.kill();process.communicate(timeout=5)
 def test_missing_ack_fails_within_bound_and_actor_is_reaped(self):
  self.spec['wait_s']=.05;self.path.write_text(json.dumps(self.spec))
  process=self.child();out,err=process.communicate(timeout=5)
  self.assertNotEqual(process.returncode,0);self.assertIn('acknowledgement missing',err)
if __name__=='__main__':unittest.main(verbosity=2)
