"""Two real CPU children, fake engines/transport, real file-IPC/completion code."""
from pathlib import Path
import hashlib,importlib.util,json,os,socket,subprocess,sys,tempfile,time,unittest
HERE=Path(__file__).resolve().parent;CANDIDATE=HERE/'candidate'
spec=importlib.util.spec_from_file_location('CPU_completion',CANDIDATE/'h200_actor_completion.py');completion=importlib.util.module_from_spec(spec);spec.loader.exec_module(completion)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,value):Path(p).write_text(json.dumps(value))
class NativeLifecycle(unittest.TestCase):
 def execute(self,wrong_output):
  with tempfile.TemporaryDirectory(dir=HERE/'results') as directory:
   root=Path(directory)
   for name in ('results','runs','shared','vllm','msgpack'):(root/name).mkdir()
   for name in ('accounting.py','connector.py','engine.py'):(root/'vllm'/name).write_text('CPU fixture only\n')
   msg=root/'msgpack/__init__.py';msg.write_text('CPU fixture only\n')
   transport=dict(send_type='PUT_ASYNC',GPU_staging_threshold_bytes=4096,pinned_host_pool_bytes=8192,configured_nccl_channels=1)
   proof=dict(engine_settings=dict(model='CPU_fixture'),versions=dict(torch='CPU_fixture',vllm='CPU_fixture',cuda_runtime='CPU_fixture'),optional_dependencies=dict(msgpack='1.1.1',module_path=str(msg),package_file_sha256={'__init__.py':sha(msg)}),effective_native_transport={role:transport for role in ('producer','consumer')})
   proof_path=root/'proof.json';write(proof_path,proof)
   deadline=time.time()+(5 if wrong_output else 20)
   pair=dict(protocol='matched_eager_worker_host_timing_v1',job_id='CPU_fixture_job',hostname=socket.gethostname(),functional_proof=str(proof_path),consumer_control='stock',mode='pilot',acquisition=0,warmup_trials=3,timed_trials=3,deadline_unix_s=deadline,shared_directory=str(root/'shared'),request_prefix='CPU_fixture',host='127.0.0.1',roles={role:dict(port=42001+i,gpu_uuid='GPU_CPU_fixture_'+role) for i,role in enumerate(('producer','consumer'))})
   write(root/'pair.json',pair);children={};records={};specs={}
   try:
    for role in ('producer','consumer'):
     session=dict(slurm_job_id=pair['job_id'],expected_hostname=pair['hostname'],gpu_uuid=pair['roles'][role]['gpu_uuid'],frozen_source_identity='CPU_fixture_source')
     session_path=root/(role+'_session.json');write(session_path,session)
     output=root/'runs'/role
     spec_path,specification=completion.create(root,role,session,output,deadline,kind='native_eager_host_timing_v1')
     specs[role]=(spec_path,specification,session)
     cfg=dict(role=role,root=str(root),session=str(session_path),output=str(output),completion_spec=str(spec_path),wrong_output=wrong_output and role=='consumer')
     cfg_path=root/(role+'_config.json');write(cfg_path,cfg)
     children[role]=subprocess.Popen([sys.executable,'-B',str(HERE/'CPU_role.py'),str(cfg_path)],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'),start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    until=time.monotonic()+25
    while any(p.poll() is None for p in children.values()):
     self.assertLess(time.monotonic(),until,'CPU fixture children exceeded process bound')
     for role,process in children.items():
      path,specification,session=specs[role]
      if Path(specification['ready']).exists() and role not in records:
       sample=dict(unix_ns=time.time_ns(),owned_ancestry={str(process.pid):True})
       ready=completion.inspect_ready(specification,sample,lambda pid:pid==process.pid and process.poll() is None,{process.pid})
       self.assertIsNotNone(ready)
       record=completion.acknowledge(path,specification,ready,sample)
       sample.update(completion_actor_pid=process.pid,completion_actor_owned=True,completion_actor_start_ticks=ready['actor_start_ticks'],completion_ready_sha256=record['ready_sha256'])
       process_row=dict(actor_completion_required=True,actor_completion_kind='native_eager_host_timing_v1',actor_completion_spec=str(path),monitor=dict(completion_boundary=record),label=role,command=['CPU_fixture','--output',specification['output']])
       self.assertEqual(completion.verify(process_row,[sample],session),record)
       records[role]=record
     time.sleep(.005)
    streams={role:p.communicate(timeout=2) for role,p in children.items()}
    runs={role:json.loads((root/'runs'/role/'run.json').read_text()) for role in children}
    if wrong_output:
     self.assertEqual(records,{})
     self.assertNotEqual(children['consumer'].returncode,0)
     self.assertIn(children['producer'].returncode,(1,124))
     self.assertEqual(runs['consumer']['status'],'partial_or_failed')
     self.assertNotEqual(runs['producer']['status'],'complete_pending_independent_review')
     if children['producer'].returncode==124:
      deadline_record=json.loads((root/'runs/producer/deadline.json').read_text())
      self.assertEqual(deadline_record['status'],'failed_deadline')
      self.assertTrue(deadline_record['primary_output_unchanged'])
     else:
      self.assertEqual(runs['producer']['status'],'partial_or_failed')
      self.assertIn('bounded peer-file wait expired',runs['producer']['error'])
     self.assertIn('exact fixed reference output differs',streams['consumer'][1])
     self.assertEqual(runs['consumer']['trials'][0]['calibration']['status'],'partial_or_failed')
    else:
     self.assertEqual(set(records),{'producer','consumer'})
     for role,p in children.items():
      self.assertEqual(p.returncode,0,streams[role]);value=json.loads(streams[role][0])
      self.assertEqual(value['engine_calls'],12 if role=='producer' else 12*63)
      run=runs[role];self.assertEqual(len(run['trials']),12);self.assertEqual(sum(r['warmup'] for r in run['trials']),6)
      self.assertEqual(run['status'],'complete_pending_independent_review')
      self.assertEqual(run['native_buffers']['receive_store_entries'],0)
      self.assertEqual(run['native_buffers']['allocated_host_tensor_blocks'],0)
      self.assertFalse(run['clean_timing_qualified']);self.assertFalse(run['serving_qualified']);self.assertIsNone(run['end_to_end_goodput'])
     for source,target in zip(runs['producer']['trials'],runs['consumer']['trials']):
      self.assertEqual(source['request_id'],target['request_id'])
      self.assertEqual(target['calibration']['output_ids'],list(range(1,64)))
      self.assertEqual(len(target['calibration']['post_prompt_decode_call_host_ms']),62)
      self.assertLessEqual(target['calibration']['producer_first_observation']['producer_step_return_unix_ns'],source['first_publication_return_unix_ns'])
    self.assertTrue(all(p.poll() is not None for p in children.values()))
   finally:
    for p in children.values():
     if p.poll() is None:
      os.killpg(p.pid,9)
     p.communicate(timeout=3)
 def test_native_pair_both_documents_real_file_IPC_and_completion(self):self.execute(False)
 def test_bad_consumer_output_retained_and_waiting_producer_deadline_reaped(self):self.execute(True)
if __name__=='__main__':unittest.main(verbosity=2)
