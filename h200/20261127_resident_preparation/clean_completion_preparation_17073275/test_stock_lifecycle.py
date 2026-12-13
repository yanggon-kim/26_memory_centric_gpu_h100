"""Actor orchestration CPU stand-ins only; no fake results are retained as data."""
from pathlib import Path
from types import SimpleNamespace as S,ModuleType
import importlib.util,importlib.metadata,json,os,socket,sys,tempfile,time,unittest,threading
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'));sys.path.insert(0,str(HERE/'candidate'))
p=HERE/'candidate/h200_eager_worker_host_role.py';spec=importlib.util.spec_from_file_location('actor_stock_CPU_lifecycle',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def mod(name,**values):
 module=ModuleType(name);module.__dict__.update(values);return module
class InprocClient:
 def __init__(self,scheduler):self.engine_core=S(scheduler=scheduler,batch_queue=None,async_scheduling=False,use_spec_decode=False)
class StockEngine:
 def __init__(self):
  self.scheduler=S(requests={});self.engine_core=InprocClient(self.scheduler);self.active=False;self.observer=None;self.calls=0
  self.vllm_config=S(model_config=S(enforce_eager=True,dtype='bfloat16',quantization=None),scheduler_config=S(max_num_seqs=1))
 def has_unfinished_requests(self):return self.active
 def add_request(self,rid,payload,sampling):
  assert sampling.max_tokens==1
  self.rid=rid;self.token=100*payload['prompt_token_ids'][0];self.request=S(num_computed_tokens=0,num_preemptions=0)
  self.scheduler.requests[rid]=self.request;self.active=True;return rid
 def step(self):
  self.calls+=1;self.request.num_computed_tokens=4096;self.active=False
  if self.observer:self.observer.rows.append(dict(any_preempted_request=False,requests=[dict(request_id=self.rid,computed_tokens_before_step=0,scheduled_input_queries=4096,original_prompt_tokens=4096)]))
  return [S(request_id=self.rid,outputs=[S(token_ids=[self.token],finish_reason='length')],num_cached_tokens=0,finished=True)]
class Observer:
 def __init__(self,engine):self.engine=engine;self.rows=[];engine.observer=self
 def close(self):self.engine.observer=None
class Lifecycle(unittest.TestCase):
 def execute(self,cleanup_failure):
  with tempfile.TemporaryDirectory(dir=HERE/'results') as directory:
   root=Path(directory);shared=root/'shared';shared.mkdir();package=root/'vllm';package.mkdir()
   (package/'accounting.py').write_text('pinned CPU fixture accounting\n')
   msg=root/'msgpack';msg.mkdir();(msg/'__init__.py').write_text('CPU fixture\n')
   source=(msg/'__init__.py');optional=dict(msgpack='1.1.1',module_path=str(source),package_file_sha256={'__init__.py':m.sha(source)})
   versions=dict(torch='CPU_fixture',vllm='CPU_fixture',cuda_runtime='CPU_fixture')
   proof=dict(engine_settings=dict(model='CPU_fixture'),versions=versions,optional_dependencies=optional)
   proof_path=root/'proof.json';proof_path.write_text(json.dumps(proof))
   job='17000000';uuid='GPU_CPU_fixture_producer';host=socket.gethostname()
   pair=dict(protocol=m.PROTOCOL,job_id=job,hostname=host,functional_proof=str(proof_path),consumer_control='stock',mode='pilot',acquisition=0,warmup_trials=3,timed_trials=3,deadline_unix_s=time.time()+30,shared_directory=str(shared),request_prefix='CPU_fixture',host='127.0.0.1',roles={'producer':dict(port=42001),'consumer':dict(port=42002)})
   pair_path=root/'pair.json';pair_path.write_text(json.dumps(pair))
   session=dict(slurm_job_id=job,expected_hostname=host,gpu_uuid=uuid,frozen_source_identity='CPU_fixture_source')
   session_path=root/'session.json';session_path.write_text(json.dumps(session))
   (root/'results').mkdir();(root/'runs').mkdir()
   args=S(pair_config=pair_path,role='stock',gpu_uuid=uuid,output=root/'runs/stock')
   import h200_actor_completion as completion
   spec_path,specification=completion.create(root,'stock',session,args.output,time.time()+30,kind='native_eager_host_timing_v1')
   boundary_errors=[];boundary=[]
   def acknowledge():
    try:
     until=time.time()+20
     while not Path(specification['ready']).exists():
      if time.time()>until:raise TimeoutError('CPU fixture completion never ready')
      time.sleep(.005)
     sample=dict(unix_ns=time.time_ns(),owned_ancestry={str(os.getpid()):True})
     ready=completion.inspect_ready(specification,sample,lambda pid:pid==os.getpid(),{os.getpid()})
     assert ready is not None
     boundary.append(completion.acknowledge(spec_path,specification,ready,sample))
    except BaseException as error:boundary_errors.append(repr(error))
   waiter=threading.Thread(target=acknowledge,daemon=True) if not cleanup_failure else None
   if waiter:waiter.start()
   bindings=[dict(request=dict(prompt_token_ids=[i]*4096,expected_output_ids=[100*i]+list(range(1,64)))) for i in range(2)]
   allocation=dict(job_id=job,hostname=host,state='RUNNING',effective_launch_cutoff_unix_s=time.time()+60)
   engines=[];nv_events=[];cleanup=[]
   def LLM(**settings):
    self.assertEqual(settings,proof['engine_settings']);engine=StockEngine();engines.append(engine);return S(llm_engine=engine)
   def cleanup_engine(engine,output):
    cleanup.append(engine)
    if cleanup_failure:raise RuntimeError('CPU fixture cleanup failure')
    m.write(output/'cleanup.json',dict(status='complete',errors=[],distributed_initialized_after=False))
   fake_nv=mod('pynvml',nvmlInit=lambda:nv_events.append('init'),nvmlShutdown=lambda:nv_events.append('shutdown'))
   fake_torch=mod('torch',__version__='CPU_fixture',version=S(cuda='CPU_fixture'),cuda=S(synchronize=lambda:nv_events.append('synchronize'),get_device_properties=lambda i:S(name='H200 CPU fixture',multi_processor_count=132)))
   output_kind=S(CUMULATIVE=S(name='CUMULATIVE'))
   fake_vllm=mod('vllm',__file__=str(package/'__init__.py'),__version__='CPU_fixture',LLM=LLM,SamplingParams=lambda **kw:S(**kw))
   modules={
    'pynvml':fake_nv,'torch':fake_torch,'vllm':fake_vllm,
    'vllm.config':mod('vllm.config',KVTransferConfig=S),
    'vllm.sampling_params':mod('vllm.sampling_params',RequestOutputKind=output_kind),
    'msgpack':mod('msgpack',__file__=str(source)),
    'h200_session':mod('h200_session',verify_allocation=lambda:allocation),
    'gpu_target':mod('gpu_target',select=lambda nv,u:(object(),None),verify_cuda=lambda t,u:None,describe=lambda nv,h,t:dict(uuid=uuid,name='CPU fixture')),
    'h200_producer_timing_role':mod('h200_producer_timing_role',ACCOUNTING_SOURCES={'accounting.py':m.sha(package/'accounting.py')},energy_readout=lambda nv,h:dict(status='CPU_fixture',energy_mj=None)),
    'h200_scheduler_observer':mod('h200_scheduler_observer',Observer=Observer),
    'controlled_vllm_experiments':mod('controlled_vllm_experiments',cleanup_owned_engine=cleanup_engine),
   }
   import native_finite_actor
   original_version=importlib.metadata.version
   env=dict(H200_ACTOR_COMPLETION_SPEC=str(spec_path),H200_SESSION_CONFIG=str(session_path),SLURM_JOB_ID=job,CUDA_VISIBLE_DEVICES=uuid)
   with patch.dict(sys.modules,modules),patch.dict(os.environ,env),patch.object(native_finite_actor,'frozen_guard'),patch.object(m,'admit',return_value=bindings) as admission,patch.object(importlib.metadata,'version',side_effect=lambda name:'1.1.1' if name=='msgpack' else original_version(name)):
    if cleanup_failure:
     with self.assertRaisesRegex(RuntimeError,'CPU fixture cleanup failure'):m.main(args)
    else:m.main(args)
    admission.assert_called_once()
   result=json.loads((args.output/'run.json').read_text())
   if waiter:waiter.join(22)
   self.assertFalse(boundary_errors)
   self.assertEqual(len(boundary),0 if cleanup_failure else 1)
   if cleanup_failure:self.assertFalse(Path(specification['ready']).exists())
   self.assertEqual(nv_events,['init','shutdown'] if cleanup_failure else ['init','shutdown','synchronize']);self.assertEqual(len(cleanup),1);self.assertEqual(engines[0].calls,12)
   self.assertEqual(len(result['trials']),12);self.assertEqual(sum(r['warmup'] for r in result['trials']),6)
   self.assertEqual([r['document_index'] for r in result['trials']],[0,1]*6)
   self.assertTrue(all(len(r['calibration']['steps'])==1 for r in result['trials']))
   self.assertFalse(result['clean_timing_qualified']);self.assertFalse(result['serving_qualified']);self.assertIsNone(result['end_to_end_goodput'])
   if cleanup_failure:self.assertEqual(result['status'],'cleanup_failed');self.assertIn('engine_cleanup_error',result)
   else:self.assertEqual(result['status'],'complete_pending_independent_review')
 def test_stock_lifecycle_runs_both_documents_with_warmup_and_timed_rows(self):self.execute(False)
 def test_cleanup_failure_is_retained_and_propagated(self):self.execute(True)
if __name__=='__main__':unittest.main(verbosity=2)
