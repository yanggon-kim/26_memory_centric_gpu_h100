from pathlib import Path
from types import SimpleNamespace as S
import copy,importlib.util,json,sys,unittest
ROOT=Path(__file__).resolve().parent
REPO=next(p for p in ROOT.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
spec=importlib.util.spec_from_file_location('prospective_host_clock',ROOT/'candidate/worker_host_clock.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Clock:
 def __init__(self):self.ns=1000*10**9
 def time(self):return self.ns/1e9
 def time_ns(self):return self.ns
 def perf_counter_ns(self):return self.ns
class InprocClient:
 def __init__(self,scheduler):self.engine_core=S(scheduler=scheduler,batch_queue=None,async_scheduling=False,use_spec_decode=False)
class Engine:
 def __init__(self,role,clock,expected):
  self.role=role;self.clock=clock;self.expected=expected;self.scheduler=S(requests={});self.engine_core=InprocClient(self.scheduler)
  self.vllm_config=S(model_config=S(enforce_eager=True,dtype='bfloat16',quantization=None),scheduler_config=S(max_num_seqs=1))
  self.index=0;self.active=False;self.calls=0;self.added=0;self.mutate=lambda r:r;self.observer=None;self.fail_call=None
 def has_unfinished_requests(self):return self.active
 def add_request(self,rid,payload,sampling):
  self.added+=1;self.rid=rid;self.count=sampling.max_tokens;self.index=0;self.active=True;self.payload=payload
  self.request=S(num_computed_tokens=0,num_preemptions=0);self.scheduler.requests[rid]=self.request;return rid
 def step(self):
  self.calls+=1;self.clock.ns+=10_000_000
  if self.fail_call==self.calls:raise RuntimeError('bounded backend failure')
  self.index+=1;self.active=self.index<self.count
  self.request.num_computed_tokens=4096+self.index if self.role=='consumer' else 4096
  if self.observer:self.observer.rows.append({'call':self.calls})
  ids=self.expected[1:self.index+1] if self.role=='consumer' else self.expected[:1]
  return [self.mutate(S(request_id=self.rid,outputs=[S(token_ids=ids,finish_reason=None if self.active else 'length')],num_cached_tokens=4096 if self.role=='consumer' else 0,finished=not self.active))]
class Observer:
 def __init__(self,engine):self.rows=[];self.closed=False;self.engine=engine;engine.observer=self
 def close(self):self.closed=True;self.engine.observer=None
class Cases(unittest.TestCase):
 def fixture(self,role='consumer',warmup=False):
  clock=Clock();expected=list(range(64));engine=Engine(role,clock,expected);saved=[]
  arguments=dict(role=role,rid='owned_request',prompt=[3]*4096,expected=expected,warmup=warmup,deadline_unix_s=1100,persist=lambda row:saved.append(copy.deepcopy(row)),clock=clock)
  if role=='consumer':arguments['producer_first']=dict(request_id='owned_request',first_token=0,producer_step_return_unix_ns=clock.ns-1)
  sampling=S(max_tokens=63 if role=='consumer' else 1,temperature=0,repetition_penalty=1.,ignore_eos=True,detokenize=False,seed=20261013,output_kind=S(name='CUMULATIVE'))
  return engine,sampling,arguments,saved
 def invoke(self,fixture):
  engine,sampling,args,_=fixture;return m.run_one(engine,engine.scheduler,sampling,**args)
 def test_handoff_query_and_62_decode_calls_remain_distinct(self):
  f=self.fixture();r=self.invoke(f)
  self.assertEqual(len(r['steps']),63);self.assertEqual(r['steps'][0]['phase'],'handoff_first_query')
  self.assertEqual(r['first_handoff_call_host_ms'],10.);self.assertEqual(r['post_prompt_decode_call_host_ms'],[10.]*62)
  self.assertFalse(r['clean_timing_qualified']);self.assertFalse(r['serving_qualified']);self.assertIsNone(r['end_to_end_goodput'])
  self.assertEqual(f[0].payload['prompt_token_ids'],[3]*4096+[0]);self.assertEqual(r['output_ids'],list(range(1,64)))
 def test_stock_and_producer_have_one_prefill_first_token_call(self):
  for role in ['stock','producer']:
   f=self.fixture(role);r=self.invoke(f);self.assertEqual(len(r['steps']),1);self.assertEqual(r['steps'][0]['phase'],'prefill_and_first_token');self.assertEqual(r['post_prompt_decode_call_host_ms'],[])
 def test_timed_observer_rejected_before_admission(self):
  f=self.fixture();f[2]['observer_factory']=Observer
  with self.assertRaisesRegex(AssertionError,'cannot install observers'):self.invoke(f)
  self.assertEqual(f[0].added,0)
 def test_warmup_observer_is_closed(self):
  f=self.fixture(warmup=True);observers=[]
  def factory(e):observers.append(Observer(e));return observers[-1]
  f[2]['observer_factory']=factory;r=self.invoke(f);self.assertTrue(observers[0].closed);self.assertTrue(r['warmup_observer_closed']);self.assertEqual(len(observers[0].rows),63)
 def test_wrong_backend_output_is_retained_before_rejection(self):
  f=self.fixture()
  def corrupt(r):r.outputs[0].token_ids=[999];return r
  f[0].mutate=corrupt
  with self.assertRaisesRegex(AssertionError,'output differs'):self.invoke(f)
  self.assertEqual(f[3][-1]['output_ids'],[999]);self.assertEqual(f[3][-1]['status'],'partial_or_failed')
 def test_first_handoff_must_be_actual_matching_producer_record(self):
  for field,value in [('request_id','other'),('first_token',999),('producer_step_return_unix_ns',0)]:
   f=self.fixture();f[2]['producer_first'][field]=value
   with self.assertRaises(AssertionError):self.invoke(f)
   self.assertEqual(f[0].added,0)
 def test_wrong_cache_accounting_cannot_be_called_decode(self):
  f=self.fixture()
  def corrupt(r):r.num_cached_tokens=0;return r
  f[0].mutate=corrupt
  with self.assertRaises(AssertionError):self.invoke(f)
  self.assertEqual(f[3][-1]['steps'][0]['returned_requests'][0]['num_cached_tokens'],0)
 def test_backend_exception_preserves_active_call_and_prior_steps(self):
  f=self.fixture();f[0].fail_call=2
  with self.assertRaisesRegex(RuntimeError,'bounded backend'):self.invoke(f)
  r=f[3][-1];self.assertEqual(len(r['steps']),1);self.assertEqual(r['active_call']['index'],1);self.assertEqual(r['error_type'],'RuntimeError')
 def test_nonempty_engine_cannot_enter_single_seat_calibration(self):
  f=self.fixture();f[0].active=True
  with self.assertRaisesRegex(AssertionError,'empty engine'):self.invoke(f)
  self.assertEqual(f[0].added,0)
 def test_compiled_multi_seat_or_async_engine_rejected(self):
  for change in ['compiled','multiseat','async','speculative','scheduler']:
   f=self.fixture();e=f[0]
   if change=='compiled':e.vllm_config.model_config.enforce_eager=False
   elif change=='multiseat':e.vllm_config.scheduler_config.max_num_seqs=2
   elif change=='async':e.engine_core.engine_core.async_scheduling=True
   elif change=='speculative':e.engine_core.engine_core.use_spec_decode=True
   else:e.engine_core.engine_core.scheduler=S(requests={})
   with self.assertRaises(AssertionError):self.invoke(f)
   self.assertEqual(e.added,0)
 def test_declared_deadline_rejects_before_engine_admission(self):
  f=self.fixture();f[2]['deadline_unix_s']=999
  with self.assertRaises(AssertionError):self.invoke(f)
  self.assertEqual(f[0].added,0);self.assertEqual(f[3][-1]['status'],'partial_or_failed')
 def test_sampling_must_preserve_greedy_full_reference_contract(self):
  for key,value in [('max_tokens',1),('temperature',1),('ignore_eos',False),('detokenize',True),('seed',1),('output_kind',S(name='FINAL_ONLY'))]:
   f=self.fixture();setattr(f[1],key,value)
   with self.assertRaises(AssertionError):self.invoke(f)
   self.assertEqual(f[0].added,0)
if __name__=='__main__':unittest.main(verbosity=2)
