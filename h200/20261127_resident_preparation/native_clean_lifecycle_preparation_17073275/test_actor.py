from pathlib import Path
from types import SimpleNamespace as S
import copy,hashlib,importlib.util,json,os,shutil,subprocess,sys,tempfile,unittest
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'));sys.path.insert(0,str(HERE/'candidate'))
p=HERE/'candidate/h200_eager_worker_host_role.py';spec=importlib.util.spec_from_file_location('prospective_clean_actor',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class StreamContext:
 def __init__(self,events):self.events=events
 def __enter__(self):self.events.append('stream_enter')
 def __exit__(self,*args):self.events.append('stream_exit')
class Cuda:
 def __init__(self,events):self.events=events
 def stream(self,stream):assert stream=='owned_stream';return StreamContext(self.events)
 def current_stream(self):return 'owned_stream'
 def set_stream(self,stream):assert stream=='owned_stream';self.events.append('set_stream')
class Green:
 def __init__(self,events):self.events=events
 def set_context(self):self.events.append('push_context')
 def pop_context(self):self.events.append('pop_context')
class Engine:
 def __init__(self,events):self.events=events;self.fail=False;self.result=object()
 def step(self):
  self.events.append('engine_step')
  if self.fail:raise RuntimeError('original backend failure')
  return self.result
class Actor(unittest.TestCase):
 def green(self,count=112):
  events=[];queries=[];torch=S(cuda=Cuda(events))
  def create(t,f,**kw):
   self.assertEqual(kw,dict(make_current=True,force_green=True,rounding='nearest'));self.assertEqual(f,count/132)
   return Green(events),'owned_stream',dict(device_sm_count=132,actual_sm_count=count,green_context_id=2)
  def proof(s):queries.append(s);return dict(actual_sm_count=count,green_context_id=2)
  return m.GreenCall(torch,count,create,proof),events,queries
 def fixture(self):
  proof=json.loads((HERE/'results/historical_proof.json').read_text());uuids=proof['allocated_GPU_UUIDs']
  documents=[dict(document_index=i,reference_run=r['source'],reference_run_sha256=r['source_sha256'],strict_HF_reference=r['HF_reference'],strict_HF_reference_sha256=r['HF_reference_sha256']) for i,r in enumerate(proof['references'])]
  pair=dict(protocol=m.PROTOCOL,synthetic_payload=False,job_id=proof['job_id'],hostname=proof['hostname'],consumer_control='stock',roles={r:dict(gpu_uuid=u,port=42001+i) for i,(r,u) in enumerate(zip(('producer','consumer'),uuids))},host='127.0.0.1',request_prefix='CPU_binding_fixture',context=4096,generated_tokens=64,mode='pilot',warmup_trials=3,timed_trials=3,acquisition=0,documents=documents,deadline_unix_s=150.)
  session=dict(slurm_job_id=proof['job_id'],expected_hostname=proof['hostname'],frozen_source_identity=proof['numerical_identity'],allocated_GPU_UUIDs=uuids,gpu_uuid=uuids[1])
  allocation=dict(job_id=proof['job_id'],hostname=proof['hostname'],state='RUNNING',effective_launch_cutoff_unix_s=200.,scheduler_end_unix_s=220.)
  return proof,pair,session,allocation
 def test_green_context_push_stream_call_pop_order_and_no_per_call_queries(self):
  control,events,queries=self.green();engine=Engine(events);control.attach(engine)
  self.assertIs(engine.step(),engine.result);self.assertIs(engine.step(),engine.result)
  self.assertEqual(events,['stream_enter','push_context','set_stream','engine_step','pop_context','push_context','set_stream','engine_step','pop_context'])
  self.assertEqual(len(queries),1)
  receipt=control.close();self.assertTrue(receipt['wrapper_removed']);self.assertEqual(receipt['total_calls'],2)
  self.assertEqual(events[-1],'stream_exit');self.assertIs(engine.step(),engine.result)
 def test_end_fence_explicitly_selects_green_context_and_pops_on_error(self):
  control,events,_=self.green()
  control.torch.cuda.synchronize=lambda:events.append('synchronize')
  control.close();control.synchronize()
  self.assertEqual(events[-3:],['push_context','synchronize','pop_context'])
  def failed():raise RuntimeError('CPU fixture fence failure')
  control.torch.cuda.synchronize=failed
  with self.assertRaisesRegex(RuntimeError,'fence failure'):control.synchronize()
  self.assertEqual(events[-1],'pop_context')
 def test_green_pop_on_backend_error_and_restore_original_step(self):
  control,events,queries=self.green(132);engine=Engine(events);control.attach(engine);engine.fail=True
  with self.assertRaisesRegex(RuntimeError,'original backend'):engine.step()
  self.assertEqual(events[-1],'pop_context');control.close();self.assertEqual(events[-1],'stream_exit')
  self.assertIs(engine.step.__func__,Engine.step);self.assertEqual(len(queries),1)
 def test_unowned_replacement_is_not_overwritten(self):
  control,events,_=self.green();engine=Engine(events);control.attach(engine)
  replacement=lambda:None;engine.step=replacement
  with self.assertRaisesRegex(AssertionError,'wrapper replaced'):control.close()
  self.assertIs(engine.step,replacement);self.assertEqual(events[-1],'stream_exit')
 def test_unsupported_SM_count_rejected_before_context_creation(self):
  for value in [80,True,0,144]:
   with self.assertRaises(AssertionError):m.GreenCall(None,value,lambda *a,**k:self.fail('context must not be created'),None)
 def test_both_documents_bind_to_distinct_checked_references(self):
  p,pair,session,a=self.fixture();rows=m.bind_documents(p,pair,session,'consumer',a,100.)
  self.assertEqual([r['document_index'] for r in rows],[0,1]);self.assertNotEqual(rows[0]['request']['prompt_token_ids'],rows[1]['request']['prompt_token_ids'])
  self.assertTrue(all(not r['clean_timing_qualified'] for r in rows))
 def test_document_overrides_cannot_change_job_or_reference_order(self):
  for change in ['override','duplicate','reverse']:
   p,pair,session,a=self.fixture()
   if change=='override':pair['documents'][0]['job_id']='other'
   elif change=='duplicate':pair['documents'][1]=copy.deepcopy(pair['documents'][0])
   else:pair['documents'].reverse()
   with self.assertRaises(AssertionError):m.bind_documents(p,pair,session,'consumer',a,100.)
 def test_unregistered_actor_cannot_use_older_numerical_epoch(self):
  proof,pair,session,a=self.fixture()
  with tempfile.TemporaryDirectory(dir=HERE/'results') as directory:
   directory=Path(directory);scripts=directory/'scripts';scripts.mkdir()
   for name in ['h200_eager_worker_host_role.py','worker_host_clock.py','closed_finite_proof.py']:shutil.copyfile(HERE/'candidate'/name,scripts/name)
   session['frozen_source_root']=str(directory)
   pair['functional_proof']=str(HERE/'results/historical_proof.json');pair['functional_proof_sha256']=m.sha(pair['functional_proof'])
   pair_path=directory/'pair.json';pair_path.write_text(json.dumps(pair))
   args=S(role='consumer',gpu_uuid=session['gpu_uuid'],pair_config=pair_path,pair_sha256=m.sha(pair_path))
   with self.assertRaisesRegex(AssertionError,'absent from certified'):m.admit(args,session,pair,proof,a,100.)
 def test_frozen_proof_helper_import_and_binding_need_no_git_directory(self):
  proof,pair,session,a=self.fixture()
  with tempfile.TemporaryDirectory(prefix='h200_actor_frozen_CPU_') as directory:
   p=Path(directory)/'closed_finite_proof.py';shutil.copyfile(HERE/'candidate/closed_finite_proof.py',p)
   s=importlib.util.spec_from_file_location('frozen_actor_binding_helper',p);helper=importlib.util.module_from_spec(s)
   original_is_dir=Path.is_dir
   with patch.object(Path,'is_dir',new=lambda path:False if path.name=='.git' else original_is_dir(path)):
    s.loader.exec_module(helper)
   self.assertIsNone(helper.REPO)
   one=dict(pair,**pair['documents'][0]);r=helper.bind_for_actor(proof,one,session,'consumer',a,100.)
   self.assertEqual(r['document_index'],0);self.assertFalse(r['live_scheduler_query_performed'])
 def test_help_exits_without_session_or_GPU_import(self):
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1');env.pop('H200_SESSION_CONFIG',None)
  command=[sys.executable,'-B',str(HERE/'candidate/h200_eager_worker_host_role.py'),'--help']
  result=subprocess.run(command,env=env,text=True,capture_output=True,timeout=10)
  self.assertEqual(result.returncode,0);self.assertIn('--pair-config',result.stdout)
 def test_no_GPU_library_was_imported_by_CPU_checks(self):
  self.assertNotIn('torch',sys.modules);self.assertNotIn('vllm',sys.modules)
if __name__=='__main__':unittest.main(verbosity=2)
