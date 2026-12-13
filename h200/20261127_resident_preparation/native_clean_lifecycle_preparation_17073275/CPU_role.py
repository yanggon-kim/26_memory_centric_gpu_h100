"""Explicit CPU stand-ins for orchestration only. Never import real GPU libraries."""
from pathlib import Path
from types import SimpleNamespace as S,ModuleType
from dataclasses import dataclass
import importlib.util,importlib.metadata,json,os,sys,time
from unittest.mock import patch
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
CANDIDATE=HERE/'candidate'
sys.path.insert(0,str(REPO/'scripts'));sys.path.insert(0,str(CANDIDATE))
import h200_eager_worker_host_role as actor

def module(name,**kw):
 m=ModuleType(name);m.__dict__.update(kw);return m
@dataclass
class KVTransferConfig:
 kv_connector:str
 kv_role:str
 kv_rank:int
 kv_parallel_size:int
 kv_port:int
class InprocClient:
 def __init__(self,scheduler):self.engine_core=S(scheduler=scheduler,batch_queue=None,async_scheduling=False,use_spec_decode=False)
class Observer:
 def __init__(self,engine):self.engine=engine;self.rows=[];engine.observer=self
 def close(self):self.engine.observer=None
class Native:
 def __init__(self,role,port):
  self.role=role;self.send_type='PUT_ASYNC';self.zmq_address=f'127.0.0.1:{port}'
  self.buffer_size_threshold=4096;self.pool=S(max_block_size=8192,allocated_blocks={})
  self.nccl_num_channels=1;self.send_request_id_to_tensor_ids={};self.recv_request_id_to_tensor_ids={};self.recv_store={}
 def get_finished(self,ids,layers):
  assert self.role=='consumer' and len(ids)==12 and len(layers)==64
  assert ids==set(self.recv_request_id_to_tensor_ids)
  self.recv_store.clear();self.pool.allocated_blocks.clear()
class Engine:
 def __init__(self,role,native,wrong_output):
  self.role=role;self.native=native;self.wrong_output=wrong_output;self.scheduler=S(requests={});self.engine_core=InprocClient(self.scheduler)
  self.active=False;self.observer=None;self.calls=0
  layers={f'model.layers.{i}.self_attn.attn':S(kv_cache=object()) for i in range(64)}
  self.vllm_config=S(model_config=S(enforce_eager=True,dtype='bfloat16',quantization=None),scheduler_config=S(max_num_seqs=1),compilation_config=S(static_forward_context=layers))
 def has_unfinished_requests(self):return self.active
 def add_request(self,rid,payload,sampling):
  assert not self.active and sampling.max_tokens==(1 if self.role=='producer' else 63)
  self.rid=rid;self.index=0;self.token=100*payload['prompt_token_ids'][0]
  assert len(payload['prompt_token_ids'])==(4096 if self.role=='producer' else 4097)
  self.request=S(num_computed_tokens=0,num_preemptions=0);self.scheduler.requests[rid]=self.request;self.active=True
  return rid
 def step(self):
  index=self.index;self.index+=1;self.calls+=1
  producer=self.role=='producer';self.request.num_computed_tokens=4096 if producer else 4097+index
  self.active=not producer and self.index<63
  ids=[self.token] if producer else list(range(1,self.index+1))
  if self.wrong_output and not producer:ids[-1]+=1
  layers=list(self.vllm_config.compilation_config.static_forward_context)
  if producer:self.native.send_request_id_to_tensor_ids[self.rid]={self.rid+'#'+name for name in layers}
  elif index==0:
   self.native.recv_request_id_to_tensor_ids[self.rid]={self.rid+'#'+name for name in layers}
   self.native.recv_store[self.rid]='CPU_fixture_no_tensor';self.native.pool.allocated_blocks[self.rid]='CPU_fixture_no_host_buffer'
  if self.observer:
   query=dict(request_id=self.rid,computed_tokens_before_step=0 if producer else 4096+index,scheduled_input_queries=4096 if producer else 1,original_prompt_tokens=4096 if producer else 4097,prompt_input_queries=4096 if producer else int(index==0),post_prompt_input_queries=0 if producer else int(index>0))
   self.observer.rows.append(dict(any_preempted_request=False,requests=[query]))
  return [S(request_id=self.rid,outputs=[S(token_ids=ids,finish_reason=None if self.active else 'length')],num_cached_tokens=0 if producer else 4096,finished=not self.active)]

def main():
 config=json.loads(Path(sys.argv[1]).read_text());role=config['role'];root=Path(config['root'])
 pair_path=root/'pair.json';pair=json.loads(pair_path.read_text());session=json.loads(Path(config['session']).read_text());proof=json.loads(Path(pair['functional_proof']).read_text())
 package=root/'vllm';msg=root/'msgpack';native=Native(role,pair['roles'][role]['port']);engine=Engine(role,native,config['wrong_output'])
 bindings=[dict(request=dict(prompt_token_ids=[i]*4096,expected_output_ids=[100*i]+list(range(1,64)))) for i in range(2)]
 allocation=dict(job_id=pair['job_id'],hostname=pair['hostname'],state='RUNNING',effective_launch_cutoff_unix_s=pair['deadline_unix_s'])
 connector=S(is_producer=role=='producer',p2p_nccl_engine=native)
 def LLM(**settings):
  assert settings['model']=='CPU_fixture' and isinstance(settings['kv_transfer_config'],KVTransferConfig)
  return S(llm_engine=engine)
 def cleanup(e,output):actor.write(output/'cleanup.json',dict(status='complete',errors=[],distributed_initialized_after=False))
 fake_torch=module('torch',__version__='CPU_fixture',version=S(cuda='CPU_fixture'),cuda=S(synchronize=lambda:None,get_device_properties=lambda i:S(name='H200 CPU fixture',multi_processor_count=132)))
 p2p='vllm.distributed.kv_transfer.kv_connector.v1.p2p'
 conn=module(p2p+'.p2p_nccl_connector',__file__=str(package/'connector.py'));eng=module(p2p+'.p2p_nccl_engine',__file__=str(package/'engine.py'))
 mods={
  'torch':fake_torch,'pynvml':module('pynvml',nvmlInit=lambda:None,nvmlShutdown=lambda:None),
  'vllm':module('vllm',__file__=str(package/'__init__.py'),__version__='CPU_fixture',LLM=LLM,SamplingParams=lambda **kw:S(**kw)),
  'vllm.config':module('vllm.config',KVTransferConfig=KVTransferConfig),
  'vllm.sampling_params':module('vllm.sampling_params',RequestOutputKind=S(CUMULATIVE=S(name='CUMULATIVE'))),
  'msgpack':module('msgpack',__file__=str(msg/'__init__.py')),
  'vllm.distributed.kv_transfer':module('vllm.distributed.kv_transfer',get_kv_transfer_group=lambda:connector),
  p2p:module(p2p,p2p_nccl_connector=conn,p2p_nccl_engine=eng),
  'h200_native_model_pilot':module('h200_native_model_pilot',CONNECTOR_SHA=actor.sha(conn.__file__),ENGINE_SHA=actor.sha(eng.__file__)),
  'h200_session':module('h200_session',verify_allocation=lambda:allocation),
  'gpu_target':module('gpu_target',select=lambda nv,u:(object(),None),verify_cuda=lambda t,u:None,describe=lambda nv,h,t:dict(uuid=session['gpu_uuid'],name='CPU fixture')),
  'h200_producer_timing_role':module('h200_producer_timing_role',ACCOUNTING_SOURCES={'accounting.py':actor.sha(package/'accounting.py')},energy_readout=lambda nv,h:dict(status='CPU_fixture',energy_mj=None)),
  'h200_scheduler_observer':module('h200_scheduler_observer',Observer=Observer),
  'controlled_vllm_experiments':module('controlled_vllm_experiments',cleanup_owned_engine=cleanup),
 }
 import native_finite_actor
 version=importlib.metadata.version
 args=S(pair_config=pair_path,role=role,gpu_uuid=session['gpu_uuid'],output=Path(config['output']))
 env=dict(H200_SESSION_CONFIG=config['session'],H200_ACTOR_COMPLETION_SPEC=config['completion_spec'],CUDA_VISIBLE_DEVICES=session['gpu_uuid'],SLURM_JOB_ID=pair['job_id'])
 with patch.dict(sys.modules,mods),patch.dict(os.environ,env),patch.object(native_finite_actor,'frozen_guard'),patch.object(actor,'admit',return_value=bindings),patch.object(importlib.metadata,'version',side_effect=lambda n:'1.1.1' if n=='msgpack' else version(n)):
  actor.main(args)
 assert 'torch' not in sys.modules,'Real GPU library unexpectedly imported'
 print(json.dumps(dict(classification='CPU_fixture_only',role=role,engine_calls=engine.calls)))
if __name__=='__main__':main()
