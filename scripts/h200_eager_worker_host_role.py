"""Prospective bounded eager producer/consumer host-call calibration actor.

Frozen promotion, same-allocation proof and a separate owned controller are
required. No Slurm submission, profiling or serving-goodput qualification.
"""
import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import socket
import threading
import time
import traceback

SOURCE_AT_IMPORT=Path(__file__).read_bytes()
PROTOCOL='matched_eager_worker_host_timing_v1'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temporary=p.with_name(p.name+'.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(p)


def bind_documents(proof,pair,session,role,allocation,now):
    from closed_finite_proof import bind_for_actor
    assert pair['protocol']==PROTOCOL and pair['host']=='127.0.0.1'
    assert set(pair['roles'])=={'producer','consumer'}
    documents=pair['documents'];assert [d['document_index'] for d in documents]==[0,1]
    keys={'document_index','reference_run','reference_run_sha256','strict_HF_reference','strict_HF_reference_sha256'}
    assert all(set(document)==keys for document in documents)
    from h200_native_pd_contract import request_id
    request_id(pair['request_prefix'],pair['host'],pair['roles']['producer']['port'],pair['host'],pair['roles']['consumer']['port'])
    return [bind_for_actor(proof,dict(pair,**document),session,role,allocation,now) for document in documents]


def admit(args,session,pair,proof,allocation,now):
    assert args.role in ('stock','producer','consumer')
    assert args.gpu_uuid==session['gpu_uuid']
    assert sha(args.pair_config)==args.pair_sha256
    assert pair['functional_proof_sha256']==sha(pair['functional_proof'])
    assert proof['numerical_files'] and hashlib.sha256(json.dumps(proof['numerical_files'],sort_keys=True).encode()).hexdigest()==proof['numerical_identity']
    scripts=Path(session['frozen_source_root'])/'scripts'
    for name in ('h200_eager_worker_host_role.py','worker_host_clock.py','closed_finite_proof.py'):
        assert 'scripts/'+name in proof['numerical_files'], 'timing actor is absent from certified numerical epoch'
        assert sha(scripts/name)==proof['numerical_files']['scripts/'+name]
    bindings=bind_documents(proof,pair,session,args.role,allocation,now)
    assert all(b['status']=='supplied_allocation_observation_matches_closed_functional_inputs' for b in bindings)
    return bindings


class GreenCall:
    """Same context/stream actions as the functional path; no per-call observer."""
    def __init__(self,torch,requested,create,stream_proof):
        assert type(requested) is int and requested in (112,132)
        self.torch=torch;self.requested=requested;self.stack=contextlib.ExitStack()
        self.engine=self.original=self.wrapper=None;self.calls=0;self.stream_proof=stream_proof
        self.green,self.stream,self.allocation=create(torch,requested/132,make_current=True,force_green=True,rounding='nearest')
        assert self.allocation['device_sm_count']==132 and self.allocation['actual_sm_count']==requested
        self.stack.enter_context(torch.cuda.stream(self.stream))
        self.initial_stream=stream_proof(torch.cuda.current_stream())
        assert self.initial_stream['actual_sm_count']==requested
        assert self.initial_stream['green_context_id']==self.allocation['green_context_id']
    def attach(self,engine):
        assert self.engine is None
        self.engine=engine;self.original=engine.step
        def call(*args,**kwargs):
            self.calls+=1;self.green.set_context()
            try:
                self.torch.cuda.set_stream(self.stream)
                return self.original(*args,**kwargs)
            finally:self.green.pop_context()
        self.wrapper=call;engine.step=call
    def synchronize(self):
        # End-of-role fence only; resources remain retained after wrapper close.
        self.green.set_context()
        try:self.torch.cuda.synchronize()
        finally:self.green.pop_context()
    def close(self):
        try:
            if self.engine is not None:
                assert self.engine.step is self.wrapper, 'owned step wrapper replaced'
                self.engine.step=self.original
        finally:self.stack.close()
        return dict(requested_sm_count=self.requested,allocation=self.allocation,
            initial_stream=self.initial_stream,total_calls=self.calls,wrapper_removed=True,
            actual_kernel_placement_qualified=False,clean_timing_qualified=False,
            scope='Startup grant and identical per-call context/stream actions only. No per-call NVTX, endpoint query, tensor recording or synchronization. Actual kernel placement requires separate matching functional trace review.')


def main(args):
    session_path=Path(os.environ['H200_SESSION_CONFIG']);session=load(session_path)
    from native_finite_actor import frozen_guard
    frozen_guard(__file__,session)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==session['gpu_uuid']==args.gpu_uuid
    import h200_session
    allocation=h200_session.verify_allocation();assert allocation is not None
    from h200_actor_completion import host_timing_admission,host_timing_complete
    completion=host_timing_admission(args.output,session)
    pair_bytes=args.pair_config.read_bytes();pair=json.loads(pair_bytes);args.pair_sha256=hashlib.sha256(pair_bytes).hexdigest()
    proof=load(pair['functional_proof'])
    bindings=admit(args,session,pair,proof,allocation,time.time())
    assert pair['hostname']==socket.gethostname() and pair['job_id']==os.environ['SLURM_JOB_ID']
    deadline=min(pair['deadline_unix_s'],allocation['effective_launch_cutoff_unix_s'],time.time()+900,completion['deadline_unix_s'])
    assert deadline>time.time()
    args.output.mkdir(parents=True,exist_ok=False)
    ledger=dict(status='preparing',protocol=PROTOCOL,role=args.role,gpu_uuid=args.gpu_uuid,
        actor_pid=os.getpid(),job_id=pair['job_id'],source_identity=session['frozen_source_identity'],pair_sha256=sha(args.pair_config),
        functional_proof_sha256=sha(pair['functional_proof']),consumer_control=pair['consumer_control'],
        actual_loaded_actor_sha256=hashlib.sha256(SOURCE_AT_IMPORT).hexdigest(),
        mode=pair['mode'],acquisition=pair['acquisition'],warmup_trials=pair['warmup_trials'],timed_trials=pair['timed_trials'],
        allocation_verification=allocation,trials=[],current_trial=None,
        clean_timing_qualified=False,serving_qualified=False,decoder_GPU_event_ms=None,
        end_to_end_goodput=None,transfer_drain_qualified=False,primary_J_per_token=None,
        scope='One-seat eager host-call calibration with real native KV for producer/consumer roles. First handoff and62later calls stay separate. File IPC, CPU bookkeeping and host send-readiness are outside per-call windows. No offered trace, capacity, deployed TTFT/goodput, physical traffic or energy admission.')
    def save():write(args.output/'run.json',ledger)
    save();finished=threading.Event()
    def watchdog():
        if not finished.wait(max(0,deadline-time.time())):
            try:
                # The measurement thread exclusively owns run.json. Never
                # serialize its mutable ledger concurrently or overwrite a
                # published ready hash. Supervisor exit124 remains a failure.
                write(args.output/'deadline.json',dict(status='failed_deadline',
                    actor_pid=os.getpid(),deadline_unix_s=deadline,
                    observed_unix_ns=time.time_ns(),primary_output_unchanged=True))
            finally:os._exit(124)
    threading.Thread(target=watchdog,daemon=True).start()
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu_uuid,CUDA_DEVICE_ORDER='PCI_BUS_ID',VLLM_HOST_IP='127.0.0.1',
        VLLM_DISABLE_REQUEST_ID_RANDOMIZATION='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1')
    llm=None;nv=None;green=None
    try:
        import pynvml as nv
        nv.nvmlInit()
        from gpu_target import select,verify_cuda,describe
        handle,_=select(nv,args.gpu_uuid)
        import torch
        verify_cuda(torch,args.gpu_uuid)
        properties=torch.cuda.get_device_properties(0)
        assert 'H200' in properties.name and properties.multi_processor_count==132
        if args.role=='consumer' and pair['consumer_control']!='stock':
            from shoreline_green import create,stream_proof
            green=GreenCall(torch,132 if pair['consumer_control']=='green132' else 112,create,stream_proof)
        import vllm,msgpack
        from importlib.metadata import version
        from vllm.config import KVTransferConfig
        from vllm.sampling_params import RequestOutputKind
        from h200_producer_timing_role import ACCOUNTING_SOURCES,energy_readout
        package=Path(vllm.__file__).parent
        accounting={name:sha(package/name) for name in ACCOUNTING_SOURCES};assert accounting==ACCOUNTING_SOURCES
        versions=dict(torch=torch.__version__,vllm=vllm.__version__,cuda_runtime=torch.version.cuda);assert versions==proof['versions']
        optional=dict(msgpack=version('msgpack'),module_path=msgpack.__file__,package_file_sha256={p.name:sha(p) for p in sorted(Path(msgpack.__file__).parent.iterdir()) if p.is_file()})
        assert optional==proof['optional_dependencies'] and optional['msgpack']=='1.1.1'
        settings=dict(proof['engine_settings']);native=None
        if args.role!='stock':
            from vllm.distributed.kv_transfer import get_kv_transfer_group
            from vllm.distributed.kv_transfer.kv_connector.v1.p2p import p2p_nccl_connector,p2p_nccl_engine
            from h200_native_model_pilot import CONNECTOR_SHA,ENGINE_SHA
            assert sha(p2p_nccl_connector.__file__)==CONNECTOR_SHA and sha(p2p_nccl_engine.__file__)==ENGINE_SHA
            cfg=KVTransferConfig(kv_connector='P2pNcclConnector',kv_role='kv_'+args.role,kv_rank=0 if args.role=='producer' else 1,kv_parallel_size=2,kv_port=pair['roles'][args.role]['port'])
            settings['kv_transfer_config']=cfg;ledger['KV_transfer_config']=dataclasses.asdict(cfg)
        llm=vllm.LLM(**settings);engine=llm.llm_engine
        from native_finite_actor import observed_eager_worker_settings
        ledger['observed_engine_settings']=observed_eager_worker_settings(engine)
        assert type(engine.engine_core).__name__=='InprocClient'
        core=engine.engine_core.engine_core;scheduler=core.scheduler
        assert core.batch_queue is None and not core.async_scheduling and not core.use_spec_decode
        if green is not None:green.attach(engine)
        shared=Path(pair['shared_directory']);assert shared.is_dir()
        from h200_native_transport_probe import wait_json,all_native_sends_completed
        from h200_native_pd_contract import request_id
        from h200_scheduler_observer import Observer
        from native_finite_review import validate_queries
        from worker_host_clock import run_one
        layers=[]
        if args.role!='stock':
            connector=get_kv_transfer_group();native=connector.p2p_nccl_engine
            assert connector.is_producer==(args.role=='producer') and native.send_type=='PUT_ASYNC'
            assert native.zmq_address==f"127.0.0.1:{pair['roles'][args.role]['port']}"
            transport=dict(send_type=native.send_type,GPU_staging_threshold_bytes=native.buffer_size_threshold,pinned_host_pool_bytes=native.pool.max_block_size,configured_nccl_channels=native.nccl_num_channels)
            assert transport==proof['effective_native_transport'][args.role];ledger['effective_native_transport']=transport
            import re
            layers=[name for name,layer in engine.vllm_config.compilation_config.static_forward_context.items() if getattr(layer,'kv_cache',None) is not None]
            assert len(layers)==64 and {int(re.search(r'\.layers\.(\d+)\.',name).group(1)) for name in layers}==set(range(64))
            write(shared/(args.role+'_ready.json'),dict(job_id=pair['job_id'],gpu_uuid=args.gpu_uuid,pair_sha256=ledger['pair_sha256']))
            peer='consumer' if args.role=='producer' else 'producer'
            ready=wait_json(shared/(peer+'_ready.json'),deadline)
            assert ready['job_id']==pair['job_id'] and ready['pair_sha256']==ledger['pair_sha256'] and ready['gpu_uuid']==pair['roles'][peer]['gpu_uuid']
        ledger.update(status='running_calibration',hardware=describe(nv,handle,torch),versions=versions,optional_dependencies=optional,request_accounting_source_sha256=accounting)
        save();owned_ids=[]
        for trial in range(pair['warmup_trials']+pair['timed_trials']):
            for document_index,binding in enumerate(bindings):
                prompt=binding['request']['prompt_token_ids'];expected=binding['request']['expected_output_ids']
                marker=('w' if trial<3 else 't')+str(trial)+'_d'+str(document_index)
                rid=request_id(pair['request_prefix']+'_'+marker,pair['host'],pair['roles']['producer']['port'],pair['host'],pair['roles']['consumer']['port']);owned_ids.append(rid)
                record=dict(trial=trial,document_index=document_index,request_id=rid,warmup=trial<3,status='preparing',raw_energy_counter=dict(before=energy_readout(nv,handle),after=None),calibration=None)
                ledger['trials'].append(record);ledger['current_trial']=record;save()
                first=None
                if args.role=='consumer':
                    first=wait_json(shared/(marker+'_first.json'),deadline)
                    assert first['pair_sha256']==ledger['pair_sha256'] and first['document_index']==document_index
                sampling=vllm.SamplingParams(temperature=0,repetition_penalty=1.,ignore_eos=True,detokenize=False,max_tokens=63 if args.role=='consumer' else 1,seed=20261013,output_kind=RequestOutputKind.CUMULATIVE)
                observers=[]
                def factory(e):observers.append(Observer(e));return observers[-1]
                def persist(value):
                    record['calibration']=value
                    if value['status'] in ('partial_or_failed','cleanup_failed'):save()
                record['hardware_before']=describe(nv,handle,torch)
                measured=run_one(engine,scheduler,sampling,role=args.role,rid=rid,prompt=prompt,expected=expected,warmup=trial<3,deadline_unix_s=deadline,persist=persist,observer_factory=factory if trial<3 else None,producer_first=first)
                if args.role=='producer':
                    write(shared/(marker+'_first.json'),dict(request_id=rid,first_token=measured['output_ids'][0],producer_step_return_unix_ns=measured['final_call_return_unix_ns'],pair_sha256=ledger['pair_sha256'],document_index=document_index))
                    record['first_publication_return_unix_ns']=time.time_ns()
                    identifiers=[rid+'#'+name for name in layers]
                    while not all_native_sends_completed(native,rid,identifiers):
                        assert time.time()<deadline;time.sleep(.001)
                    record['all_native_sends_observed_unix_ns']=time.time_ns()
                    ack=wait_json(shared/(marker+'_ack.json'),deadline)
                    assert ack['request_id']==rid and ack['canonical_output_ids']==expected and ack['pair_sha256']==ledger['pair_sha256']
                    record['consumer_completion_unix_ns']=ack['completion_unix_ns']
                elif args.role=='consumer':
                    canonical=[first['first_token']]+measured['output_ids'];assert canonical==expected
                    write(shared/(marker+'_ack.json'),dict(request_id=rid,canonical_output_ids=canonical,completion_unix_ns=measured['final_call_return_unix_ns'],pair_sha256=ledger['pair_sha256']))
                if trial<3:
                    assert len(observers)==1
                    rows=observers[0].rows;validate_queries(rows,'producer' if args.role=='stock' else args.role,rid,4096,64)
                    record['warmup_scheduler_rows']=rows
                record.update(hardware_after=describe(nv,handle,torch),status='exact_output_and_query_checks_passed',completed_unix_ns=time.time_ns())
                record['raw_energy_counter']['after']=energy_readout(nv,handle)
                ledger['current_trial']=None;save()
        if args.role!='stock':
            if args.role=='consumer':native.get_finished(set(owned_ids),layers)
            ledger['native_buffers']=dict(receive_store_entries=len(native.recv_store),allocated_host_tensor_blocks=len(native.pool.allocated_blocks),retained_send_completion_requests=len(native.send_request_id_to_tensor_ids),retained_receive_completion_requests=len(native.recv_request_id_to_tensor_ids))
            assert not native.recv_store and not native.pool.allocated_blocks
            write(shared/(args.role+'_complete.json'),dict(status='complete',pair_sha256=ledger['pair_sha256']))
            assert wait_json(shared/(peer+'_complete.json'),deadline)==dict(status='complete',pair_sha256=ledger['pair_sha256'])
        ledger['status']='complete_pending_independent_review';save()
    except BaseException as error:
        ledger.update(status='partial_or_failed',error=repr(error),traceback=traceback.format_exc());save();raise
    finally:
        try:
            try:
                if llm is not None:
                    from controlled_vllm_experiments import cleanup_owned_engine
                    cleanup_owned_engine(llm.llm_engine,args.output)
            except BaseException as error:
                ledger.update(status='cleanup_failed',engine_cleanup_error=repr(error));raise
            finally:
                try:
                    if green is not None:ledger['green_control']=green.close()
                except BaseException as error:
                    ledger.update(status='cleanup_failed',green_cleanup_error=repr(error));raise
        finally:
            save()
            if nv is not None:nv.nvmlShutdown()
    ledger['cleanup_completed_unix_ns']=time.time_ns();save()
    try:
        def synchronize_owned_contexts():
            torch.cuda.synchronize()
            if green is not None:green.synchronize()
        host_timing_complete(args.output,synchronize_owned_contexts)
    except BaseException as error:
        # Preserve the hashes of any published ready boundary.
        write(args.output/'completion_error.json',dict(error=repr(error),traceback=traceback.format_exc()))
        raise
    finally:finished.set()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair-config',type=Path,required=True)
    parser.add_argument('--role',choices=('stock','producer','consumer'),required=True)
    parser.add_argument('--gpu-uuid',required=True)
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args())
