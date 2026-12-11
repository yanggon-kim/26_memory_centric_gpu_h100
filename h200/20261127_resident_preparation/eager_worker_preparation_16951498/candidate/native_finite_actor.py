#!/usr/bin/env python3
"""Unsubmitted finite native actor. Requires frozen promotion and GPU pilot.

Functional/intrusive evidence only: host call spans are not GPU step latency.
No controller, reference acquisition, performance admission or job submission.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import socket
import threading
import time
import traceback


def frozen_guard(script, session):
    scripts = Path(session['frozen_source_root']).resolve()/'scripts'
    assert Path(script).resolve().parent == scripts, 'actor must run from the submitted frozen scripts directory'
    assert session['slurm_job_id'] == os.environ.get('SLURM_JOB_ID')
    assert session['expected_hostname'] == socket.gethostname()


def pair_frozen_guard(script, sessions):
    """One frozen controller may supervise two byte-identical role snapshots."""
    assert set(sessions) == {'producer', 'consumer'}
    source = Path(script).resolve()
    folders = {role:Path(session['frozen_source_root']).resolve()/'scripts'
               for role,session in sessions.items()}
    assert source.parent in folders.values(), 'controller must run from one submitted frozen scripts directory'
    identities = {session['frozen_source_identity'] for session in sessions.values()}
    assert len(identities) == 1 and next(iter(identities)), 'paired frozen source identities differ or are empty'
    payload = source.read_bytes()
    copies = {}
    for role,session in sessions.items():
        peer = folders[role]/source.name
        frozen_guard(peer,session)
        assert peer.read_bytes() == payload, 'paired frozen controller bytes differ: '+role
        copies[role] = str(peer)
    return {'controller':str(source),'source_identity':next(iter(identities)),
            'controller_sha256':hashlib.sha256(payload).hexdigest(),'verified_role_copies':copies,
            'scope':'Controller startup source/job/host gate only; numerical actor isolation, outputs, payload/drain and timing qualification remain external.'}


"""Candidate helpers to inline into the finite actor; not an active launcher."""


def eager_decoder_plan(pair, inputs, role):
    allocation = pair.get('eager_decoder_allocation')
    if allocation is None:
        return None
    assert role in ('producer', 'consumer')
    assert set(allocation) == {'protocol', 'requested_sm_count'}
    assert allocation['protocol'] == 'native_eager_B1C4096_green_v1'
    count = allocation['requested_sm_count']
    assert type(count) is int and count in (112, 132)
    assert pair['payload_proof'] is True, 'real KV payload proof required'
    settings = inputs['engine_settings']
    assert settings['enforce_eager'] is True and settings['dtype'] == 'bfloat16'
    assert type(settings['max_num_seqs']) is int and settings['max_num_seqs'] == 1, 'bounded one-seat functional pilot'
    assert len(inputs['requests']) == 2
    assert all(len(r['prompt_token_ids']) == 4096 and len(r['expected_output_ids']) == 64
        for r in inputs['requests'])
    # Both roles use eager references; only the consumer receives the Green Context.
    return dict(allocation) if role == 'consumer' else None


def observed_eager_worker_settings(engine):
    config = engine.vllm_config
    model = config.model_config
    assert model.enforce_eager is True
    assert config.scheduler_config.max_num_seqs == 1
    dtype = str(model.dtype)
    assert dtype in ('torch.bfloat16', 'bfloat16')
    assert model.quantization is None
    return dict(enforce_eager=True, max_num_seqs=1, dtype=dtype, quantization=None)


class EagerDecoderGreen:
    """Instrumented stream control; endpoints never certify actual kernels."""
    def __init__(self, plan, torch, output, gpu_uuid):
        import contextlib
        from shoreline_green import create, stream_proof
        self.torch = torch
        self.stream_proof = stream_proof
        self.output = output / 'eager_decoder_green.json'
        self.stack = contextlib.ExitStack()
        self.engine = self.original_step = None
        self.calls = 0
        properties = torch.cuda.get_device_properties(0)
        assert 'H200' in properties.name and properties.multi_processor_count == 132
        self.requested = plan['requested_sm_count']
        self.data = dict(status='allocating', protocol=plan['protocol'], gpu_uuid=gpu_uuid,
            requested_sm_count=self.requested, role='consumer', steps=[],
            actual_kernel_placement_qualified=False, clean_timing_qualified=False,
            serving_qualified=False, primary_J_per_token=None,
            scope='All-eager one-seat B1/C4096 real-KV functional control. Decoder and transport/helper kernel grants require separate Nsight evidence. No optimized-path, clean step-latency or end-to-end goodput claim.')
        self.save()
        self.green, self.stream, proof = create(torch, self.requested / 132,
            make_current=True, force_green=True, rounding='nearest')
        self.data.update(status='allocated_pending_validation', allocation=proof)
        self.save()
        assert proof['device_sm_count'] == 132 and proof['actual_sm_count'] == self.requested
        self.data.update(status='allocated_pending_engine', allocation=proof)
        self.stack.enter_context(torch.cuda.stream(self.stream))
        self.save()

    def save(self):
        import json
        temporary = self.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.data, indent=2) + '\n')
        temporary.replace(self.output)

    def attach(self, engine):
        observed = observed_eager_worker_settings(engine)
        self.engine, self.original_step = engine, engine.step
        self.data.update(status='engine_attached_pending_capture', observed_enforce_eager=True,
            observed_max_num_seqs=1, observed_engine_settings=observed)

        def bound_step(*args, **kwargs):
            self.calls += 1
            row = dict(call=self.calls, nvtx_range=f'eager_consumer_step:{self.calls}')
            pushed = False
            self.green.set_context()
            try:
                self.torch.cuda.set_stream(self.stream)
                self.torch.cuda.nvtx.range_push(row['nvtx_range']); pushed = True
                row['stream_before'] = self.stream_proof(self.torch.cuda.current_stream())
                outputs = self.original_step(*args, **kwargs)
                row['stream_after'] = self.stream_proof(self.torch.cuda.current_stream())
                row['outputs'] = [dict(request_id=r.request_id,
                    output_ids=[list(item.token_ids) for item in r.outputs]) for r in outputs]
                if outputs:
                    self.data['steps'].append(row)
                    assert len(self.data['steps']) <= 128, 'two full64 one-seat requests only'
                assert row['stream_before']['actual_sm_count'] == self.requested
                assert row['stream_after']['actual_sm_count'] == self.requested
                if outputs and len(self.data['steps']) % 16 == 0:
                    self.save()
                return outputs
            except BaseException as error:
                self.data.update(status='step_failed', failure=repr(error), failed_step=row)
                self.save()
                raise
            finally:
                try:
                    if pushed:
                        self.torch.cuda.nvtx.range_pop()
                finally:
                    self.green.pop_context()
        engine.step = bound_step
        self.save()

    def close(self, actor_status):
        try:
            if self.engine is not None:
                self.engine.step = self.original_step
        finally:
            self.stack.close()
        self.data.update(status='closed_pending_external_review', actor_status=actor_status,
            total_step_calls=self.calls, wrapper_removed=True,
            lifetime_policy='Green Context/stream retained by existing helper until owned process exit')
        self.save()


def main(args):
    session_path = Path(os.environ['H200_SESSION_CONFIG'])
    session = json.loads(session_path.read_text())
    frozen_guard(__file__, session)  # No GPU import/initialization before guard.
    from native_actor_inputs import validate
    from software_decode_experiments import dump
    from h200_native_transport_probe import wait_json
    import h200_session
    pair_bytes = args.pair_config.read_bytes()
    pair = json.loads(pair_bytes); digest = hashlib.sha256(pair_bytes).hexdigest()
    inputs = validate(pair, session, args.role, args.gpu_uuid,
                      os.environ['SLURM_JOB_ID'], socket.gethostname())
    assert type(pair['payload_proof']) is bool
    decoder_plan = eager_decoder_plan(pair, inputs, args.role)
    metadata_admission=None
    if not pair['payload_proof']:
        from native_metadata_certificate import validate as certificate_gate
        metadata_admission=certificate_gate(pair,session,inputs)
    assert not inputs['engine_settings']['enable_prefix_caching']
    assert inputs['engine_settings']['tensor_parallel_size'] == 1
    allocation = h200_session.verify_allocation(); assert allocation is not None
    deadline = min(pair['deadline_unix_s'], time.time()+660,
                   allocation['effective_launch_cutoff_unix_s'],
                   dt.datetime.fromisoformat(session['launch_cutoff']).timestamp())
    assert deadline > time.time()
    shared = Path(pair['shared_directory']); assert shared.is_dir()
    state = dict(status='initializing', protocol=pair['protocol'], role=args.role,
                 pair_sha256=digest, session_sha256=hashlib.sha256(session_path.read_bytes()).hexdigest(),
                 frozen_source_identity=session['frozen_source_identity'],
                 allocation=allocation, gpu_uuid=args.gpu_uuid,
                 metadata_only=not pair['payload_proof'],payload_proof=pair['payload_proof'],
                 metadata_certificate_admission=metadata_admission,
                 performance_qualified=False, clean_timing_qualified=False,
                 primary_J_per_token=None, transfer_drain_qualified=False)
    if pair.get('eager_decoder_allocation') is not None:
        state['eager_decoder_allocation_request']=pair['eager_decoder_allocation']
        state['eager_decoder_control_scope']='all-eager full-device producer; consumer decoder-context functional control only'
    def save(): dump(args.output/'run.json', state)
    def save_part(key):
        def store(value): state[key]=value; save()
        return store
    done = threading.Event()
    def watchdog():
        if not done.wait(max(0, deadline-time.time())):
            try: dump(args.output/'deadline.json', dict(status='failed_deadline', deadline_unix_s=deadline))
            finally: os._exit(124)
    threading.Thread(target=watchdog, daemon=True).start()
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu_uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID',
        VLLM_HOST_IP='127.0.0.1', VLLM_DISABLE_REQUEST_ID_RANDOMIZATION='1',
        VLLM_ENABLE_V1_MULTIPROCESSING='0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1')
    decoder_green=None
    llm=None; nv=None; request_hook=None; pool_hook=None; send_hook=None; observer=None
    save()
    try:
        import pynvml as nv
        nv.nvmlInit()
        from gpu_target import select, verify_cuda, describe
        handle, _ = select(nv, args.gpu_uuid)
        import torch
        verify_cuda(torch, args.gpu_uuid)
        if decoder_plan is not None:
            decoder_green=EagerDecoderGreen(decoder_plan,torch,args.output,args.gpu_uuid)
        import vllm
        import msgpack
        from importlib.metadata import version
        from vllm.config import KVTransferConfig
        from vllm.sampling_params import RequestOutputKind
        from vllm.distributed.kv_transfer import get_kv_transfer_group
        from vllm.distributed.kv_transfer.kv_connector.v1.p2p import p2p_nccl_connector, p2p_nccl_engine
        from h200_native_model_pilot import CONNECTOR_SHA, ENGINE_SHA, tensor_record
        for module, wanted in ((p2p_nccl_connector, CONNECTOR_SHA), (p2p_nccl_engine, ENGINE_SHA)):
            assert hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()==wanted
        versions=dict(torch=torch.__version__, vllm=vllm.__version__, cuda_runtime=torch.version.cuda)
        assert versions==inputs['versions']
        optional=dict(msgpack=version('msgpack'), module_path=msgpack.__file__,
            package_file_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(Path(msgpack.__file__).parent.iterdir()) if p.is_file()})
        assert optional==inputs['component']['optional_dependencies'] and optional['msgpack']=='1.1.1'
        state.update(versions=versions, hardware=describe(nv, handle, torch), optional_dependencies=optional)
        config=KVTransferConfig(kv_connector='P2pNcclConnector', kv_role='kv_'+args.role,
            kv_rank=0 if args.role=='producer' else 1, kv_parallel_size=2,
            kv_port=pair['roles'][args.role]['port'])
        llm=vllm.LLM(**dict(inputs['engine_settings'], kv_transfer_config=config))
        engine=llm.llm_engine; assert type(engine.engine_core).__name__=='InprocClient'
        if pair.get('eager_decoder_allocation') is not None:
            state['eager_worker_observed_settings']=observed_eager_worker_settings(engine)
        if decoder_green is not None:decoder_green.attach(engine)
        connector=get_kv_transfer_group(); native=connector.p2p_nccl_engine
        assert type(connector).__name__=='P2pNcclConnector'
        assert connector.is_producer==(args.role=='producer') and native.send_type=='PUT_ASYNC'
        assert native.zmq_address==f"127.0.0.1:{pair['roles'][args.role]['port']}"
        layers={name:layer for name,layer in connector._vllm_config.compilation_config.static_forward_context.items()
                if getattr(layer,'kv_cache',None) is not None}
        import re
        assert len(layers)==64 and {int(re.search(r'\.layers\.(\d+)\.',name).group(1)) for name in layers}==set(range(64))
        requests=inputs['requests']; ids=[r['id'] for r in requests]
        from native_request_ledger import RequestLedger
        from h200_pool_ownership_hooks import Hooks
        from native_send_completion import SendCompletion
        from native_offered_channel import Channel
        from native_offered_loop import capture
        from native_role_finish import finish
        from h200_scheduler_observer import Observer
        # Install pool hook first; reverse teardown preserves both recv wrappers.
        pool_hook=Hooks(native, ids)
        request_hook=RequestLedger(connector, {rid:pair['payload_proof'] for rid in ids}, tensor_record)
        if args.role=='producer':send_hook=SendCompletion(native, [rid+'#'+name for rid in ids for name in layers])
        channel=Channel(shared, args.role, digest, ids)
        dump(shared/(args.role+'_model_ready.json'), dict(job_id=pair['job_id'], gpu_uuid=args.gpu_uuid, pair_sha256=digest))
        start=wait_json(shared/'finite_start.json', deadline)
        assert start['pair_sha256']==digest and start['job_id']==pair['job_id'] and start['hostname']==socket.gethostname()
        assert type(start['start_monotonic_ns']) is int and start['start_monotonic_ns']>time.monotonic_ns()
        timeout=pair['trace_timeout_s']; assert 0<timeout<=300
        assert time.time()+(start['start_monotonic_ns']-time.monotonic_ns())/1e9+timeout<deadline
        observer=Observer(engine)
        def sampling(count):
            return vllm.SamplingParams(temperature=0, repetition_penalty=1.0, ignore_eos=True,
                detokenize=False, max_tokens=count, seed=20261013, output_kind=RequestOutputKind.CUMULATIVE)
        state.update(status='capturing_functional', scheduler_identity=observer.identity,
            effective_native_transport=dict(send_type=native.send_type, GPU_staging_threshold_bytes=native.buffer_size_threshold,
                pinned_host_pool_bytes=native.pool.max_block_size, configured_nccl_channels=native.nccl_num_channels))
        if metadata_admission is not None:
            assert state['effective_native_transport']==metadata_admission['expected_native_transport_by_role'][args.role]
        observed_count=0
        def new_scheduler_rows():
            nonlocal observed_count
            rows=observer.rows[observed_count:]; observed_count=len(observer.rows)
            return rows
        capture(args.role, engine, requests, None, None, sampling, channel,
            start['start_monotonic_ns'], timeout, save_part('client'),
            observe=new_scheduler_rows)
        finish(args.role, native, requests, None, None, list(layers), channel, request_hook,
            start['start_monotonic_ns'], timeout, save_part('post_client'), send_observer=send_hook, pool_observer=pool_hook)
        state.update(status='functional_capture_complete_pair_review_pending', scheduler_rows=observer.rows,
                     request_ledger=request_hook.snapshot())
        save()
        dump(shared/(args.role+'_finite_complete.json'), dict(pair_sha256=digest, job_id=pair['job_id'], status=state['status']))
        peer='consumer' if args.role=='producer' else 'producer'
        complete=wait_json(shared/(peer+'_finite_complete.json'), deadline)
        assert complete['pair_sha256']==digest and complete['job_id']==pair['job_id'] and complete['status']==state['status']
    except BaseException as error:
        state.update(status='partial_or_failed', error=repr(error), traceback=traceback.format_exc()); save(); raise
    finally:
        # Keep watchdog active through potentially blocking owned shutdown.
        for key,hook in [('scheduler',observer),('send',send_hook),('request',request_hook),('pool',pool_hook)]:
            if hook is not None:
                try:
                    if hasattr(hook,'snapshot'):state[key+'_final_snapshot']=hook.snapshot()
                    hook.close()
                except BaseException as error:state.setdefault('cleanup_errors',[]).append(dict(observer=key,error=repr(error)))
        if llm is not None:
            from controlled_vllm_experiments import cleanup_owned_engine
            cleanup_owned_engine(llm.llm_engine,args.output)
        if decoder_green is not None:
            try:decoder_green.close(state.get('status'))
            except BaseException as error:state.setdefault('cleanup_errors',[]).append(dict(observer='eager_decoder_green',error=repr(error)))
        save(); done.set()
        if nv is not None:nv.nvmlShutdown()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair-config',type=Path,required=True)
    parser.add_argument('--role',choices=('producer','consumer'),required=True)
    parser.add_argument('--gpu-uuid',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=False)
    main(args)
