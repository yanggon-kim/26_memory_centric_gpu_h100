#!/usr/bin/env python3
"""Owned disjoint green-context controls; never substitute unrelated GPU traffic."""
import argparse
import json
import os
from pathlib import Path
import threading
import time
import traceback



def write_failed_trial(output,prefix,record):
    import hashlib
    from software_decode_experiments import dump
    directory=output/'competition_failed_trials'
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/(hashlib.sha256(prefix.encode()).hexdigest()+'.json')
    dump(path,record)
    return path

def main(a):
    os.environ.update(CUDA_VISIBLE_DEVICES=a.gpu_uuid,CUDA_DEVICE_ORDER='PCI_BUS_ID',VLLM_ENABLE_V1_MULTIPROCESSING='0')
    import hashlib
    import h200_session as session
    assert session.verify_allocation() is not None and session.UUID==a.gpu_uuid
    assert a.output.resolve().is_relative_to(session.DEFAULT_ROOT/'runs')
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==hashlib.sha256((session.NUMERICAL_PACKAGE/'scripts'/Path(__file__).name).read_bytes()).hexdigest()
    import torch
    import triton
    from cuda.core import Device,ContextOptions,SMResourceOptions
    from gpu_target import verify_cuda
    from shoreline_green import stream_proof,retain_for_process
    from shoreline_kernels import arithmetic,transfer,condition
    from software_decode_experiments import dump
    verify_cuda(torch,a.gpu_uuid)
    device=Device(0);device.set_current();resource=device.resources.sm
    from competition_partition import requested_split
    from competition_lifecycle import activate,activate_worker,measured_trial,enclosure_overlap
    from competition_worker import Worker as Competitor
    count=requested_split(resource.sm_count,resource.min_partition_size,resource.coscheduled_alignment,a.decoder_sms)
    groups,remainder=resource.split(SMResourceOptions(count=count))
    assert len(groups)==1 and remainder.sm_count>=resource.min_partition_size,'usable disjoint remainder unavailable'
    dc=device.create_context(ContextOptions(resources=[groups[0]]))
    cc=device.create_context(ContextOptions(resources=[remainder]))
    ds,cs=dc.create_stream(),cc.create_stream()
    # Framework allocator/event caches outlive this function. Retain both CUDA
    # contexts and their streams until process exit, as in the reviewed J5 fix.
    retain_for_process(dc,ds)
    retain_for_process(cc,cs)
    decoder=torch.cuda.ExternalStream(int(ds.handle),device=0)
    competitor=torch.cuda.ExternalStream(int(cs.handle),device=0)
    proof={'decoder':stream_proof(decoder),'competitor':stream_proof(competitor),
           'partition_proof':'groups and remainder returned from one SMResource.split call',
           'parent_sm_count':resource.sm_count,'requested_decoder_sm_count':count,
           'returned_group_sm_count':groups[0].sm_count,'returned_remainder_sm_count':remainder.sm_count,
           'disjoint_api_resources':groups[0].handle!=remainder.handle}
    proof['lifetime_protocol']='disjoint_lifetime_v3; process-lifetime retained contexts and streams; explicit context/stream restoration'
    proof['competition_protocol']='post_barrier_pre_timing_competitor_v3'
    assert proof['decoder']['green_context_id']!=proof['competitor']['green_context_id']
    assert proof['decoder']['actual_sm_count']+proof['competitor']['actual_sm_count']<=resource.sm_count
    # Probe actual SM IDs on both contexts, in addition to resource API evidence.
    observed=[]
    for context,stream,allocation in ((dc,decoder,proof['decoder']),(cc,competitor,proof['competitor'])):
        blocks=allocation['actual_sm_count']*4;n=blocks*256
        with activate(device,context,torch,stream):
            x=torch.ones(n,device='cuda');y=torch.empty_like(x);ids=torch.empty(blocks,device='cuda',dtype=torch.int32)
            arithmetic[(blocks,)](x,y,ids,n,1024,False,256);stream.synchronize()
            assert torch.isfinite(y).all().item()
            observed.append(sorted(set(ids.cpu().tolist())))
    proof['observed_smids']=observed
    assert all(len(ids)==allocation['actual_sm_count'] for ids,allocation in zip(observed,(proof['decoder'],proof['competitor']))),'native proof did not observe every granted SM'
    assert proof['decoder']['actual_sm_count']==groups[0].sm_count and proof['competitor']['actual_sm_count']==remainder.sm_count
    assert not set(observed[0])&set(observed[1]),'observed SM sets overlap'
    dump(a.output/'disjoint_allocation.json',proof)
    if a.probe:
        print(json.dumps({'status':'probe passed','allocation':proof}));return
    assert a.config
    cfg=json.loads(Path(a.config).read_text())
    assert cfg['model_id']=='Qwen/Qwen2.5-32B-Instruct' and cfg['precision']=='BF16' and cfg['seed']==20261013
    assert cfg['model_revision']=='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
    assert cfg['config_sha256']=='9c6772f138ef9e5b3d1c18f2c87e451bbc01f5f1a4eabb36f9bf4f53829b903e'
    assert cfg['batch_sizes']==[1] and len(cfg['context_lengths'])==1 and cfg['context_lengths'][0] in (4096,16384)
    assert cfg['warmup_trials']>=3 and cfg['trials'] in (3,10) and a.generated_tokens==64
    assert cfg['compile'] is False
    assert cfg['engine']['enforce_eager'] is True and cfg['engine']['compilation_config']=={'mode':0}
    # Identical private allocations are made in every treatment before model/KV allocation.
    n=256*1024**2//4
    private=torch.ones(n,device='cuda');private_output=torch.empty_like(private)
    ids=torch.empty(triton.cdiv(n,4096),device='cuda',dtype=torch.int32)
    cn=remainder.sm_count*256
    state=torch.ones(cn,device='cuda');state_out=torch.empty_like(state)
    treatment=a.treatment;errors=[];all_samples=[]
    import controlled_vllm_experiments as baseline
    original=baseline.run_trial

    # Compile/warm both synthetic actions identically, even in idle treatment.
    with activate(device,cc,torch,competitor):
        transfer[(triton.cdiv(n,4096),)](private,private_output,ids,n,0,4096)
        condition[(remainder.sm_count,)](state,state_out,cn,200000,256)
        competitor.synchronize()

    def trial(engine,prompts,sampling,prefix,torch,*args,**kwargs):
        from contextlib import contextmanager
        duty=0 if treatment=='idle' else .5 if treatment.endswith('50') else 1.0
        @contextmanager
        def binding():
            with activate_worker(device,cc,torch,competitor):
                actual=stream_proof(torch.cuda.current_stream())
                assert actual['green_context_id']==proof['competitor']['green_context_id']
                assert actual['actual_sm_count']==proof['competitor']['actual_sm_count']
                yield
        def action():
            begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            t0=time.time_ns();begin.record()
            if treatment.startswith('memory'):
                transfer[(triton.cdiv(n,4096),)](private,private_output,ids,n,0,4096)
            else:condition[(remainder.sm_count,)](state,state_out,cn,200000,256)
            end.record();competitor.synchronize()
            return dict(trial=prefix,start_unix_ns=t0,end_unix_ns=time.time_ns(),gpu_active_ms=begin.elapsed_time(end),
                useful_payload_bytes=2*n*4 if treatment.startswith('memory') else None,
                physical_HBM_bytes=None)
        runner=Competitor(action,binding,duty,max_lifetime_s=30,startup_timeout_s=60)
        step=engine.step
        def bound_step():
            with activate(device,dc,torch,decoder):return step()
        engine.step=bound_step
        try:
            result=measured_trial(original,runner,engine,prompts,sampling,prefix,torch,*args,**kwargs)
            samples=list(runner.samples)
            result['competition']=dict(treatment=treatment,requested_duty=duty,samples=samples,
                active_gpu_ms=sum(s['gpu_active_ms'] for s in samples),
                competitor_max_lifetime_s=30,competitor_startup_limit_s=60,errors=list(runner.errors),
                physical_traffic=None,performance_qualified=False,
                scope='Fixed split/private buffers and uniform synthetic warmup. Owned startup after original prefill barrier/conditioning; drain after original primary completion. Context binding cost remains in every decoder condition. Nominal duty/useful payload are not physical HBM bandwidth; actual context/kernel overlap, measured dose and original clocks/source/output gates remain external.')
            overlap=enclosure_overlap(samples,result['wall_start_unix_ns'],result['wall_end_unix_ns'])
            result['competition']['host_enclosures_intersecting_primary']=overlap
            result['competition']['GPU_overlap_qualified']=False
            assert duty==0 or overlap>0,'no competitor CPU-enclosure intersection with primary window; no GPU-overlap inference'
            return result
        except BaseException as error:
            write_failed_trial(a.output,prefix,
                dict(prefix=prefix,error=repr(error),primary_result=runner.primary_result,
                    samples=list(runner.samples),worker_errors=list(runner.errors),expired=runner.expired,
                    performance_qualified=False,scope='Failed/partial trial preserved; no acceptance or GPU overlap inferred.'))
            raise
        finally:
            engine.step=step
            all_samples.extend(list(runner.samples));errors.extend(runner.errors)

    baseline.run_trial=trial
    try:
        with activate(device,dc,torch,decoder):
            if a.external_profiler:
                import shoreline_decode
                shoreline_decode.main(a)
            else:baseline.main(a)
    finally:
        baseline.run_trial=original
        dump(a.output/'competition_ledger.json',{'treatment':treatment,'allocation':proof,'samples':all_samples,
            'errors':errors,'physical_traffic':None,'reason':'concurrent counter replay requires independent validation',
            'performance_qualified':False,'actual_concurrency':'requires NSYS evidence of both context IDs during selected decode'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu-uuid',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--decoder-sms',type=int,choices=(80,112),default=80)
    p.add_argument('--probe',action='store_true');p.add_argument('--config')
    p.add_argument('--treatment',choices=['idle','memory50','memory100','arithmetic50','arithmetic100'],default='idle')
    p.add_argument('--mode',default='timing');p.add_argument('--external-profiler',action='store_true')
    p.add_argument('--collect-worker-metadata',action='store_true');p.add_argument('--batch',type=int)
    p.add_argument('--context',type=int);p.add_argument('--generated-tokens',type=int,default=64)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    try:main(a)
    except BaseException as error:
        from software_decode_experiments import dump
        dump(a.output/'failure.json',{'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()})
        raise
