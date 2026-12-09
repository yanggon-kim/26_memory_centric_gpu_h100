#!/usr/bin/env python3
"""Bounded native fresh-thread context diagnostic before the full32B pilot."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import threading
import time
import traceback


def run_binding(binding,action,iterations=3,timeout_s=30):
    assert iterations==3 and 0<timeout_s<=30
    result={'status':'running','iterations':[],'error':None}
    def body():
        try:
            with binding():
                for _ in range(iterations):result['iterations'].append(action())
            result['status']='passed'
        except BaseException as error:
            result.update(status='failed',error=repr(error),traceback=traceback.format_exc())
    thread=threading.Thread(target=body,daemon=True);thread.start();thread.join(timeout=timeout_s)
    result['thread_alive_after_join']=thread.is_alive()
    if thread.is_alive():result.update(status='failed',error='bounded thread join expired')
    return result


def main(a):
    import os
    os.environ.update(CUDA_VISIBLE_DEVICES=a.gpu_uuid,CUDA_DEVICE_ORDER='PCI_BUS_ID',VLLM_ENABLE_V1_MULTIPROCESSING='0')
    import torch
    from cuda.core import Device
    import h200_session as session
    from competition_lifecycle import activate,activate_worker
    import shoreline_competition_v3 as native
    from shoreline_green import _PROCESS_CONTEXTS,stream_proof
    from shoreline_kernels import arithmetic
    from software_decode_experiments import dump
    assert session.verify_allocation() is not None and session.UUID==a.gpu_uuid
    native.main(argparse.Namespace(gpu_uuid=a.gpu_uuid,output=a.output,decoder_sms=80,probe=True))
    device=Device(0);device.set_current();rows=[]
    for index,(context,stream) in enumerate(_PROCESS_CONTEXTS[-2:]):
        external=torch.cuda.ExternalStream(int(stream.handle),device=0)
        allocation=stream_proof(external);blocks=allocation['actual_sm_count']*4;n=blocks*256
        with activate(device,context,torch,external):
            x=torch.ones(n,device='cuda');y=torch.empty_like(x);ids=torch.empty(blocks,device='cuda',dtype=torch.int32)
            arithmetic[(blocks,)](x,y,ids,n,1024,False,256);external.synchronize()
        for mode in ('original','initialized_worker'):
            @contextmanager
            def binding():
                selected=activate if mode=='original' else activate_worker
                with selected(device,context,torch,external):
                    assert stream_proof(torch.cuda.current_stream())==allocation
                    yield
            def action():
                begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                begin.record();arithmetic[(blocks,)](x,y,ids,n,1024,False,256);end.record();external.synchronize()
                observed=sorted(set(ids.cpu().tolist()));elapsed=begin.elapsed_time(end)
                assert len(observed)==allocation['actual_sm_count'] and torch.isfinite(y).all().item() and elapsed>0
                return dict(observed_smids=observed,gpu_active_ms=elapsed,actual_sm_count=allocation['actual_sm_count'])
            row=dict(role=('decoder','competitor')[index],binding=mode,allocation=allocation,**run_binding(binding,action))
            rows.append(row);dump(a.output/'thread_binding_probe.json',dict(status='partial',rows=rows,performance_qualified=False))
            assert not row['thread_alive_after_join']
            if mode=='initialized_worker':assert row['status']=='passed' and len(row['iterations'])==3
    dump(a.output/'thread_binding_probe.json',dict(status='initialized_worker_native_thread_probe_passed',rows=rows,source_identity=session.SESSION['frozen_source_identity'],performance_qualified=False,scope='Native calling-thread context/stream/actualSM diagnostic only; no model, NSYS overlap, clock-qualified timing or memory-bandwidth claim. Original binding outcomes retained.'))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu-uuid',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    try:main(a)
    except BaseException as error:
        from software_decode_experiments import dump
        dump(a.output/'failure.json',dict(error=repr(error),traceback=traceback.format_exc()));raise
