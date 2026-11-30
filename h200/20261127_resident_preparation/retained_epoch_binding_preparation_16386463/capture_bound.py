"""Owned restored-epoch smoke followed by a separately sealed full4096case.

No scheduler submission and no canonical source changes. The owning batch
must wait for this coordinator through publication before releasing its job.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace
from bind_epoch import REPO,EXPECTED,main as bind
from common import finish
from thermal_guard import Guard
from h200_priority_campaign import load,write,sha,limitation

PREP=Path(__file__).resolve().parent
LONG=PREP.parent/'longoutput_fresh_source_preparation_16386463/capture_longoutput.py'


def smoke_gate(session,process,inventory,thermal):
    assert session['frozen_source_identity']==EXPECTED
    assert process['status']=='complete' and process['source_freeze_identity']==EXPECTED
    assert process['monitor']['failure'] is None
    assert thermal['passed'] and thermal['monitor_stopped']
    hardware=inventory['selected_cuda']
    assert hardware['uuid']==inventory['target_uuid']==session['gpu_uuid']
    assert hardware['name']=='NVIDIA H200' and hardware['sm_count']==132
    assert hardware['capability']==[9,0] and hardware['cuda_runtime']=='13.0'
    for name,version in dict(torch='2.11.0+cu130',vllm='0.22.1',transformers='4.57.6').items():
        assert inventory['packages'][name]==version
    return dict(status='actual_owned_restored_epoch_inventory_smoke_passed',gpu_uuid=session['gpu_uuid'],
        numerical_identity=EXPECTED,reference_reuse_qualified=False,timing_qualified=False,
        scope='Actual selected-device/runtime/source/isolation/thermal smoke only. Full-length oracle eligibility/current outputs and3x10clocks are separate.')


def main(args):
    def interrupted(signum,frame):raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,interrupted)
    root=args.root.resolve();assert root.is_relative_to(REPO/'h200') and not root.exists()
    for name in ('results','analysis','environment','logs'):(root/name).mkdir(parents=True,exist_ok=False)
    (root/'analysis/report.md').write_text('# Owned restored-epoch long-output coordinator\n\nNo Slurm submission. Fresh owned binding and supervised inventory precede independent full4096reference eligibility and three fresh ten-trial acquisitions. Old source remains separately labelled; no timing samples transfer. Parent waits for child publication.\n')
    write(root/'environment/controller_sources.json',{p.name:sha(p) for p in PREP.glob('*.py')})
    outcome=dict(status='binding',GPU_reference_or_timing_qualified=False);child=None;log=None
    binding=root/'binding';writer_stopped=True
    try:
        bind(SimpleNamespace(source_session=args.source_session,epoch=args.epoch,root=binding))
        session=load(binding/'session.json')
        from h200_priority_campaign import Worker
        worker=Worker(binding,binding/'session.json')
        for name in ('h200_host_cc.sh','h200_host_cxx.sh'):(worker.script/name).chmod(0o700)
        guard=Guard(session,binding/'environment/thermal_guard');guard.case=binding;writer_stopped=False
        try:
            guard.start()
            process=worker.execute('restored_epoch_inventory',[worker.py,worker.script/'inventory.py',
                '--gpu-uuid',worker.uuid,'--check-cuda','--output',binding/'environment/inventory.json'],timeout=180)
        finally:
            guard.close();writer_stopped=True
            thermal=dict(passed=guard.blocked is None,monitor_stopped=True,blocked=guard.blocked)
            write(binding/'results/thermal_qualification.json',thermal)
        smoke=smoke_gate(session,process,load(binding/'environment/inventory.json'),thermal)
        write(binding/'results/worker_outcome.json',smoke)
        with (binding/'analysis/report.md').open('a') as stream:stream.write('\nActual smoke disposition: '+smoke['status']+'. Retained HF/timing eligibility remains false until the separate case.\n')
        finish(binding,'H200: publish actual owned restored-epoch inventory smoke before sealing')
        target=root/'longoutput4096'
        command=[session['python'],'-u',str(LONG),'--root',str(target),'--session',str(binding/'session.json'),
            '--generated-tokens','4096','--retained-root',str(args.retained_root.resolve())]
        write(root/'results/child_command.json',dict(command=command,controller_sha256=sha(LONG),binding_session_sha256=sha(binding/'session.json')))
        env=os.environ.copy();env['H200_SESSION_CONFIG']=str(binding/'session.json');env['CUDA_VISIBLE_DEVICES']=session['gpu_uuid']
        log=(root/'logs/longoutput4096.log').open('x')
        child=subprocess.Popen(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:code=child.wait()
        finally:
            if child.poll() is None:child.terminate();child.wait()
            log.close();log=None
        disposition=load(target/'results/worker_outcome.json')
        receipts=list((target/'results').glob('archive_transfer_*.json'))
        assert len(receipts)==1 and load(receipts[0])['status']=='archive_transfer_verified'
        outcome.update(status='child_terminal',exit_code=code,child_root=str(target),child_outcome=disposition,
            scope='Independent source187case and final external review govern acceptance; coordinator exit0 alone establishes no GPU qualification.')
        assert code==0,'retain failed child and original gates; no retry'
    except BaseException as error:
        outcome.update(status='failed_or_partial',error=repr(error))
        limitation(root,'restored_epoch_owned_capture',repr(error),'results/worker_outcome.json; binding/results; logs',
            'Actual current session/visibility/source/idle/thermal checks, official independent freeze and supervised inventory before separate full-length case',
            'Preserve original failure and all partials; no source/HF rebinding or crossUUID timing pooling. Inspect actual allocated time and first failure before bounded repair.')
        raise
    finally:
        if child is not None and child.poll() is None:child.terminate();child.wait()
        if log is not None:log.close()
        write(root/'results/worker_outcome.json',outcome)
        with (root/'analysis/report.md').open('a') as stream:stream.write('\nDisposition: '+outcome['status']+'; inspect separate binding and child qualification records.\n')
        if writer_stopped:
            finish(root,'H200: publish restored-epoch coordinator terminal evidence and unresolved scope')
        else:
            write(root/'results/archive_deferred.json',dict(reason='Thermal writer stop not established; do not seal ancestor with potentially live input writer',
                resume='After original owner process is confirmed terminal and all writers stopped, publish and archive this unsealed parent without changing sealed children.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source-session','epoch','retained-root','root'):parser.add_argument('--'+name,type=Path,required=True)
    main(parser.parse_args())
