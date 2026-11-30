"""Optional raw-only native supply case on a device released by its owner.

Never take a GPU reserved for a pending parent child. No new Slurm job and no
Git/archive work in this numerical step. Review/publish after own step terminal.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import time
PREP=Path(__file__).resolve().parent
REPO=next(p for p in PREP.parents if (p/'.git').is_dir())
sys.path.insert(0,str(PREP.parent/'longoutput_first_preparation_20261130'))
from common import prepare
from h200_priority_campaign import load,write,sha,limitation
SOURCE_AT_IMPORT=Path(__file__).read_bytes()


def idle_slot(parent,session,now):
    children=load(parent/'results/children.json');uuid=session['gpu_uuid']
    own=[r for r in children if r['gpu_uuid']==uuid]
    assert own and all(r['exit_code']==0 for r in own),'parent still owns or has not released this GPU'
    # Parent may immediately reuse its traffic GPU for4096reference.
    if any(r['name']=='traffic32k' for r in own):
        assert load(parent/'results/output4096_admission.json')['admitted'] is False
    completed=Path(own[-1]['root'])
    receipts=list((completed/'results').glob('archive_transfer_*.json'));assert len(receipts)==1
    assert load(receipts[0])['status']=='archive_transfer_verified'
    peers=[r for r in children if r['gpu_uuid']!=uuid and r['exit_code'] is None]
    assert peers,'parent is finishing; no supplemental numerical case'
    admitted=[]
    for peer in peers:
        process=load(Path(peer['root'])/'results/current_process.json')
        label=process.get('label','');started=process.get('started_utc')
        if not started or not process.get('pid'):continue
        age=now-dt.datetime.fromisoformat(started).timestamp()
        eligible=(peer['name']=='longoutput2048' and label in ('P4b_eager2048_a0','P4b_eager2048_a1')) or (
            peer['name']=='longoutput4096_reference' and label=='P4b_eager4096_pilot_hf' and 0<=age<=1080)
        if eligible:admitted.append(dict(peer=peer['name'],label=label,pid=process['pid'],elapsed_s=age))
    assert admitted,'peer phase gives no declared short-case opportunity'
    return dict(parent=str(parent),target_gpu_uuid=uuid,peers=admitted,estimated_case_s=600,
        basis='R24same numerical native bundle completed in319s; allow600s. R24full2048dualHF took881s; doubling output length suggests about1762s for4096, so admit only its first1080s. This is an analytical scheduling estimate, not a lower bound or lease guarantee. Parent failure/end or preemption can interrupt; all partials retained.')


def statistical_environment():
    import numpy as np
    import platform
    package=Path(np.__file__).resolve().parent
    files={str(p.relative_to(package)):sha(p) for p in package.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}
    libraries=package.parent/'numpy.libs'
    files.update({'../numpy.libs/'+str(p.relative_to(libraries)):sha(p) for p in libraries.rglob('*') if p.is_file()})
    return dict(python=sys.version,numpy=np.__version__,prefix=sys.prefix,machine=platform.machine(),
        numpy_package_files=files,numpy_package_identity=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),
        scope='CPU statistical reproducibility fingerprint; no new GPU qualification.')


def main(args):
    session=load(args.session);slot=idle_slot(args.parent,session,time.time())
    worker,cutoff=prepare(args.root,args.session,900,
        '# Supplemental same-allocation native service\n\nRaw3acquisition/10trial132/80/40SMnative patterns and full-end controls. Owner released this UUID; independent peer remains active. No Git/archive inside numerical step. Actual source/placement/value/clock/drift review remains external. Useful payload is not physicalHBM,decoder performance,area or energy. Parent can finish early/preempt; preserve partials.\n')
    root=worker.root;UUID=worker.uuid;NUM=worker.settings['frozen_source_identity']
    (root/'environment/capture_native_loaded.py').write_bytes(SOURCE_AT_IMPORT)
    write(root/'environment/parent_slot.json',slot)
    assert NUM=='187a4a9b2c351d6cbbc8dc8a75409e209a603bf2dbdc4110a1cf6297134bdbe9'
    write(root/'environment/own_step.json',dict(job_id=os.environ['SLURM_JOB_ID'],step_id=os.environ.get('SLURM_STEP_ID'),
        scope='Supplemental step inside the existing two-H200allocation. No additional allocation or GPU exposed.'))
    from h200_resident_campaign import build_environment
    from shoreline_timeline import read as timeline_read
    build_environment(worker)
    points=[('full',1.,132),('cut80',.6,80),('cut40',.3,40),('full_end',1.,132)]
    result=dict(status='preparing',complete_acquisition_set=False,proofs=[],acquisitions=[],
        physical_HBM_bandwidth_GB_s=None,primary_J_per_token=None,
        scope='Same-board standalone native-pattern service only; no decoder bandwidth/energy/architecture transfer.')
    def source_data(label,sms,acquisition):
        source=root/'runs'/label/'run.json';data=load(source)
        assert data['status']=='complete' and data['hardware']['uuid']==UUID
        assert data['allocation']['actual_sm_count']==sms and data['acquisition_id']==acquisition
        assert data['policy']['warmups']==3 and data['policy']['trials']==10 and data['policy']['seed']==20261013
        for case in data['cases']:
            assert case['correctness']=='passed' and len(case['trials'])==10
            assert case['stream_proof']['actual_sm_count']==sms
            assert case['stream_proof']['green_context_id']==data['allocation']['green_context_id']
            assert 0<len(case['observed_smids'])<=sms and all(0<=i<132 for i in case['observed_smids'])
        return source,data
    try:
        for index,(name,fraction,sms) in enumerate(points[:3]):
            assert cutoff-time.time()>=360,'complete native placement proof bound does not fit'
            label=f'P2a_native_proof_{name}';report=root/'profiles'/label
            producer_command=[worker.cuda/'bin/nsys','profile','--sample=none','--cpuctxsw=none',
                '--trace=cuda,nvtx','--capture-range=cudaProfilerApi','--capture-range-end=stop',
                '--output='+str(report),worker.py,worker.script/'shoreline_native.py',
                '--gpu-uuid',UUID,'--output',root/'runs'/label,'--acquisition','0',
                '--fraction',str(fraction),'--rounding','nearest','--pilot','--profile-case','stream_512mib']
            process=worker.execute(label,producer_command,timeout=240)
            assert process['status']=='complete' and not process['monitor']['failure']
            source,data=source_data(label,sms,0);assert len(data['cases'])==1
            database=report.with_suffix('.sqlite')
            exported=worker.execute(label+'_export',[worker.cuda/'bin/nsys','export','--type=sqlite',
                '--output='+str(database),report.with_suffix('.nsys-rep')],gpu=False,timeout=120)
            assert exported['status']=='complete'
            timeline=timeline_read(database,data['allocation']['green_context_id'] or 0,'stream_512mib')
            assert timeline['restriction_passed'] and all(w['launches']==1 and w['graph_kernel_count']==0 for w in timeline['windows'])
            result['proofs'].append(dict(name=name,actual_sm_count=sms,source=str(source),source_sha256=sha(source),
                database=str(database),database_sha256=sha(database),timeline=timeline))
            write(root/'results/native_service_capture.json',result)
        # Raw capture only; login observer publishes after own Slurm step ends.
        expected={f'{pattern}_{size}mib' for size in (1,512) for pattern in ('stream','stride17','gather','paged128')}|{'pointer_1mib_chains1','fma_blocks132'}
        observed=[]
        for acquisition in range(3):
            available=worker.hs.verify_allocation()['effective_launch_cutoff_unix_s']-time.time()
            estimate=max(240,max(observed)*1.25+60) if observed else 360
            write(root/'results/acquisition_budget.json',dict(acquisition=acquisition,available_s=available,
                estimate_s=estimate,observed_s=observed,admitted=available>=estimate+120))
            if available<estimate+120:break
            began=time.monotonic();rows=[]
            for name,fraction,sms in points:
                label=f'P2a_native_a{acquisition}_{name}'
                producer_command=[worker.py,worker.script/'shoreline_native.py','--gpu-uuid',UUID,
                    '--output',root/'runs'/label,'--acquisition',str(acquisition),
                    '--fraction',str(fraction),'--rounding','nearest','--pilot']
                process=worker.execute(label,producer_command,timeout=180)
                assert process['status']=='complete' and not process['monitor']['failure']
                source,data=source_data(label,sms,acquisition)
                assert {case['id'] for case in data['cases']}==expected and len(data['cases'])==10
                rows.append(dict(label=label,condition=name,actual_sm_count=sms,run=str(source),run_sha256=sha(source)))
            observed.append(time.monotonic()-began)
            result['acquisitions'].append(dict(acquisition=acquisition,conditions=rows,elapsed_s=observed[-1]))
            write(root/'results/native_service_capture.json',result)
            # Each completed acquisition is persisted locally; no Git in this step.
        result.update(status='complete_capture_pending_independent_review' if len(observed)==3 else 'partial_budget',
            complete_acquisition_set=len(observed)==3)
    except BaseException as error:
        result.update(status='failed_or_partial',error=repr(error))
        limitation(root,'native_service_controller',repr(error),'results/worker_outcome.json; logs and process records',
            'Original frozen native shader, actual per-count NSYSproof and known-value3warm/10trial cells; owned UUID/source/deadline guards',
            'Retain partials/failed clocks or proofs; review before bounded repair, no physicalBW or decoder extrapolation')
        raise
    finally:
        write(root/'results/worker_outcome.json',result)
        with (root/'analysis/report.md').open('a') as f:f.write('\nActual disposition: '+json.dumps({k:v for k,v in result.items() if k not in ('proofs','acquisitions')})+'\n')
        write(root/'results/statistical_environment.json',statistical_environment())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--parent',type=Path,required=True)
    main(parser.parse_args())
