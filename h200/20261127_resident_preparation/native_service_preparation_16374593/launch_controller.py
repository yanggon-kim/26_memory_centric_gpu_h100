"""Same allocated GPU0, frozen canonical producers; independent16Kphysical counts."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

PREP=Path(__file__).resolve().parent
REPO=PREP.parents[2]
NUM='187a4a9b2c351d6cbbc8dc8a75409e209a603bf2dbdc4110a1cf6297134bdbe9'
UUID='GPU-0bdf7212-2710-025c-fc88-afa915109e32'


def command(args, timeout=30):
    return subprocess.run(list(map(str,args)),cwd=REPO,capture_output=True,text=True,check=True,timeout=timeout).stdout.strip()


def main(root):
    assert os.getuid()==3449576 and os.environ['SLURM_JOB_ID']=='16374593'
    core=REPO/'h200/20261130_job16374593_native_functional_c16384_eagerref_finite_distinct'
    assert len(list((core/'results').glob('archive_transfer_*.json')))==1, 'native core must be closed and sealed'
    external=REPO/'h200/20261127_resident_preparation/native_finite_review_preparation_16374593/results/external_review.json'
    assert json.loads(external.read_text())['status']=='external_functional_review_passed'
    previous_review=REPO/'h200/20261127_resident_preparation/traffic16k_review_preparation_16374593/results/external_review.json'
    assert json.loads(previous_review.read_text())['status']=='three_independent16Kphysical_captures_verified'
    previous_step=command(['timeout','25s','sacct','-n','-P','-j','16374593.3','-o','JobIDRaw,State,ExitCode'])
    assert any(line.split('|')[:3]==['16374593.3','COMPLETED','0:0'] for line in previous_step.splitlines())
    prior=core/'finite/pair/producer'
    old=json.loads((prior/'session.json').read_text())
    assert old['frozen_source_identity']==NUM and old['gpu_uuid']==UUID
    assert old['expected_hostname']==socket.gethostname()
    assert json.loads((prior/'results/current_process.json').read_text())['status']=='idle'
    continuation=core.with_name(core.name+'_continuation')
    assert json.loads((continuation/'STATUS.json').read_text())['status']=='awaiting_reviewed_continuation'
    assert not list((continuation/'control').glob('*.task.json')), 'preserve reviewed queued tasks'
    state=command(['scontrol','show','job','-o','16374593'])
    fields=dict(v.split('=',1) for v in state.split() if '=' in v)
    assert fields['JobState']=='RUNNING' and '(3449576)' in fields['UserId']
    assert 'gres/gpu:h200=2' in fields['AllocTRES'].split(',')
    assert fields['NodeList']==socket.gethostname().split('.')[0]
    cutoff=min(dt.datetime.fromisoformat(fields['EndTime']).astimezone().timestamp()-900,
        dt.datetime.fromisoformat(old['launch_cutoff']).timestamp())
    assert cutoff-time.time()>=900,'staged pilot/full-lengthHF/acquisition budget below15minutes'
    assert not command(['nvidia-smi','--id='+UUID,'--query-compute-apps=pid','--format=csv,noheader,nounits'])
    checked={}
    for name in ('h200_priority_campaign.py','h200_session.py','controlled_vllm_experiments.py',
                 'hf_full_reference.py','h200_clock_conditioning_pilot.py','decode_precondition.py'):
        live=(REPO/'scripts'/name).read_bytes();assert live==(Path(old['frozen_source_root'])/'scripts'/name).read_bytes()
        checked[name]=hashlib.sha256(live).hexdigest()
    root=root.resolve();assert root.parent==PREP.parent and not root.exists();root.mkdir()
    for name in ('environment','results','logs','analysis','configs','runs','profiles'):(root/name).mkdir()
    (root/'analysis/report.md').write_text((PREP/'analysis/report.md').read_text())
    session=dict(old)
    for key in ('frozen_source_root','frozen_source_identity'):session.pop(key)
    session.update(workspace='/tmp/h200_priority_3449576_16374593_0_native_service_v1',
        source_commit=command(['git','--no-optional-locks','rev-parse','HEAD']),resumed_from=str(prior/'session.json'))
    Path(session['workspace']).mkdir(exist_ok=False)
    path=root/'session.json';path.write_text(json.dumps(session,indent=2)+'\n')
    os.environ.update(H200_SESSION_CONFIG=str(path),CUDA_HOME=session['cuda_home'],CUDA_INSTALL_PATH=session['cuda_home'],
        PYTHONNOUSERSITE='1',OMP_NUM_THREADS='4',MAX_JOBS='4',TORCHINDUCTOR_COMPILE_THREADS='4')
    os.environ['PATH']=session['cuda_home']+'/bin:'+os.environ['PATH']
    command([sys.executable,'-B',REPO/'scripts/h200_quota_guard.py','--output',root/'environment/quota_admission.json'])
    command([sys.executable,'-B',REPO/'scripts/freeze_shoreline.py','--session',path,'--activate'],120)
    assert json.loads(path.read_text())['frozen_source_identity']==NUM
    sys.path.insert(0,str(REPO/'scripts'))
    from h200_priority_campaign import Worker,load,write,sha,valid_tokens,publish,limitation
    worker=Worker(root,path)
    write(root/'environment/controller_admission.json',{'source_identity':NUM,'available_s':cutoff-time.time(),
        'controller_sha256':sha(Path(__file__)),'live_source_equal_frozen':checked,'GPU_pids_before_launch':[],
        'prior_native_external_review':str(external),'prior_native_external_review_sha256':sha(external),'previous8K_review':str(previous_review),'previous8K_review_sha256':sha(previous_review),
        'scope':'Same-allocation native-pattern service at132/80/40SM plus interleaved full references; useful payload is not physical HBM bandwidth or decoder performance.'})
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
        publish(root,'H200 R24native service: publish actual132/80/40SMkernel placement and known-value controls')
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
            publish(root,f'H200 R24native service acquisition{acquisition}:4conditions/10patterns/10timed trials, qualification pending')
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
        publish(root,'H200 R24native service: publish actual complete/partial capture, independent clocks/source/drift review remains')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True);main(parser.parse_args().root)
