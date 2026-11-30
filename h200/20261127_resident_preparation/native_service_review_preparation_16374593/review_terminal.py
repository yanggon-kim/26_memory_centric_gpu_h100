"""Read-only actual-placement/clock/drift review for same-board native curves."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

REPO=next(path for path in Path(__file__).resolve().parents if (path/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from h200_review_native_model import verified_process
from shoreline_timeline import read as timeline_read
from shoreline_campaign import clock_qualification
from shoreline_statistics import hierarchical_interval,paired_ratio


def review(root,step):
    import numpy as np
    assert np.__version__=='2.2.6','use the measurement NumPy version for final bootstrap'
    lines=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',step,'-o','JobIDRaw,State,ExitCode,End'],text=True).splitlines()
    state=[line.split('|') for line in lines if line.split('|')[0]==step]
    assert len(state)==1 and state[0][1:3]==['COMPLETED','0:0'],'own step must be terminal0:0'
    root=root.resolve();inputs={}
    def pin(path):
        path=Path(path).resolve();digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if str(path) in inputs:assert inputs[str(path)]==digest,'input changed during review'
        inputs[str(path)]=digest;return path
    def load(path):return json.loads(pin(path).read_text())
    session=load(root/'session.json');outcome=load(root/'results/worker_outcome.json')
    assert Path(sys.prefix).resolve()==Path(session['python']).parent.parent.resolve(),'final bootstrap must use the measurement runtime'
    if not outcome.get('complete_acquisition_set'):
        return dict(status='retained_partial_native_curve',outcome=outcome,qualified_curve_count=0)
    def process(label):
        proof=verified_process(root,label,'shoreline_native.py',session)
        for key in ('process','monitor','log','entry_snapshot','idle_check'):pin(proof[key])
        record=load(proof['process']);allocation=record['allocation_verification']
        assert allocation['job_id']==session['slurm_job_id'] and allocation['hostname']==session['expected_hostname'] and allocation['state']=='RUNNING'
        return record,proof
    assert len(outcome['proofs'])==3 and len(outcome['acquisitions'])==3
    for saved in outcome['proofs']:
        label='P2a_native_proof_'+saved['name'];record,_=process(label)
        data=load(saved['source']);assert inputs[str(Path(saved['source']).resolve())]==saved['source_sha256']
        assert data['allocation']['actual_sm_count']==saved['actual_sm_count']
        database=pin(saved['database']);assert inputs[str(database)]==saved['database_sha256']
        timeline=timeline_read(database,data['allocation']['green_context_id'] or 0,'stream_512mib')
        assert timeline==saved['timeline'] and timeline['restriction_passed']
        assert all(window['launches']==1 and window['graph_kernel_count']==0 for window in timeline['windows'])
    expected={f'{pattern}_{size}mib' for size in (1,512) for pattern in ('stream','stride17','gather','paged128')}|{'pointer_1mib_chains1','fma_blocks132'}
    points=(('full',132),('cut80',80),('cut40',40),('full_end',132))
    groups={};source_signatures=[]
    for acquisition in range(3):
        for name,sms in points:
            label=f'P2a_native_a{acquisition}_{name}';record,proof=process(label)
            data=load(root/'runs'/label/'run.json')
            assert data['status']=='complete' and data['hardware']['uuid']==session['gpu_uuid'] and data['acquisition_id']==acquisition
            assert data['allocation']['actual_sm_count']==sms and data['policy']['warmups']==3 and data['policy']['trials']==10
            assert data['policy']['seed']==20261013 and '--pilot' in record['command'] and '--profile-case' not in record['command']
            assert all(record['script_sha256'][key]==value for key,value in data['source_sha256'].items())
            source_signatures.append(data['source_sha256'])
            assert len(data['cases'])==10 and {case['id'] for case in data['cases']}==expected
            for case in data['cases']:
                assert case['correctness']=='passed' and len(case['trials'])==10
                assert [t['trial'] for t in case['trials']]==list(range(10))
                assert case['stream_proof']['actual_sm_count']==sms and case['stream_proof']['green_context_id']==data['allocation']['green_context_id']
                assert 0<len(case['observed_smids'])<=sms and all(0<=v<132 for v in case['observed_smids'])
                assert case['physical_read_bytes'] is None and case['physical_write_bytes'] is None
                assert all(t['gpu_event_ms']>0 and t['repetitions']>=1 and all(t[end]['uuid']==session['gpu_uuid'] for end in ('hardware_before','hardware_after')) for t in case['trials'])
                point=groups.setdefault((case['id'],name),dict(condition=case['id'],allocation=name,actual_sm_count=sms,metadata=case['metadata'],event_ms_acquisitions=[],clocks=[]))
                assert point['metadata']==case['metadata']
                point['event_ms_acquisitions'].append([t['gpu_event_ms']/t['repetitions'] for t in case['trials']])
                point['clocks'].append(clock_qualification({'cases':[case]},proof['monitor']))
    assert all(signature==source_signatures[0] for signature in source_signatures)
    curves=[]
    for condition in sorted(expected):
        cells=[groups[(condition,name)] for name,_ in points];checks=[clock for cell in cells for clock in cell['clocks']]
        pooled={metric:max(clock['clocks'][metric]['maximum'] for clock in checks)/min(clock['clocks'][metric]['minimum'] for clock in checks) for metric in ('sm_clock_mhz','memory_clock_mhz')}
        drift=[max(statistics.median(end)/statistics.median(start),statistics.median(start)/statistics.median(end)) for start,end in zip(cells[0]['event_ms_acquisitions'],cells[3]['event_ms_acquisitions'])]
        qualified=all(clock['passed'] for clock in checks) and max(pooled.values())<=1.05 and max(drift)<=1.05
        for cell in cells:
            cell['event_ms']=hierarchical_interval(cell['event_ms_acquisitions']) if qualified else None
            useful=cell['metadata'].get('useful_read_bytes_per_launch',0)+cell['metadata'].get('useful_write_bytes_per_launch',0)
            cell['useful_payload_GB_s']=hierarchical_interval([[useful/t/1e6 for t in acquisition] for acquisition in cell['event_ms_acquisitions']]) if qualified and useful else None
            cell['latency_ratio_to_full']=paired_ratio(cell['event_ms_acquisitions'],cells[0]['event_ms_acquisitions']) if qualified else None
        curves.append(dict(condition=condition,qualified_native_curve=qualified,points=cells,pooled_clock_ratios=pooled,full_end_drift_ratios=drift,physical_HBM_bandwidth_GB_s=None,decoder_prediction=None))
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest for path,digest in inputs.items())
    return dict(status='complete_native_curves_reviewed',own_step=state[0],reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        gpu_uuid=session['gpu_uuid'],source_identity=session['frozen_source_identity'],actual_placement_proofs=3,timed_native_trials=1200,
        qualified_curve_count=sum(curve['qualified_native_curve'] for curve in curves),curves=curves,input_sha256=inputs,inputs_unchanged=True,
        statistical_environment=dict(python=sys.version,numpy=np.__version__,prefix=sys.prefix),primary_J_per_token=None,
        scope='Same-board standalone native132/80/40SMpatterns plus full end references. Original source/output/ownership/clocks and<=5%end-reference drift required. Useful payload rate is not physical HBM bandwidth or BF16decoder throughput; no area/energy/serving transfer.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--step',required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    assert args.output.resolve().is_relative_to(REPO/'h200/20261127_resident_preparation') and not args.output.resolve().is_relative_to(args.root.resolve())
    result=review(args.root,args.step)
    with args.output.open('x') as stream:json.dump(result,stream,indent=2)
    print({key:value for key,value in result.items() if key not in ('curves','input_sha256','outcome')})
