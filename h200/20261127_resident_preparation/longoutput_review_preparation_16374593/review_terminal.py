"""Read-only terminal aggregate-output baseline review; no archive input writes."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys
REPO=next(path for path in Path(__file__).resolve().parents if (path/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from h200_priority_campaign import load,sha,valid_tokens,strict_reference_record
from controlled_vllm_experiments import validate
from h200_clock_conditioning_pilot import conditioning_gate
from shoreline_campaign import clock_qualification
from shoreline_statistics import hierarchical_interval


def process_proof(ROOT,path,session,inputs):
    process=load(path)
    assert process['status']=='complete' and process['exit_code']==0 and not process['monitor']['failure']
    assert process['source_freeze_identity']==session['frozen_source_identity']
    allocation=process['allocation_verification']
    assert allocation['job_id']==session['slurm_job_id'] and allocation['hostname']==session['expected_hostname']
    assert allocation['state']=='RUNNING'
    monitor=Path(process['monitor']['source'])
    rows=[json.loads(line) for line in monitor.read_text().splitlines()]
    assert rows and any(row['pids'] for row in rows)
    assert all(row['gpu_uuid']==session['gpu_uuid'] and not row.get('rejection')
        and all(value is True for value in row['owned_ancestry'].values()) for row in rows)
    for name in ('controlled_vllm_experiments.py','hf_full_reference.py','decode_precondition.py','h200_session.py'):
        digest=process['script_sha256'][name]
        snapshot=ROOT/'environment/source_snapshots'/(digest+'.py')
        assert sha(snapshot)==digest
        inputs[str(snapshot)]=digest
    log=ROOT/process['log'];assert sha(log)==process['log_sha256']
    inputs.update({str(path):sha(path),str(monitor):sha(monitor),str(log):sha(log)})


def review(ROOT,TOKENS,step):
    TICKS=TOKENS-1
    rows=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',step,
        '-o','JobIDRaw,State,ExitCode,End'],text=True).splitlines()
    matches=[row.split('|') for row in rows if row.split('|')[0]==step]
    assert len(matches)==1 and matches[0][1:3]==['COMPLETED','0:0'], 'own allocated step must be terminal0:0'
    initial=load(ROOT/'results/worker_outcome.json')
    if not initial.get('complete_acquisition_set') or not initial.get('qualified_timing_baseline'):
        return dict(status='retained_unqualified_or_partial',outcome=initial,
            qualified_timing_baseline=False,own_step=matches[0],scope='No aggregate timing acceptance; original partial/failed gates retained.')
    session=load(ROOT/'session.json');outcome=load(ROOT/'results/worker_outcome.json')
    assert outcome['complete_acquisition_set'] and outcome['qualified_timing_baseline']
    assert len(outcome['rows'])==3 and [r['acquisition'] for r in outcome['rows']]==[0,1,2]
    pilot=load(ROOT/f'results/P4b_eager{TOKENS}_pilot.json');hf_path=ROOT/f'results/P4b_eager{TOKENS}_pilot_hf.json';hf=load(hf_path)
    assert strict_reference_record(hf,pilot['run_sha256']) and sha(pilot['run'])==pilot['run_sha256']
    assert hf['gpu_uuid']==session['gpu_uuid'] and hf['generated_tokens']==TOKENS
    expected=hf['trials'][0]['output_ids'];assert len(expected)==1 and len(expected[0])==TOKENS
    assert len(hf['warmups'])==len(hf['trials'])==3
    assert all(r['output_ids']==expected for r in hf['warmups']+hf['trials'])
    assert len(hf['static_cache_gate']['warmups'])==len(hf['static_cache_gate']['trials'])==3
    assert all(r['output_ids']==expected for r in hf['static_cache_gate']['warmups']+hf['static_cache_gate']['trials'])
    anchor=None;inputs={str(hf_path):sha(hf_path),str(ROOT/'session.json'):sha(ROOT/'session.json'),str(ROOT/'results/worker_outcome.json'):sha(ROOT/'results/worker_outcome.json'),pilot['run']:sha(pilot['run'])}
    process_proof(ROOT,Path(pilot['process']),session,inputs)
    process_proof(ROOT,ROOT/f'results/processes/P4b_eager{TOKENS}_pilot_hf.json',session,inputs)
    for row in outcome['rows']:
        path=Path(row['run']);data=load(path);process=load(row['process']);case=data['cases'][0]
        assert sha(path)==row['run_sha256'] and validate(path.parent)==1
        assert process['status']=='complete' and not process['monitor']['failure']
        assert process['source_freeze_identity']==row['source_identity']==session['frozen_source_identity']
        assert row['gpu_uuid']==data['hardware']['uuid']==session['gpu_uuid']
        assert data['config']['precision']=='BF16' and data['config']['seed']==20261013
        assert data['config']['model_revision']=='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
        assert data['config']['config_sha256']=='9c6772f138ef9e5b3d1c18f2c87e451bbc01f5f1a4eabb36f9bf4f53829b903e'
        assert data['engine_settings']['dtype']=='bfloat16' and data['engine_settings']['enforce_eager'] is True
        process_proof(ROOT,Path(row['process']),session,inputs)
        assert valid_tokens(data,expected) and conditioning_gate(data,True,10)
        assert (case['batch_size'],case['context_length'],case['generated_tokens'])==(1,4096,TOKENS)
        assert len(case['trials'])==10 and len(case['warmup_output_ids'])==3
        assert all(t['decode_iterations']==TICKS and t['timed_generated_tokens']==TICKS for t in case['trials'])
        identity={'prompt_ids':case['prompt_ids'],'engine_settings':data['engine_settings'],'versions':data['versions'],
            'precision':data['config']['precision'],'seed':data['config']['seed'],'revision':data['config']['model_revision']}
        if anchor is None:anchor=identity
        else:assert identity==anchor
        clock=clock_qualification(data,process['monitor']['source']);assert clock==row['clock'] and clock['passed']
        assert row['step_ms']==[t['wall_ms']/TICKS for t in case['trials']]
        assert row['gpu_event_step_ms']==[t['cuda_event_ms']/TICKS for t in case['trials']]
        inputs.update({str(path):sha(path),row['process']:sha(row['process']),process['monitor']['source']:sha(process['monitor']['source'])})
    pooled={metric:max(r['clock']['clocks'][metric]['maximum'] for r in outcome['rows'])/min(r['clock']['clocks'][metric]['minimum'] for r in outcome['rows']) for metric in ('sm_clock_mhz','memory_clock_mhz')}
    assert pooled==outcome['pooled_clock_ratios'] and all(v<=1.05 for v in pooled.values())
    interval=hierarchical_interval([r['step_ms'] for r in outcome['rows']]);assert interval==outcome['ms_per_tick']
    for path,digest in inputs.items():assert sha(path)==digest, 'input changed during independent review'
    return dict(status='qualified_aggregate_conditioned_eager_baseline',
        reviewed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),own_step=matches[0],
        source_identity=session['frozen_source_identity'],gpu_uuid=session['gpu_uuid'],
        generated_tokens=TOKENS,timed_ticks_per_request=TICKS,independent_acquisitions=3,
        timed_trials=30,pure_decode_timed_tokens=30*TICKS,aggregate_ms_per_tick=interval,
        tokens_per_s=outcome['tokens_per_s'],pooled_clock_ratios=pooled,input_sha256=inputs,
        inputs_unchanged=True,qualified_timing_baseline=True,primary_J_per_token=None,
        per_token_tails_measured=False,prompt_injection_measured=False,ordinary_serving_goodput_qualified=False,
        scope='FullGPU B1/C4096, memory_settle_v3. Aggregate mean over fixed pure decode ticks only. No per-token tails,injection,ordinaryserving,physicalBW,energy or crossUUID/source/length ratio.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--generated-tokens',type=int,choices=(512,2048,4096),required=True)
    parser.add_argument('--step',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    assert args.output.resolve().is_relative_to(REPO/'h200/20261127_resident_preparation')
    assert not args.output.resolve().is_relative_to(args.root.resolve())
    result=review(args.root,args.generated_tokens,args.step)
    with args.output.open('x') as stream:json.dump(result,stream,indent=2)
    print({k:v for k,v in result.items() if k not in ('input_sha256','outcome')})
