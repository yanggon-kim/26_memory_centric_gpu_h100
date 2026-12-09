"""Independent R41 model-phase pilot review; clock rejection is retained."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

from read_common import HERE,REPO,NUM,begin,finish,load,sha,process,reference

def positive(v):assert type(v) in (int,float) and math.isfinite(v) and v>0
def digest(ids):return hashlib.sha256(struct.pack('<'+'q'*len(ids),*ids)).hexdigest()

def clock_gate(trials,samples):
    values={k:[] for k in ('sm_clock_mhz','memory_clock_mhz')}
    for trial in trials:
        for endpoint in ('hardware_before','hardware_after'):
            for key in values:
                value=trial[endpoint][key];positive(value);values[key].append(value)
    coverage=[]
    for trial in trials:
        coverage.append(sum(trial['wall_start_unix_ns']<=s['unix_ns']<=trial['wall_end_unix_ns'] for s in samples))
    for sample in samples:
        if any(t['wall_start_unix_ns']<=sample['unix_ns']<=t['wall_end_unix_ns'] for t in trials):
            for key in values:
                value=sample[key];positive(value);values[key].append(value)
    extrema={k:dict(minimum=min(v),maximum=max(v),max_min_ratio=max(v)/min(v),samples=len(v)) for k,v in values.items()}
    return dict(passed=all(v['max_min_ratio']<=1.05 for v in extrema.values()),clocks=extrema),coverage

def records(data,ledger,anchor,samples):
    from h200_priority_campaign import valid_tokens
    from h200_review_functional_pilots import prefix_coverage
    expected=anchor['cases'][0]['trials'][0]['output_ids'];prompt=anchor['cases'][0]['prompt_ids'][0]
    assert len(expected)==1 and len(expected[0])==64 and len(prompt)==16384
    assert valid_tokens(data,expected) and data['baseline_comparison_eligible'] is False
    assert data['model_phase_protocol']==ledger['protocol']=='stock_model_prefill_clock_v2'
    assert ledger['status']=='full_model_phase_pilot_captured_pending_independent_review' and ledger['acquisition']==0
    assert ledger['producer_timing_qualified'] is False and ledger['serving_qualified'] is False and ledger['primary_J_per_token'] is None
    assert data['cases'][0]['prompt_ids']==[prompt] and data['cases'][0]['prompt_sha256']==digest(prompt)
    assert data['engine_settings']==anchor['engine_settings'] and data['versions']==anchor['versions']
    settings=data['engine_settings']
    assert not settings['enable_prefix_caching'] and settings['enforce_eager'] is False
    assert settings['dtype']=='bfloat16' and settings['tensor_parallel_size']==1 and settings['async_scheduling'] is False
    assert not settings.get('kv_transfer_config') and not data['config'].get('decode_conditioning')
    rows=ledger['records'];assert len(rows)==6
    prefixes=['B1C16384_'+phase+str(i) for phase in ('warmup','measured') for i in range(3)]
    assert [r['prefix'] for r in rows]==prefixes
    assert data['cases'][0]['trials']==[r['result'] for r in rows[3:]]
    service=[];submitted=[];retained=[]
    for index,row in enumerate(rows):
        assert row['status']=='complete' and len(row['raw_conditioning'])==1
        prime=row['conditioning'];raw=row['raw_conditioning'][0];target=row['result']
        assert prime==target['model_prequeue_conditioning'] and prime['protocol']=='same_engine_full_prompt_prequeue_v2'
        assert prime['request_id']==raw['request_id']==row['prefix']+'_phase_prime'
        internal=prime['internal_request_id'];assert isinstance(internal,str) and internal
        assert internal==raw['internal_request_id']
        identity=prime['request_identity'];assert identity==raw['request_identity']
        assert identity==dict(internal_request_id=internal,external_request_id=prime['request_id'],
            state_external_request_id=prime['request_id'],external_to_internal_ids=[internal])
        assert prime['internal_state_present_after'] is raw['internal_state_present_after'] is False
        assert prime['external_to_internal_ids_after']==raw['external_to_internal_ids_after']==[]
        assert raw['status']=='complete'
        assert prime['prompt_tokens']==raw['prompt_tokens']==16384 and prime['prompt_sha256']==hashlib.sha256(json.dumps([prompt]).encode()).hexdigest()
        assert prime['first_selected_token_ids']==[expected[0][0]] and raw['expected_first_token']==expected[0][0]
        assert prime['finished'] is True and prime['cached_tokens']==0 and prime['engine_steps']==1
        assert prime['model_timing_qualified'] is False and prime['serving_qualified'] is False and prime['primary_J_per_token'] is None
        assert raw['unfinished_after'] is False and len(raw['outputs'])==1
        output=raw['outputs'][0]
        assert output['request_id']==prime['request_id'] and output['finished'] is True and output['num_cached_tokens']==0
        assert output['prompt_token_ids']==prompt and output['selected_outputs']==[dict(token_ids=[expected[0][0]],finish_reason='length')]
        for endpoint in ('hardware_before','hardware_after'):assert prime[endpoint]==raw[endpoint]
        assert prime['started_unix_ns']==raw['started_unix_ns']<prime['completed_unix_ns']==raw['completed_unix_ns']
        assert target['output_ids']==expected and target['output_sha256']==digest(expected[0])
        assert target['decode_iterations']==63 and target['timed_generated_tokens']==63 and target['prefill_barrier']['passed']
        assert target['model_phase_protocol']=='stock_model_prefill_clock_v2'
        p=target['prefill_and_first_token'];assert prefix_coverage(p,16384) and p['whole'] and p['token_budget']==16384
        assert prime['completed_unix_ns']<=row['conditioning_return_unix_ns']<=p['submit_start_unix_ns']<=p['submit_end_unix_ns']<=p['first_token_observed_unix_ns']<=p['wall_end_unix_ns']
        delay=p['submit_start_unix_ns']-prime['completed_unix_ns'];assert row['conditioning_to_target_submit_ns']==delay
        for key in ('wall_ms','gpu_event_ms','submit_to_first_token_wall_ms'):positive(p[key])
        retained.append(dict(prefix=row['prefix'],warmup=index<3,conditioning_to_submit_ms=delay/1e6,
            conditioning_before=prime['hardware_before'],conditioning_after=prime['hardware_after'],
            target_submission_before=p['submission_hardware_before'],target_service_before=p['hardware_before'],
            target_service_after=p['hardware_after'],instrumented_prefill_ms=p['wall_ms'],
            instrumented_submit_to_first_token_ms=p['submit_to_first_token_wall_ms']))
        if index>=3:
            service.append(p)
            submitted.append(dict(hardware_before=p['submission_hardware_before'],hardware_after=p['hardware_after'],
                wall_start_unix_ns=p['submit_start_unix_ns'],wall_end_unix_ns=p['first_token_observed_unix_ns']))
    service_clock,service_coverage=clock_gate(service,samples)
    submit_clock,submit_coverage=clock_gate(submitted,samples)
    coverage={'service':service_coverage,'submission':submit_coverage}
    return dict(rows=retained,service_clock=service_clock,submit_clock=submit_clock,
        interior_clock_samples_per_trial=coverage,
        original_clock_gate_passed=service_clock['passed'] and submit_clock['passed'] and all(n>0 for v in coverage.values() for n in v))

def review(root):
    ctx=begin(root,'model_clock');root=ctx['root'];session=ctx['session']
    anchor,ref=reference(ctx,'stock_full64_smoke','controlled_vllm_experiments.py')
    label='stock_model_phase_a0';output=root/'runs'/label
    data,ledger=load(output/'run.json'),load(output/'model_prefill_clock.json')
    process_row=load(root/'results/processes'/(label+'.json'))
    cfg=process_row['command'][process_row['command'].index('--config')+1]
    assert Path(cfg).parent==root/'configs' and load(cfg)==anchor['config']==data['config']
    scripts=Path(session['frozen_source_root'])/'scripts'
    expected=[session['python'],scripts/'h200_startup_diagnostic.py','--entry','h200_model_prefill_clock.py','--','--config',cfg,'--gpu-uuid',session['gpu_uuid'],
        '--output',output,'--acquisition','0','--reference-run',ref['source'],'--strict-reference',ref['reference']]
    proc,provenance=process(ctx,label,'h200_model_prefill_clock.py',expected)
    assert proc['pid'] not in ref['PIDs'] and data['hardware']['uuid']==session['gpu_uuid']
    assert ledger['reference_run']==ref['source'] and ledger['reference_run_sha256']==ref['source_sha256']
    assert ledger['strict_reference']==ref['reference'] and ledger['strict_reference_sha256']==ref['reference_sha256']
    assert ledger['source_sha256']=={name:ctx['files']['scripts/'+name] for name in ('h200_model_prefill_clock.py','model_prefill_condition.py')}
    samples=[json.loads(line) for line in Path(proc['monitor']['source']).read_text().splitlines()]
    result=records(data,ledger,anchor,samples)
    recorded=load(root/'results/model_phase_pilot.json')
    assert recorded['process']==proc
    assert recorded['gpu_uuid']==session['gpu_uuid'] and recorded['source_identity']==NUM
    assert recorded['run']==str(output/'run.json') and recorded['run_sha256']==sha(output/'run.json')
    assert recorded['ledger']==str(output/'model_prefill_clock.json') and recorded['ledger_sha256']==sha(output/'model_prefill_clock.json')
    for key in ('service_clock','submit_clock'):
        assert recorded[key]['passed']==result[key]['passed'] and recorded[key]['clocks']==result[key]['clocks']
    assert recorded['interior_clock_samples_per_trial']==result['interior_clock_samples_per_trial']
    wanted='stock_model_phase_pilot_clock_passed_pending_external_review' if result['original_clock_gate_passed'] else 'stock_model_phase_pilot_clock_rejected'
    assert recorded['status']==wanted and recorded['producer_timing_qualified'] is False and recorded['serving_qualified'] is False
    result.update(status='stock_model_phase_pilot_independently_reproduced',strict_reference=ref,
        process_provenance=provenance,independent_acquisitions=1,warmups=3,pilot_observations=3,
        scope='One instrumented stock full-model priming pilot with startup wrapper only. Original5%prefill/submission clock rejection and every raw window retained. No3x10clean performance, connector/HTTPgoodput, physicalHBM or primaryenergy claim. NVML descriptors and sampled clocks do not identify every kernel clock; priming-to-submit delay includes host queries and policy setup.')
    return finish(ctx,result)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();assert a.output.resolve().is_relative_to(HERE/'results')
    result=review(a.root)
    with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:result[k] for k in ('status','original_clock_gate_passed','producer_timing_qualified')}))
