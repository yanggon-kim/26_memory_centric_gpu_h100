"""Prospective consumer-only runtime admission; never GPU timing or serving admission.

The original joint producer/consumer clock gate remains unchanged. This distinct
scope requires the original full consumer clock envelope, completed real sends
before every selected post-prompt call, and all original artifact checks.
"""
import hashlib
import json
import math
from pathlib import Path

PROTOCOL='native_eager_consumer_post_prompt_host_v1'
DECLARATION=dict(protocol=PROTOCOL,context=4096,generated_tokens=64,documents=2,
    engine='explicit_eager',controls=['green132','green112'],selected_step_indices=list(range(1,63)),
    primary_metric='synchronous_consumer_engine_step_host_elapsed_ns',
    consumer_clock_rule='original_full_consumer_request_envelope_at_most5percent',
    producer_requirement='same_source_real_KV_send_stream_synchronized_before_selected_calls',
    pilot=dict(acquisitions=1,warmup_trials=3,timed_trials=3),
    comparison=dict(acquisitions=3,warmup_trials=3,timed_trials=10),
    producer_clock_rejection_retained=True,GPU_event_latency_qualified=False,
    producer_penalty_qualified=False,end_to_end_goodput_qualified=False,energy_qualified=False)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def declaration_gate(value):
    assert value==DECLARATION,'Changed scope needs a new versioned declaration'
    return PROTOCOL

def request_join(producer,consumer):
    """Join one request; all62 target calls must follow synchronized sends."""
    assert producer['request_id']==consumer['request_id']
    assert producer['trial']==consumer['trial'] and producer['document_index']==consumer['document_index']
    assert type(producer['warmup']) is bool and producer['warmup'] is consumer['warmup']
    assert producer['status']==consumer['status']=='exact_output_and_query_checks_passed'
    pc=producer['calibration'];cc=consumer['calibration']
    assert pc['role']=='producer' and cc['role']=='consumer'
    assert pc['status']==cc['status']=='exact_outputs_and_logical_queries_passed_external_gates_pending'
    assert pc['request_id']==cc['request_id']==consumer['request_id']
    assert pc['engine_request_preemptions']==cc['engine_request_preemptions']==0
    assert len(pc['steps'])==1 and len(cc['steps'])==63
    assert pc['steps'][0]['phase']=='prefill_and_first_token' and cc['steps'][0]['phase']=='handoff_first_query'
    completed=producer['all_native_sends_observed_unix_ns']
    assert type(completed) is int and pc['final_call_return_unix_ns']<=completed
    samples=[]
    previous=cc['steps'][0]['end_unix_ns']
    for index,step in enumerate(cc['steps'][1:],1):
        assert step['phase']=='post_prompt_decode' and step['logical_input_queries']==1
        start=step['start_unix_ns'];end=step['end_unix_ns'];elapsed=step['host_elapsed_ns']
        assert type(start) is type(end) is type(elapsed) is int
        assert 0<elapsed and completed<=start and previous<=start<=end
        samples.append(dict(index=index,start_unix_ns=start,end_unix_ns=end,host_elapsed_ns=elapsed))
        previous=end
    return dict(request_id=consumer['request_id'],trial=consumer['trial'],document_index=consumer['document_index'],
        warmup=consumer['warmup'],send_completion_observed_unix_ns=completed,
        selected_calls=samples,clean_timing_qualified=False,serving_qualified=False)

def phase_gate(producer_row,consumer_row,producer,consumer,mode):
    """Additional scope predicates, after the unchanged independent artifact reader."""
    assert mode in ('pilot','comparison')
    assert producer_row['role']=='producer' and consumer_row['role']=='consumer'
    assert producer_row['arm']==consumer_row['arm'] in ('green132','green112')
    assert producer_row['condition']==consumer_row['condition']=='native'
    assert producer_row['source_identity']==consumer_row['source_identity']==producer['source_identity']==consumer['source_identity']
    assert producer['job_id']==consumer['job_id'] and producer['acquisition']==consumer['acquisition']
    assert producer['gpu_uuid']!=consumer['gpu_uuid']
    assert producer['mode']==consumer['mode']==mode
    assert producer['status']==consumer['status']=='complete_pending_independent_review'
    assert producer['clean_timing_qualified'] is consumer['clean_timing_qualified'] is False
    assert producer['serving_qualified'] is consumer['serving_qualified'] is False
    assert consumer_row['clock']['passed'] is True,'Original full consumer envelope must pass unchanged'
    for key in ('sm_clock_mhz','memory_clock_mhz'):
        values=consumer_row['clock']['clocks'][key]
        lo=values['minimum'];hi=values['maximum']
        assert all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in (lo,hi))
        assert lo<=hi and hi/lo<=1.05
    count=2*(3+(3 if mode=='pilot' else 10))
    assert len(producer['trials'])==len(consumer['trials'])==count
    prior={row['request_id']:row for row in producer['trials']}
    assert len(prior)==count
    ids=[row['request_id'] for row in consumer['trials']]
    assert len(set(ids))==count and set(ids)==set(prior)
    joined=[request_join(prior[row['request_id']],row) for row in consumer['trials']]
    assert [(row['trial'],row['document_index'],row['warmup']) for row in joined]==[(t,d,t<3) for t in range(count//2) for d in (0,1)]
    timed=[row for row in joined if not row['warmup']]
    return dict(arm=consumer_row['arm'],acquisition=consumer['acquisition'],selected_requests=timed,
        job_id=consumer['job_id'],source_identity=consumer['source_identity'],
        first_request_submit_unix_ns=min(row['calibration']['submit_unix_ns'] for run in (producer,consumer) for row in run['trials']),
        consumer_original_clock=consumer_row['clock'],producer_original_clock=producer_row['clock'],
        producer_clock_rejection_retained=True,mode=mode,clean_timing_qualified=False,serving_qualified=False,
        primary_J_per_token=None,scope='Consumer post-prompt host-call scope checks only; original artifact/reference/placement/source/monitor/archive gates and quantitative repetition/drift/statistics remain separate.')

def historical_runtime_diagnostic(review,phase_results,declaration):
    declaration_gate(declaration)
    assert review['status']=='pilot_artifact_checks_passed_runtime_only'
    assert review['capture_complete_and_correct'] is True and review['errors']==[] and review['inputs_unchanged'] is True
    assert review['all_runtime_bounds_within_900s'] is True and review['pilot_samples_in_performance_estimator']==0
    assert all(review[k] is False for k in ('actual_decoder_kernel_restriction_qualified','clean_timing_qualified','performance_qualified','serving_qualified'))
    assert all(sha(p)==h for p,h in review['input_sha256'].items()),'Original independently reviewed input changed'
    assert len(phase_results)==2 and {r['arm'] for r in phase_results}=={'green132','green112'}
    assert all(r['mode']=='pilot' and r['acquisition']==0 and len(r['selected_requests'])==6 for r in phase_results)
    for phase in phase_results:
        original={r['role']:r for r in review['rows'] if r['arm']==phase['arm'] and r['condition']=='native'}
        assert set(original)=={'producer','consumer'}
        runs={}
        for role,row in original.items():
            assert sha(row['run'])==row['run_sha256']==review['input_sha256'][row['run']]
            runs[role]=json.loads(Path(row['run']).read_text())
        assert phase==phase_gate(original['producer'],original['consumer'],runs['producer'],runs['consumer'],'pilot')
    return dict(status='consumer_scope_pilot_runtime_only_not_performance',protocol=PROTOCOL,
        runtime_phase_timeout_s=review['runtime_phase_timeout_s'],pilot_samples_in_performance_estimator=0,
        original_joint_clock_envelopes_passed=review['clock_envelopes_passed'],original_joint_rejection_changed=False,
        consumer_original_clock_passed=True,all_selected_calls_after_synchronized_real_sends=True,
        eligible_for_separately_declared_fresh3x10=False,
        fresh_prospective_pilot_required=True,clean_timing_qualified=False,performance_qualified=False,
        serving_qualified=False,primary_J_per_token=None,
        scope='CPU contract check only. Frozen source integration, prospective declaration, a new on-device pilot, full source/output/isolation/placement/monitor/clock gates and complete3x10 cohort required before quantitative admission. Existing historical pilot is not a new prospective pilot.')

def prospective_epoch_gate(prospective,numerical_files,phase_results,mode):
    declaration_gate(prospective['declaration'])
    assert mode in ('pilot','comparison') and phase_results
    assert all(p['mode']==mode for p in phase_results)
    assert prospective['protocol']==PROTOCOL and prospective['status']=='declared_before_model_launch'
    assert type(prospective['created_unix_ns']) is int and prospective['created_unix_ns']>0
    assert prospective['created_unix_ns']<min(r['first_request_submit_unix_ns'] for r in phase_results)
    assert {r['job_id'] for r in phase_results}=={prospective['job_id']}
    assert {r['source_identity'] for r in phase_results}=={prospective['numerical_identity']}
    assert hashlib.sha256(json.dumps(numerical_files,sort_keys=True).encode()).hexdigest()==prospective['numerical_identity']
    expected={'consumer_post_prompt_contract.py','h200_consumer_post_prompt_campaign.py','h200_consumer_post_prompt_review.py','h200_consumer_post_prompt_quant.py','h200_consumer_post_prompt_quant_review.py'}
    assert set(prospective['extra_source_sha256'])==expected
    for name,digest in prospective['extra_source_sha256'].items():
        assert len(digest)==64 and all(c in '0123456789abcdef' for c in digest)
        assert numerical_files['scripts/'+name]==digest,'Prospective scope was absent from the captured source epoch'
    if mode=='pilot':
        assert len(phase_results)==2 and {p['arm'] for p in phase_results}=={'green132','green112'}
        assert all(p['acquisition']==0 and len(p['selected_requests'])==6 for p in phase_results)
    else:
        assert len(phase_results)==9
        for a in range(3):
            cohort=[p for p in phase_results if p['acquisition']==a]
            assert sorted(p['arm'] for p in cohort)==['green112','green132','green132']
            assert all(len(p['selected_requests'])==20 for p in cohort)
    return PROTOCOL

def prospective_runtime_admission(review,phase_results,prospective,numerical_files):
    result=historical_runtime_diagnostic(review,phase_results,prospective['declaration'])
    prospective_epoch_gate(prospective,numerical_files,phase_results,'pilot')
    result.update(status='prospective_consumer_scope_pilot_runtime_only',
        eligible_for_separately_declared_fresh3x10=True,fresh_prospective_pilot_required=False,
        scope='Prospectively declared pilot runtime eligibility only. Fresh fixed3acquisition/10timed cohort and independent source/output/placement/clock/isolation/drift/terminal/archive review remain mandatory; no producer or end-to-end timing admission.')
    return result
