"""Bounded stock full-model phase pilot; no Slurm submission or expansion."""
import copy
import hashlib
import json
from pathlib import Path
import time

SOURCE_AT_IMPORT=Path(__file__).read_bytes()
LIMITS=dict(inventory=180,smoke=420,reference=660,pilot=480,margin=120)


def admit(remaining,stages):
    required=sum(LIMITS[k] for k in stages)+LIMITS['margin']
    assert remaining>=required,'complete bounded remaining stages and margin do not fit'
    return required


def phase_records(data,expected):
    from h200_priority_campaign import valid_tokens
    from h200_review_functional_pilots import prefix_coverage
    assert valid_tokens(data,expected)
    assert data['model_phase_protocol']=='stock_model_prefill_clock_v2'
    assert data['baseline_comparison_eligible'] is False
    rows=data['cases'][0]['trials'];assert len(rows)==3
    service=[];submitted=[]
    for trial in rows:
        assert trial['model_phase_protocol']=='stock_model_prefill_clock_v2'
        prime=trial['model_prequeue_conditioning'];assert prime['protocol']=='same_engine_full_prompt_prequeue_v2'
        identity=prime['request_identity']
        assert identity['internal_request_id']==prime['internal_request_id']
        assert identity['external_request_id']==identity['state_external_request_id']==prime['request_id']
        assert identity['external_to_internal_ids']==[prime['internal_request_id']]
        assert prime['internal_state_present_after'] is False and prime['external_to_internal_ids_after']==[]
        assert prime['prompt_tokens']==16384 and prime['first_selected_token_ids']==[expected[0][0]]
        assert prime['finished'] is True and prime['cached_tokens']==0 and prime['engine_steps']==1
        prefill=trial['prefill_and_first_token'];assert prefix_coverage(prefill,16384)
        assert prefill['whole'] and prefill['token_budget']==16384
        assert prime['completed_unix_ns']<=prefill['submit_start_unix_ns']
        service.append(prefill)
        window=copy.deepcopy(prefill)
        window.update(hardware_before=prefill['submission_hardware_before'],
            wall_start_unix_ns=prefill['submit_start_unix_ns'],wall_end_unix_ns=prefill['first_token_observed_unix_ns'])
        submitted.append(window)
    return service,submitted


def run(worker):
    from h200_priority_campaign import config,load,write,sha,valid_tokens,strict_reference_record,limitation
    from publication import journal
    from shoreline_campaign import clock_qualification
    assert hashlib.sha256(SOURCE_AT_IMPORT).hexdigest()==sha(worker.script/Path(__file__).name)
    for name in ('h200_model_prefill_clock.py','model_prefill_condition.py','h200_startup_diagnostic.py'):
        assert sha(Path(__file__).with_name(name))==sha(worker.script/name),'frozen controller dependencies differ'
    remaining=lambda:worker.hs.verify_allocation()['effective_launch_cutoff_unix_s']-time.time()
    required=admit(remaining(),('inventory','smoke','reference','pilot'))
    write(worker.root/'results/budget.json',dict(required_s=required,limits=LIMITS,
        scope='Conservative process bounds only; no guarantee against preemption or I/O delay. One pilot, no automatic quantitative or connector expansion.'))
    stages=(('inventory','inventory.py',['--gpu-uuid',worker.uuid,'--check-cuda','--output',worker.root/'environment/inventory.json']),)
    for label,entry,args in stages:
        proc=worker.execute(label,[worker.py,worker.script/entry,*args],timeout=LIMITS[label])
        assert proc['status']=='complete'
    cfg=config(worker.root,'graph',16384,3,1)
    label='stock_full64_smoke';output=worker.root/'runs'/label
    admit(remaining(),('smoke','reference','pilot'))
    proc=worker.execute(label,[worker.py,worker.script/'controlled_vllm_experiments.py',
        '--config',cfg,'--gpu-uuid',worker.uuid,'--output',output,'--mode','timing','--generated-tokens','64'],timeout=LIMITS['smoke'])
    assert proc['status']=='complete' and valid_tokens(load(output/'run.json'))
    source=output/'run.json';source_sha=sha(source)
    admit(remaining(),('reference','pilot'))
    hf=worker.root/'results'/('stock_full64_smoke_hf.json')
    proc=worker.execute('stock_full64_smoke_hf',[worker.py,worker.script/'hf_full_reference.py',
        '--source-run',source,'--gpu-uuid',worker.uuid,'--output',hf],timeout=LIMITS['reference'])
    assert proc['status']=='complete' and strict_reference_record(load(hf),source_sha)
    expected=load(source)['cases'][0]['trials'][0]['output_ids']
    write(worker.root/'results/smoke_reference.json',dict(status='fresh_owned_full64_dual_HF_passed',
        run=str(source),run_sha256=source_sha,strict_reference=str(hf),strict_reference_sha256=sha(hf)))
    journal(worker.root,'H200 full-model phase pilot: fresh owned full64 dual-HF prerequisites')
    admit(remaining(),('pilot',))
    label='stock_model_phase_a0';target=worker.root/'runs'/label
    proc=worker.execute(label,[worker.py,worker.script/'h200_startup_diagnostic.py',
        '--entry','h200_model_prefill_clock.py','--',
        '--config',cfg,'--gpu-uuid',worker.uuid,'--output',target,'--acquisition','0',
        '--reference-run',source,'--strict-reference',hf],timeout=LIMITS['pilot'])
    assert proc['status']=='complete'
    data=load(target/'run.json');ledger=load(target/'model_prefill_clock.json')
    assert ledger['status']=='full_model_phase_pilot_captured_pending_independent_review'
    assert len(ledger['records'])==6 and all(r['status']=='complete' for r in ledger['records'])
    assert all(r['result']['output_ids']==expected for r in ledger['records'])
    assert data['hardware']['uuid']==worker.uuid and data['versions']==load(source)['versions']
    service,submitted=phase_records(data,expected)
    monitor=proc['monitor']['source']
    service_clock=clock_qualification({'cases':[{'trials':service}]},monitor)
    submit_clock=clock_qualification({'cases':[{'trials':submitted}]},monitor)
    samples=[json.loads(line) for line in Path(monitor).read_text().splitlines()]
    coverage={name:[sum(t['wall_start_unix_ns']<=s['unix_ns']<=t['wall_end_unix_ns'] for s in samples)
                   for t in trials] for name,trials in [('service',service),('submission',submitted)]}
    sampled=all(n>0 for counts in coverage.values() for n in counts)
    passed=service_clock['passed'] and submit_clock['passed'] and sampled
    outcome=dict(status='stock_model_phase_pilot_clock_passed_pending_external_review' if passed else 'stock_model_phase_pilot_clock_rejected',
        protocol='stock_model_prefill_clock_v2',source_identity=worker.settings['frozen_source_identity'],
        gpu_uuid=worker.uuid,independent_acquisitions=1,warmups=3,pilot_observations=3,
        run=str(target/'run.json'),run_sha256=sha(target/'run.json'),
        ledger=str(target/'model_prefill_clock.json'),ledger_sha256=sha(target/'model_prefill_clock.json'),
        process=proc,service_clock=service_clock,submit_clock=submit_clock,
        interior_clock_samples_per_trial=coverage,
        raw_monitor=str(monitor),producer_timing_qualified=False,serving_qualified=False,
        ordinary_TTFT=None,primary_J_per_token=None,
        scope='One stock-only instrumented pilot with full-model prequeue priming. No3x10performance, native connector, HTTP/goodput or energy inference. No automatic retry or expansion. Independent terminal source/process/archive review required.')
    write(worker.root/'results/model_phase_pilot.json',outcome)
    if not passed:
        limitation(worker.root,'model_phase_clock','Unchanged5% prefill clock gate or interior sampling rejected after actual-model prequeue priming',
            'results/model_phase_pilot.json; runs/stock_model_phase_a0/model_prefill_clock.json',
            'Fresh full64 dual-HF reference; one same-engine full-prompt/one-token priming request per target; all raw samples/endpoints retained',
            'Stop unchanged conditioning retries. Continue eligible instrumented connector attribution/full-GPU physical traffic and scheduling; no clean producer claim until a distinct supported remedy passes.')
    with (worker.root/'analysis/report.md').open('a') as f:
        f.write('\n'+outcome['status']+'. One stock-only instrumented pilot; no model performance or serving qualification. Service and submit clock gates remain5%; every failed window is retained. Evidence: results/model_phase_pilot.json.\n')
    journal(worker.root,'H200 actual-model prefill phase: bounded pilot and original clock disposition')
    return outcome
