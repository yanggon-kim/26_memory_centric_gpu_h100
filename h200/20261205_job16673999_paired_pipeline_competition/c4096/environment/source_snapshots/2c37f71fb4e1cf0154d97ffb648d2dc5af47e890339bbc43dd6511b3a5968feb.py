"""Bounded current-reference full-GPU traffic on an independent owned spare.

A complete capture is not a scientific timing/BW qualification. Three-tick
counters never borrow the denominator from an unmarked63-tick clean request.
"""
from pathlib import Path
import time
from types import SimpleNamespace

SOURCE_AT_IMPORT=Path(__file__).read_bytes()


def replay_receipts(worker,result,expected_case,engine_settings):
    from h200_priority_campaign import load,sha,valid_tokens,case_conditioning_verified
    assert result['status']=='complete' and result['replays']['passed']
    assert result['ticks']==[4,5,6] and result['token_denominator']==3
    proofs=[]
    for row in result['replays']['passes']:
        publication=worker.root/row['publication'];assert sha(publication)==row['sha256']
        record=load(publication);assert record['status']=='complete'
        path=Path(record['output'])/'run.json';run=load(path)
        assert valid_tokens(run,expected_case['trials'][0]['output_ids'])
        assert run['cases'][0]['prompt_ids']==expected_case['prompt_ids']
        assert run['engine_settings']==engine_settings
        assert run['hardware']['uuid']==worker.uuid
        assert run['config']['precision']=='BF16' and run['config']['seed']==20261013
        assert case_conditioning_verified(run,True,3)
        assert run['config']['model_revision']=='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
        proofs.append({'source_run':str(path),'sha256':sha(path),'publication_sha256':sha(publication),
            'exact_full64_outputs_and_conditioning':True})
    assert proofs
    return proofs


def capture(worker):
    from h200_priority_campaign import load,write,sha,publish,limitation,valid_tokens,case_conditioning_verified
    assert SOURCE_AT_IMPORT==(worker.script/Path(__file__).name).read_bytes(),'traffic controller differs from frozen source'
    result={'status':'preparing','engine':'graph','batch':1,'context':4096,'gpu_uuid':worker.uuid,
        'source_identity':worker.settings['frozen_source_identity'],'conditioning':'memory_settle_v3',
        'acquisitions':[],'scientific_qualified':False,'clean_bandwidth_GB_s':None,
        'scope':'Current-allocation fullGPU3x10clean output controls and3independent instrumented3tick DRAM/L2counter ranges. Captures require separate source/clock/isolation review. Counter ticks4-6 and full63tickclean denominators are not interchangeable.'}
    inventory=worker.execute('inventory',[worker.py,worker.script/'inventory.py','--gpu-uuid',worker.uuid,
        '--check-cuda','--output',worker.root/'environment/inventory.json'],timeout=180)
    if inventory['status']!='complete':
        result.update(status='blocked_inventory');write(worker.root/'results/short_traffic_disposition.json',result);return result
    # This existing bounded controller owns the same UUID/session/supervisor.
    from h200_native_counter_campaign import main as native_counter
    native_counter(SimpleNamespace(root=worker.root,session=worker.root/'session.json'))
    native=load(worker.root/'results/native_counter_disposition.json')
    if native['status']!='permission_functional_counter_pilot_passed':
        result.update(status='blocked_native_counter_control');write(worker.root/'results/short_traffic_disposition.json',result)
        publish(worker.root,'H200 fullGPU traffic: preserve profiler/control block before model capture');return result
    limitation(worker.root,'P2a_counter_range_timing_join',
        'Physical traffic uses selectedticks4-6; ordinary reference times average63decode ticks. No matched unprofiled3tick calibration is established by this collector, so cleanGB/s remainsNA. Instrumented profiler duration is not ordinary latency.',
        'configs/P2a_graph_b1_c4096_*.json; results/P2a_graph_b1_c4096_*.json',
        'Collect exact3independent DRAM/L2ranges with unchanged current full64dualHF and3x10clean controls; preserve all denominators/cache/profiler history.',
        'Add a versioned matched3tick unprofiled event-window control with measured intrusion before any clean achieved-BW join; never substitute63tick or profiler-time denominator.')
    pilot=worker.case('graph',1.,0,pilot=True,stock=True,suffix='_P2a_pilot',conditioned=True)
    if not pilot['qualified'] or not worker.reference(pilot['run'],'P2a_pilot'):
        result.update(status='blocked_actual_graph_proof_or_strict_reference')
        write(worker.root/'results/short_traffic_disposition.json',result)
        publish(worker.root,'H200 fullGPU traffic: preserve actual decoder/HF gate failure');return result
    source=load(pilot['run']);expected=source['cases'][0];worker.expected=expected['trials'][0]['output_ids']
    assert len(worker.expected)==1 and all(len(x)==64 for x in worker.expected)
    result['actual_graph_proof']={'case':pilot['id'],'source_run':pilot['run'],'source_sha256':sha(pilot['run'])}
    observed=[]
    for acquisition in range(3):
        remaining=worker.hs.verify_allocation()['effective_launch_cutoff_unix_s']-time.time()
        estimate=max(600,max(observed,default=pilot.get('producer_elapsed_s') or 300)*1.25+120)
        write(worker.root/'results/short_traffic_budget.json',{'acquisition':acquisition,'available_s':remaining,
            'next_pair_estimate_s':estimate,'admitted':remaining>=estimate,'observed_pair_elapsed_s':observed,
            'classification':'analytic scheduling only; no guarantee against early preemption'})
        if remaining<estimate:
            result.update(status='partial_budget');break
        began=time.monotonic()
        control=worker.case('graph',1.,acquisition,stock=True,suffix='_P2a_clean',conditioned=True)
        if control['status']!='complete' or not control['sm_grant_matches_requested_scope']:
            result.update(status='partial_clean_control_failed');break
        clean=load(control['run'])
        assert valid_tokens(clean,worker.expected) and case_conditioning_verified(clean,True,10)
        assert clean['engine_settings']==source['engine_settings']
        worker.traffic(engine='graph',context=4096,batch=1,acquisitions=[acquisition],reference_case=expected,
            include_l2=True,conditioned=True)
        path=worker.root/'results'/f'P2a_graph_b1_c4096_a{acquisition}.json';counter=load(path)
        if counter['status']!='complete':
            result.update(status='partial_counter_failed');break
        receipts=replay_receipts(worker,counter,expected,source['engine_settings'])
        result['acquisitions'].append({'acquisition':acquisition,'clean_case':control['id'],
            'clean_source_run':control['run'],'clean_source_sha256':sha(control['run']),
            'original_clean_clock_gate_passed':control['qualified'],'clean_trials':10,
            'counter_result':str(path),'counter_result_sha256':sha(path),'counter_replays':receipts,
            'physical_counter_capture_passed':True,'clean_bandwidth_GB_s':None})
        observed.append(time.monotonic()-began)
        result['status']='complete_capture_pending_independent_review' if len(result['acquisitions'])==3 else 'partial_capture'
        write(worker.root/'results/short_traffic_disposition.json',result)
        with (worker.root/'analysis/report.md').open('a') as stream:
            stream.write('\nP2a fullGPU acquisition'+str(acquisition)+':10clean full64requests and instrumentedticks4-6 DRAM/L2range captured with exact outputs/conditioning. Original clean clock acceptance='+str(control['qualified'])+'. Independent review and range-matched timing join remain separate; cleanBW/energy/serving areNA.\n')
        publish(worker.root,'H200 conditioned fullGPU traffic acquisition'+str(acquisition)+': paired clean/counter evidence; qualification separate')
    write(worker.root/'results/short_traffic_disposition.json',result)
    publish(worker.root,'H200 conditioned fullGPU traffic: complete/partial capture disposition with strict range limits')
    return result
