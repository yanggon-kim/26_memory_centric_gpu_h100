"""CPU-only verification after the owned GPU step is terminal."""
from pathlib import Path
import sys,json,datetime
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[2]/'scripts'))
from h200_priority_campaign import load,sha,valid_tokens,strict_reference_record
from controlled_vllm_experiments import validate
from h200_clock_conditioning_pilot import conditioning_gate
from shoreline_campaign import clock_qualification
from shoreline_statistics import hierarchical_interval
session=load(ROOT/'session.json');outcome=load(ROOT/'results/worker_outcome.json')
assert outcome['complete_acquisition_set'] and outcome['qualified_timing_baseline']
assert len(outcome['rows'])==3 and [r['acquisition'] for r in outcome['rows']]==[0,1,2]
pilot=load(ROOT/'results/P4b_eager512_pilot.json');hf_path=ROOT/'results/P4b_eager512_pilot_hf.json';hf=load(hf_path)
assert strict_reference_record(hf,pilot['run_sha256']) and sha(pilot['run'])==pilot['run_sha256']
assert hf['gpu_uuid']==session['gpu_uuid'] and hf['generated_tokens']==512
expected=hf['trials'][0]['output_ids'];assert len(expected)==1 and len(expected[0])==512
assert len(hf['warmups'])==len(hf['trials'])==3
assert all(r['output_ids']==expected for r in hf['warmups']+hf['trials'])
assert len(hf['static_cache_gate']['warmups'])==len(hf['static_cache_gate']['trials'])==3
assert all(r['output_ids']==expected for r in hf['static_cache_gate']['warmups']+hf['static_cache_gate']['trials'])
anchor=None;inputs={str(hf_path):sha(hf_path)}
for row in outcome['rows']:
    path=Path(row['run']);data=load(path);process=load(row['process']);case=data['cases'][0]
    assert sha(path)==row['run_sha256'] and validate(path.parent)==1
    assert process['status']=='complete' and not process['monitor']['failure']
    assert process['source_freeze_identity']==row['source_identity']==session['frozen_source_identity']
    assert row['gpu_uuid']==data['hardware']['uuid']==session['gpu_uuid']
    assert valid_tokens(data,expected) and conditioning_gate(data,True,10)
    assert (case['batch_size'],case['context_length'],case['generated_tokens'])==(1,4096,512)
    assert len(case['trials'])==10 and len(case['warmup_output_ids'])==3
    assert all(t['decode_iterations']==511 and t['timed_generated_tokens']==511 for t in case['trials'])
    identity={'prompt_ids':case['prompt_ids'],'engine_settings':data['engine_settings'],'versions':data['versions'],
        'precision':data['config']['precision'],'seed':data['config']['seed'],'revision':data['config']['model_revision']}
    if anchor is None:anchor=identity
    else:assert identity==anchor
    clock=clock_qualification(data,process['monitor']['source']);assert clock==row['clock'] and clock['passed']
    assert row['step_ms']==[t['wall_ms']/511 for t in case['trials']]
    assert row['gpu_event_step_ms']==[t['cuda_event_ms']/511 for t in case['trials']]
    inputs.update({str(path):sha(path),row['process']:sha(row['process']),process['monitor']['source']:sha(process['monitor']['source'])})
pooled={metric:max(r['clock']['clocks'][metric]['maximum'] for r in outcome['rows'])/min(r['clock']['clocks'][metric]['minimum'] for r in outcome['rows']) for metric in ('sm_clock_mhz','memory_clock_mhz')}
assert pooled==outcome['pooled_clock_ratios'] and all(v<=1.05 for v in pooled.values())
interval=hierarchical_interval([r['step_ms'] for r in outcome['rows']]);assert interval==outcome['ms_per_tick']
result={'reviewed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'qualified_aggregate_conditioned_eager512_baseline',
    'own_Slurm_step':'16372520.2 COMPLETED0:0 at2026-11-30T10:12:45UTC','source_identity':session['frozen_source_identity'],
    'gpu_uuid':session['gpu_uuid'],'batch':1,'context':4096,'generated_tokens':512,'timed_ticks_per_request':511,
    'independent_acquisitions':3,'warmups_per_acquisition':3,'timed_trials_per_acquisition':10,'timed_trials_total':30,
    'pure_decode_timed_tokens':30*511,'strict_full512_dynamic_and_unchanged_StaticCache_passed':True,
    'all_original_clocks_independently_reproduced':True,'pooled_clock_ratios':pooled,'aggregate_ms_per_tick':interval,
    'tokens_per_s':outcome['tokens_per_s'],'input_sha256':inputs,'qualified_timing_baseline':True,
    'per_token_tails_measured':False,'prompt_injection_measured':False,'ordinary_serving_goodput_qualified':False,
    'primary_J_per_token':None,'scope':'Unrestricted GPU1, B1/C4096, fixed memory_settle_v3 outside timed decode. Aggregate511tick means only, firstselectedtoken/prefill/conditioning excluded. Not per-token tails,2048/4096outputs,8Kprompt injection,optimized graph,ordinaryTTFT,loadedgoodput,physicalBW or energy. No old/differentUUID/source timing pooled.'}
(ROOT/'results/longoutput512_CPU_review.json').write_text(json.dumps(result,indent=2)+'\n')
(ROOT/'STATUS.json').write_text(json.dumps({'status':'closed_qualified_aggregate_baseline','review':'results/longoutput512_CPU_review.json','qualified_timing_baseline':True,'P4b_complete':False},indent=2)+'\n')
(ROOT/'results/case_manifest.json').write_text(json.dumps({'P4b_512_eager_baseline':{'status':'complete','scope':'Aggregate conditioned fullGPU511timed decode ticks only','timed_trials':30},'P4b_remaining':{'status':'pending','cases':['2048outputs','4096outputs','8Kprompt injection','per-token tails and mixed phase attribution','loaded serving and energy']}},indent=2)+'\n')
with (ROOT/'analysis/report.md').open('a') as stream:stream.write('\n## Independent terminal review\n\nThree independent acquisitions/30timed requests/15330puredecode timed tokens passed full512dynamic/unchangedStaticCache, originalsource/output/isolation/conditioning and all full-window/pooled clock gates. Original Slurmstep.2COMPLETED0:0 before this review. Aggregate ms/tick='+json.dumps(interval)+'. Per-token tails/injection/2048/4096/ordinaryserving/physicaltraffic/energy remain pending; this completes only the declared aggregate eager512baseline.\n')
print(json.dumps({k:result[k] for k in ('status','aggregate_ms_per_tick','tokens_per_s','pure_decode_timed_tokens')},indent=2))
