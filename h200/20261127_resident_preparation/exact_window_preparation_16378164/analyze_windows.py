"""CPU analysis of validated exact-window intrusion acquisitions.

Input rows come from read_capture(), which binds original source, full outputs,
process ownership, exact flags and clocks. Synthetic fixtures are tests only.
This comparison alone never qualifies physical bandwidth or kernel coverage.
"""
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
REPO=next(p for p in Path(__file__).resolve().parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from h200_priority_campaign import load,sha,valid_tokens
from h200_review_native_model import verified_process
from controlled_vllm_experiments import validate
from h200_clock_conditioning_pilot import conditioning_gate
from shoreline_campaign import clock_qualification
from shoreline_statistics import paired_ratio

CONDITIONS=('control_before','wall_control','event_treatment','control_after')
WINDOWS=((4,5,6),(31,32,33),(60,61,62))
NAMES=('4_6','31_33','60_62')


def read_capture(root,label,condition,acquisition,expected,session,trials=10,profile=False):
    assert condition in CONDITIONS and acquisition in (0,1,2)
    assert trials in (3,10)
    assert not profile or trials==3,'profile samples are bounded pilot only'
    root=Path(root);source=root/'runs'/label/'run.json';data=load(source)
    assert validate(source.parent)==1 and valid_tokens(data,expected) and conditioning_gate(data,True,trials)
    proof=verified_process(root,label,'shoreline_decode.py',session);process=load(proof['process'])
    assert process['allocation_verification']['job_id']==session['slurm_job_id']
    assert process['allocation_verification']['hostname']==session['expected_hostname']
    assert process['allocation_verification']['state']=='RUNNING'
    assert process['actual_loaded_supervisor_source_sha256']==process['script_sha256']['h200_session.py']
    command=process['command'];cfg=command[command.index('--config')+1]
    wanted=[session['python'],str(Path(session['frozen_source_root'])/'scripts/shoreline_decode.py'),
        '--config',cfg,'--gpu-uuid',session['gpu_uuid'],'--output',str(source.parent),'--mode','timing',
        '--generated-tokens','64','--ordinary-control']
    if condition in ('wall_control','event_treatment'):wanted.append('--window-endpoints')
    if condition=='wall_control':wanted.append('--window-wall-control')
    if profile:
        wanted.append('--window-proof-ranges')
        wanted=[str(Path(session['cuda_home'])/'bin/nsys'),'profile','--trace=cuda,nvtx','--cuda-graph-trace=node',
            '--sample=none','--cpuctxsw=none','--capture-range=nvtx','--nvtx-capture=decode',
            '--capture-range-end=stop','--force-overwrite=true','--output',str(root/'profiles'/label),*wanted]
    assert command==wanted,'unexpected numerical route or flags'
    assert load(cfg)==data['config']
    case=data['cases'][0];config=data['config'];engine=data['engine_settings']
    assert case['batch_size']==1 and case['context_length'] in (4096,16384,32704) and case['generated_tokens']==64
    assert len(case['trials'])==trials and len(case['warmup_output_ids'])==3
    assert config['precision']=='BF16' and config['seed']==20261013
    assert config['model_id']=='Qwen/Qwen2.5-32B-Instruct'
    assert config['batch_sizes']==[1] and config['context_lengths']==[case['context_length']]
    assert config['model_revision']=='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
    assert config['config_sha256']=='9c6772f138ef9e5b3d1c18f2c87e451bbc01f5f1a4eabb36f9bf4f53829b903e'
    assert engine['dtype']=='bfloat16' and engine['enforce_eager'] is False
    assert engine['max_model_len']==config['maximum_cache_length']==max(8192,case['context_length']+64)
    assert data['versions']==dict(vllm='0.22.1',torch='2.11.0+cu130',cuda_runtime='13.0')
    assert data['hardware']['uuid']==session['gpu_uuid'] and data['hardware']['sm_count']==132
    assert 'H200' in data['hardware']['name']
    assert all(t['decode_iterations']==63 and t['timed_generated_tokens']==63 for t in case['trials'])
    values={'whole_wall_ms':[t['wall_ms'] for t in case['trials']],
            'whole_GPU_event_ms':[t['cuda_event_ms'] for t in case['trials']]}
    window_clocks={}
    for ticks,name in zip(WINDOWS,NAMES):
        ordinary=[];exact=[]
        for trial in case['trials']:
            if profile:
                annotation=trial['window_profile_annotations']
                assert annotation['profiling_only'] is True and type(annotation['pid']) is int
                assert annotation['selected_GPU_events_recorded']==(condition!='wall_control')
            else:assert 'window_profile_annotations' not in trial,'profiled samples cannot enter clean comparison'
            found=[w for w in trial['ordinary_decode_windows'] if w['ticks']==list(ticks)]
            assert len(found)==1;ordinary.append(found[0]['gpu_event_ms'])
            if condition in ('wall_control','event_treatment'):
                book=trial['exact_decode_step_windows']
                assert book['protocol']=='exact_decode_step_windows_v2' and book['engine_calls_observed']==64
                assert book['active_tick'] is None and book['extra_GPU_synchronization'] is False
                assert book['profile_only_markers_used'] is profile
                assert book['selected_GPU_events_recorded']==(condition=='event_treatment')
                found=[w for w in book['windows'] if w['ticks']==list(ticks)]
                assert len(found)==1;w=found[0];exact.append(w)
                assert w['status']=='complete_instrumented_window_external_gates_pending' and w['timed_tokens']==3
                assert [r['tick'] for r in w['ledger']]==list(ticks)
                for row in w['ledger']:
                    assert row['output_token_counts']==[row['tick']+1]
                    assert row['output_ids']==[expected[0][:row['tick']+1]]
                assert w['hardware_before']['uuid']==w['hardware_after']['uuid']==session['gpu_uuid']
                assert w['hardware_before_query']['end_unix_ns']<=w['wall_start_unix_ns']
                assert w['hardware_after_query']['start_unix_ns']>=w['wall_end_unix_ns']
                assert ordinary[-1]==w['gpu_event_ms']
        if condition=='wall_control':assert all(value is None for value in ordinary)
        else:values[name+'_GPU_event_ms']=ordinary
        if exact:
            values[name+'_wall_ms']=[w['wall_ms'] for w in exact]
            window_clocks[name]=clock_qualification({'cases':[{'trials':exact}]},process['monitor']['source'])
    if profile:
        assert len({t['window_profile_annotations']['pid'] for t in case['trials']})==1
    signature=dict(context=case['context_length'],batch=1,generated_tokens=64,engine=engine,versions=data['versions'],hardware={key:data['hardware'][key] for key in
        ('name','driver','sm_count','compute_capability','total_memory_bytes','l2_bytes','power_limit_w')},
        prompt_ids=case['prompt_ids'],sampling=data['sampling_policy'],
        config={key:config.get(key) for key in ('model_id','model_revision','config_sha256','precision','seed','maximum_cache_length','decode_conditioning')})
    inputs={str(source):sha(source),str(Path(cfg)):sha(cfg)}
    for key in ('process','monitor','log','entry_snapshot','idle_check'):inputs[proof[key]]=sha(proof[key])
    for name in ('shoreline_exact_window.py','shoreline_decode.py','controlled_vllm_experiments.py','decode_precondition.py'):
        digest=process['script_sha256'][name];snapshot=root/'environment/source_snapshots'/(digest+'.py')
        assert sha(snapshot)==digest;inputs[str(snapshot)]=digest
    return dict(acquisition=acquisition,condition=condition,values=values,strict_validation_passed=True,
        timed_trials=trials,pilot=trials!=10,profile_only=profile,
        actor_pid=case['trials'][0]['window_profile_annotations']['pid'] if profile else None,
        whole_clock=clock_qualification(data,process['monitor']['source']),window_clocks=window_clocks,
        signature=signature,gpu_uuid=session['gpu_uuid'],source_identity=session['frozen_source_identity'],
        job_id=session['slurm_job_id'],input_sha256=inputs,run=str(source),run_sha256=sha(source))


def analyze(rows,draws=10000):
    planned={(a,c) for a in range(3) for c in CONDITIONS}
    keys=[(r['acquisition'],r['condition']) for r in rows]
    complete=len(keys)==len(planned) and set(keys)==planned
    exact=bool(rows) and all(r['strict_validation_passed'] for r in rows) and all(
        len({json.dumps(r[k],sort_keys=True) for r in rows})==1 for k in ('signature','gpu_uuid','source_identity','job_id'))
    counts=bool(rows) and all(not r.get('pilot',False) and not r.get('profile_only',False) for r in rows) and all(len(v)==10 and all(isinstance(x,(int,float)) and math.isfinite(x) and x>0 for x in v)
        for r in rows for v in r['values'].values())
    required={c:{'whole_wall_ms','whole_GPU_event_ms'}|({n+'_wall_ms' for n in NAMES} if c in ('wall_control','event_treatment') else set())|
        ({n+'_GPU_event_ms' for n in NAMES} if c!='wall_control' else set()) for c in CONDITIONS}
    counts=counts and all(set(r['values'])==required[r['condition']] for r in rows)
    clocks=bool(rows) and all(r['whole_clock']['passed'] for r in rows) and all(
        set(r['window_clocks'])==(set(NAMES) if r['condition'] in ('wall_control','event_treatment') else set()) and
        all(q['passed'] for q in r['window_clocks'].values()) for r in rows)
    extrema={}
    if clocks:
        for r in rows:
            for q in [r['whole_clock'],*r['window_clocks'].values()]:
                for metric,value in q['clocks'].items():extrema.setdefault(metric,[]).extend((value['minimum'],value['maximum']))
    pooled={k:max(v)/min(v) for k,v in extrema.items()}
    clocks=clocks and set(pooled)=={'sm_clock_mhz','memory_clock_mhz'} and all(v<=1.05 for v in pooled.values())
    result=dict(status='incomplete_or_unqualified',complete_control_matrix=complete,strict_source_output_scope_gate=exact,
        counts_gate=counts,original_clock_gate=clocks,pooled_clock_ratios=pooled,control_drift_gate=False,
        candidate_local_and_whole_intrusion_gate_passed=False,comparisons={},
        actual_kernel_stream_coverage_verified=False,matched_traffic_timing_qualified=False,
        clean_bandwidth_GB_s=None,primary_J_per_token=None,pilot_samples_in_estimator=0,
        scope='Same-job/UUID/source/settings3x10instrumentation contrast only. Local GPU-event endpoint/ledger effect and host-window event insertion are distinct. This analysis alone never certifies kernel/event coverage, physical bandwidth or energy.')
    if not(complete and exact and counts and clocks):return result
    lookup={(r['acquisition'],r['condition']):r for r in rows}
    control_metrics=['whole_wall_ms','whole_GPU_event_ms',*[n+'_GPU_event_ms' for n in NAMES]]
    drift={}
    for metric in control_metrics:
        medians=[[statistics.median(lookup[a,c]['values'][metric]) for c in ('control_before','control_after')] for a in range(3)]
        drift[metric]=dict(by_acquisition=[max(v)/min(v) for v in medians],pooled=max(x for v in medians for x in v)/min(x for v in medians for x in v))
    result['control_drift']=drift
    result['control_drift_gate']=all(all(x<=1.05 for x in d['by_acquisition']) and d['pooled']<=1.05 for d in drift.values())
    if not result['control_drift_gate']:return result
    contrasts=[]
    for treatment in ('wall_control','event_treatment'):
        for metric in ('whole_wall_ms','whole_GPU_event_ms'):contrasts.append((treatment,'control_before',metric))
    for name in NAMES:
        contrasts.extend([('event_treatment','control_before',name+'_GPU_event_ms'),('event_treatment','wall_control',name+'_wall_ms')])
    for numerator,denominator,metric in contrasts:
        interval=paired_ratio([lookup[a,numerator]['values'][metric] for a in range(3)],
            [lookup[a,denominator]['values'][metric] for a in range(3)],draws=draws)
        result['comparisons'][numerator+'/'+denominator+'/'+metric]=interval
    result['candidate_local_and_whole_intrusion_gate_passed']=all(q['ci95'][1]<=1.05 for q in result['comparisons'].values())
    result['status']='intrusion_comparison_passed_coverage_join_pending' if result['candidate_local_and_whole_intrusion_gate_passed'] else 'intrusion_comparison_rejected'
    return result
