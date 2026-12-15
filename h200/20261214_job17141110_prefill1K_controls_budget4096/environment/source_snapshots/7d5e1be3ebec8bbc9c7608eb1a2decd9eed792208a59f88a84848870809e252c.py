"""Independent read-only eager worker pilot review; never serving admission.

No scheduler/GPU calls or original-run writes. Uses registered retained source
snapshots so allocation-local /tmp files are not needed after closeout. Pilot
samples establish lifecycle budgets only; actual placement and quantitative
three-acquisition performance evidence remain separate gates.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import traceback

SOURCE_AT_IMPORT=Path(__file__).read_bytes()
ENTRY='h200_eager_worker_host_role.py'
LABEL='matched_eager_worker_host'
PROTOCOL='matched_eager_worker_host_timing_v1'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text())
def integer(value,minimum=0):assert type(value) is int and value>=minimum;return value


class Inputs:
    def __init__(self):self.hashes={}
    def checked(self,path,digest=None):
        path=Path(path);assert path.is_absolute() and not path.is_symlink()
        actual=sha(path)
        if digest is not None:assert actual==digest,'retained input hash changed: '+str(path)
        if str(path) in self.hashes:assert self.hashes[str(path)]==actual,'input changed during review'
        self.hashes[str(path)]=actual
        return path
    def read(self,path,digest=None):return load(self.checked(path,digest))
    def unchanged(self):assert all(sha(p)==h for p,h in self.hashes.items()),'input changed during review'


def snapshot(base,name,files,inputs):
    digest=files['scripts/'+name]
    return inputs.checked(Path(base)/'environment/source_snapshots'/(digest+'.py'),digest)


def module(path):
    spec=importlib.util.spec_from_file_location('retained_'+sha(path),path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def literal(path,name):
    nodes=[n.value for n in ast.parse(Path(path).read_text()).body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id==name for t in n.targets)]
    assert len(nodes)==1;return ast.literal_eval(nodes[0])


def pinned_clock(path,windows,monitor):
    tree=ast.parse(Path(path).read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='clock_qualification']
    assert len(nodes)==1
    namespace={'json':json,'Path':Path}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    for row in windows:
        for endpoint in ('hardware_before','hardware_after'):
            for key in ('sm_clock_mhz','memory_clock_mhz'):
                v=row[endpoint][key];assert type(v) in (int,float) and math.isfinite(v) and v>0
    for sample in (json.loads(s) for s in Path(monitor).read_text().splitlines() if s.strip()):
        if any(w['wall_start_unix_ns']<=sample['unix_ns']<=w['wall_end_unix_ns'] for w in windows):
            for key in ('sm_clock_mhz','memory_clock_mhz'):
                v=sample[key];assert type(v) in (int,float) and math.isfinite(v) and v>0
    return namespace['clock_qualification']({'cases':[{'trials':windows}]},monitor)


def energy(row,calibration,cleanup_end):
    before=row['raw_energy_counter']['before'];after=row['raw_energy_counter']['after']
    for value in (before,after):
        assert integer(value['query_start_unix_ns'],1)<=integer(value['query_end_unix_ns'],1)
        if value['status']=='available':integer(value['energy_mj']);assert value['error'] is None
        else:assert value['status']=='unavailable' and value['energy_mj'] is None and value['error']
    assert before['query_end_unix_ns']<=calibration['submit_unix_ns']
    assert calibration['final_call_return_unix_ns']<=row['completed_unix_ns']<=after['query_start_unix_ns']
    assert after['query_end_unix_ns']<=cleanup_end
    present=before['status']==after['status']=='available'
    delta=after['energy_mj']-before['energy_mj'] if present else None
    return dict(status='counter_reset' if present and delta<0 else 'available_unqualified' if present else 'unavailable',
        raw_counter_delta_mj=delta,primary_J_per_token=None,
        scope='Role lifecycle including waiting and post-request counter query. Not aligned with per-call timing; no cadence/agreement/all-board energy qualification.')


def trial_metrics(run,pair,proof,request_id,validate_queries,accounting_sources):
    assert run['protocol']==pair['protocol']==PROTOCOL and pair['synthetic_payload'] is False
    assert run['status']=='complete_pending_independent_review' and run['current_trial'] is None
    assert run['job_id']==pair['job_id']==proof['job_id']
    assert run['source_identity']==proof['numerical_identity']
    assert run['versions']==proof['versions'] and run['optional_dependencies']==proof['optional_dependencies']
    assert run['request_accounting_source_sha256']==accounting_sources
    assert run['consumer_control']==pair['consumer_control']==proof['arm']
    assert run['mode']==pair['mode'] and pair['mode'] in ('pilot','comparison')
    assert run['acquisition']==pair['acquisition'] and type(run['acquisition']) is int and run['acquisition'] in range(3)
    assert pair['warmup_trials']==run['warmup_trials']==3
    timed=3 if pair['mode']=='pilot' else 10
    assert pair['timed_trials']==run['timed_trials']==timed
    assert pair['context']==4096 and pair['generated_tokens']==64
    assert len(pair['documents'])==len(proof['requests'])==len(proof['references'])==2
    assert [d['document_index'] for d in pair['documents']]==[0,1]
    for i,document in enumerate(pair['documents']):
        reference=proof['references'][i]
        assert document==dict(document_index=i,reference_run=reference['source'],reference_run_sha256=reference['source_sha256'],
            strict_HF_reference=reference['HF_reference'],strict_HF_reference_sha256=reference['HF_reference_sha256'])
    role=run['role'];assert role in ('stock','producer','consumer')
    target='producer' if role=='stock' else role
    assert run['gpu_uuid']==pair['roles'][target]['gpu_uuid']==run['hardware']['uuid']
    assert run['hardware']['sm_count']==132 and 'H200' in run['hardware']['name']
    assert run['observed_engine_settings']==dict(enforce_eager=True,max_num_seqs=1,dtype=run['observed_engine_settings']['dtype'],quantization=None)
    assert run['observed_engine_settings']['dtype'] in ('bfloat16','torch.bfloat16')
    assert run['actual_loaded_actor_sha256']==proof['numerical_files']['scripts/'+ENTRY]
    assert run['clean_timing_qualified'] is False and run['serving_qualified'] is False and run['transfer_drain_qualified'] is False
    assert all(run[k] is None for k in ('decoder_GPU_event_ms','end_to_end_goodput','primary_J_per_token'))
    assert not any(run.get(k) for k in ('error','engine_cleanup_error','green_cleanup_error'))
    rows=run['trials'];assert len(rows)==2*(3+timed)
    metrics={str(i):dict(prefill_first_call_host_ms=[],first_handoff_call_host_ms=[],post_prompt_decode_calls_host_ms=[],
        whole_request_host_ms=[],producer_send_readiness_since_submit_host_ms=[],raw_energy=[]) for i in range(2)}
    windows=[];ids=[];previous_end=0
    for index,row in enumerate(rows):
        trial=index//2;document=index%2;warm=trial<3;ids.append(row['request_id'])
        assert integer(row['trial'])==trial and integer(row['document_index'])==document and row['warmup'] is warm
        marker=('w' if warm else 't')+str(trial)+'_d'+str(document)
        rid=request_id(pair['request_prefix']+'_'+marker,pair['host'],pair['roles']['producer']['port'],pair['host'],pair['roles']['consumer']['port'])
        assert row['request_id']==rid and row['status']=='exact_output_and_query_checks_passed'
        expected=proof['requests'][document]['expected_output_ids'];prompt=proof['requests'][document]['prompt_token_ids']
        assert len(expected)==64 and len(prompt)==4096 and all(type(v) is int and v>=0 for v in expected+prompt)
        c=row['calibration'];assert c['protocol']=='native_eager_B1C4096_host_step_calibration_v1'
        assert c['actual_loaded_timing_adaptor_sha256']==proof['numerical_files']['scripts/worker_host_clock.py']
        assert c['status']=='exact_outputs_and_logical_queries_passed_external_gates_pending'
        assert c['role']==role and c['request_id']==rid and c['warmup'] is warm
        assert c['observed_engine_settings']==run['observed_engine_settings']
        assert c['prompt_tokens']==4096 and c['canonical_generated_tokens']==64
        count=63 if role=='consumer' else 1
        assert c['expected_role_outputs']==count and c['output_ids']==(expected[1:] if role=='consumer' else expected[:1])
        assert c['observer_present'] is warm and c['active_call'] is None and c['engine_request_preemptions']==0
        assert c['clean_timing_qualified'] is False and c['serving_qualified'] is False
        assert all(c[k] is None for k in ('decoder_GPU_event_ms','end_to_end_goodput','primary_J_per_token'))
        if warm:
            assert c['warmup_observer_closed'] is True
            validate_queries(row['warmup_scheduler_rows'],'producer' if role=='stock' else role,rid,4096,64)
        else:assert 'warmup_scheduler_rows' not in row and 'warmup_observer_closed' not in c
        steps=c['steps'];assert len(steps)==count
        assert previous_end<=integer(c['submit_unix_ns'],1)<=integer(steps[0]['start_unix_ns'],1)
        cached_before=0
        for step_index,step in enumerate(steps):
            before=integer(step['start_unix_ns'],1);after=integer(step['end_unix_ns'],1)
            assert before<=after and integer(step['host_elapsed_ns'],1)>0
            if step_index:assert steps[step_index-1]['end_unix_ns']<=before
            returned=step['returned_requests'];assert len(returned)==1
            output=returned[0];assert output['request_id']==rid
            wanted=expected[1:step_index+2] if role=='consumer' else expected[:1]
            assert output['output_ids']==[wanted] and all(type(v) is int and v>=0 for v in output['output_ids'][0])
            final=step_index==count-1
            assert output['finished'] is final and output['finish_reasons']==['length' if final else None]
            cached=integer(output['num_cached_tokens']);assert cached==(4096 if role=='consumer' else 0)
            computed_before=integer(step['computed_before']);computed_after=integer(step['computed_after'])
            assert computed_before==(0 if step_index==0 else 4096+step_index)
            assert computed_after==(4097+step_index if role=='consumer' else 4096)
            queries=computed_after-computed_before-(cached-cached_before)
            assert queries==step['logical_input_queries']==(1 if role=='consumer' else 4096);cached_before=cached
            assert step['phase']==(('handoff_first_query' if step_index==0 else 'post_prompt_decode') if role=='consumer' else 'prefill_and_first_token')
        assert integer(c['final_call_return_unix_ns'],1)==steps[-1]['end_unix_ns']<=integer(row['completed_unix_ns'],1)
        assert c['final_call_return_unix_ns']<=pair['deadline_unix_s']*1e9
        assert integer(c['submit_to_final_call_return_host_ns'],1)>=sum(s['host_elapsed_ns'] for s in steps)
        previous_end=row['completed_unix_ns']
        decode=[s['host_elapsed_ns']/1e6 for s in steps[1:]] if role=='consumer' else []
        assert c['post_prompt_decode_call_host_ms']==decode
        assert c['first_handoff_call_host_ms']==(steps[0]['host_elapsed_ns']/1e6 if role=='consumer' else None)
        for endpoint in ('hardware_before','hardware_after'):
            hardware=row[endpoint];assert hardware['uuid']==run['gpu_uuid']
            for key in ('sm_count','l2_bytes','power_limit_w'):
                assert type(hardware[key]) in (int,float) and math.isfinite(hardware[key]) and hardware[key]>0
                assert hardware[key]==run['hardware'][key]
        if role=='consumer':
            first=c['producer_first_observation'];assert first['request_id']==rid and first['first_token']==expected[0]
            assert first['pair_sha256']==run['pair_sha256'] and first['document_index']==document
            assert integer(first['producer_step_return_unix_ns'],1)<=c['submit_unix_ns']
        else:assert c['producer_first_observation'] is None
        if role=='producer':
            assert c['final_call_return_unix_ns']<=row['first_publication_return_unix_ns']<=row['all_native_sends_observed_unix_ns']
            assert row['consumer_completion_unix_ns']>=c['final_call_return_unix_ns']
        raw=energy(row,c,run['cleanup_completed_unix_ns']);metrics[str(document)]['raw_energy'].append(dict(warmup=warm,**raw))
        if not warm:
            value=metrics[str(document)];value['whole_request_host_ms'].append(c['submit_to_final_call_return_host_ns']/1e6)
            value['post_prompt_decode_calls_host_ms'].append(decode)
            value['first_handoff_call_host_ms'].append(c['first_handoff_call_host_ms'])
            if role!='consumer':value['prefill_first_call_host_ms'].append(steps[0]['host_elapsed_ns']/1e6)
            if role=='producer':value['producer_send_readiness_since_submit_host_ms'].append((row['all_native_sends_observed_unix_ns']-c['submit_unix_ns'])/1e6)
            windows.append(dict(row,wall_start_unix_ns=c['submit_unix_ns'],wall_end_unix_ns=c['final_call_return_unix_ns']))
    assert len(set(ids))==len(ids)
    if role!='stock':
        assert run['native_buffers']['receive_store_entries']==run['native_buffers']['allocated_host_tensor_blocks']==0
        assert run['effective_native_transport']==proof['effective_native_transport'][role]
    if role=='consumer' and pair['consumer_control']!='stock':
        green=run['green_control'];requested=132 if pair['consumer_control']=='green132' else 112
        assert green['requested_sm_count']==green['allocation']['actual_sm_count']==green['initial_stream']['actual_sm_count']==requested
        assert green['allocation']['device_sm_count']==132
        assert green['initial_stream']['green_context_id']==green['allocation']['green_context_id']
        assert green['wrapper_removed'] is True and green['total_calls']==len(rows)*63
        assert green['actual_kernel_placement_qualified'] is False and green['clean_timing_qualified'] is False
    return dict(by_document=metrics,clock_windows=windows,request_ids=ids,
        clock_endpoint_scope=('Before request and after consumer acknowledgement; producer endpoint includes peer waiting.' if role=='producer' else 'Before request and after request completion; distinct from per-call timestamps.'),
        clean_timing_qualified=False,serving_qualified=False,primary_J_per_token=None)


def paired(producer,consumer):
    assert producer['gpu_uuid']!=consumer['gpu_uuid']
    assert producer['pair_sha256']==consumer['pair_sha256']
    assert producer['source_identity']==consumer['source_identity'] and len(producer['trials'])==len(consumer['trials'])
    for source,target in zip(producer['trials'],consumer['trials']):
        assert (source['trial'],source['document_index'],source['request_id'])==(target['trial'],target['document_index'],target['request_id'])
        actual=source['calibration'];first=target['calibration']['producer_first_observation']
        assert first['producer_step_return_unix_ns']==actual['final_call_return_unix_ns']
        assert first['first_token']==actual['output_ids'][0]
        assert source['consumer_completion_unix_ns']==target['calibration']['final_call_return_unix_ns']
        # Publication-return is stamped after atomic visibility. The consumer
        # may run before that later stamp; it is not a happens-before edge.
        assert actual['final_call_return_unix_ns']<=target['calibration']['submit_unix_ns']


def process_review(base,session,pair_path,proof,role,inputs):
    files=proof['numerical_files'];run_path=base/'runs/timing/run.json'
    run=inputs.read(run_path);process=inputs.read(base/'results/processes'/(LABEL+'.json'))
    assert process['status']=='complete' and process['exit_code']==0 and process['label']==LABEL
    assert process['source_freeze_identity']==session['frozen_source_identity']==proof['numerical_identity']
    assert integer(process['pid'],2)>1
    scripts={Path(n).name:h for n,h in files.items() if Path(n).parent==Path('scripts') and Path(n).suffix=='.py'}
    assert process['script_sha256']==scripts
    assert process['actual_loaded_supervisor_source_sha256']==scripts['h200_session.py']
    assert hashlib.sha256(SOURCE_AT_IMPORT).hexdigest()==scripts['h200_review_eager_worker_host.py'],'reader not registered in captured epoch'
    for name in scripts:snapshot(base,name,files,inputs)
    expected=[session['python'],str(Path(session['frozen_source_root'])/'scripts'/ENTRY),'--pair-config',str(pair_path),
        '--role',role,'--gpu-uuid',session['gpu_uuid'],'--output',str(base/'runs/timing')]
    assert process['command']==expected
    inputs.checked(base/'logs'/(LABEL+'.log'),process['log_sha256'])
    allocation=process['allocation_verification']
    assert allocation['job_id']==session['slurm_job_id']==pair_path_job(pair_path,inputs)
    assert allocation['state']=='RUNNING' and allocation['hostname']==session['expected_hostname']
    monitor=process['monitor'];assert monitor['failure'] is None
    path=Path(monitor['source']);assert path==base/'results/monitors'/(LABEL+'.jsonl')
    publication=monitor['publication'];assert publication['protocol']==session['monitor_spool_protocol']=='node_local_jsonl_v1'
    assert publication['status']=='closed_writer_bytes_verified' and publication['writer_stopped_before_copy'] is True
    assert Path(publication['local_source']).is_relative_to(Path(session['workspace'])/'monitor_spool')
    inputs.checked(path,publication['sha256']);assert path.stat().st_size==publication['bytes']>0
    samples=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert samples and any(s['pids'] for s in samples)
    for sample in samples:
        assert sample['gpu_uuid']==session['gpu_uuid'] and not sample.get('rejection')
        assert set(sample['owned_ancestry'])=={str(integer(pid,1)) for pid in sample['pids']}
        assert all(v is True for v in sample['owned_ancestry'].values())
    completion=module(snapshot(base,'h200_actor_completion.py',files,inputs));completion.verify(process,samples,session)
    boundary=process['monitor']['completion_boundary']
    for name in ('spec','ready','ack'):inputs.checked(boundary[name],boundary[name+'_sha256'])
    inputs.checked(base/'runs/timing/cleanup.json')
    idle=inputs.read(base/'results/idle_checks'/(LABEL+'.json'));assert idle['passed'] is True and idle['required_idle_s']>=10
    assert inputs.read(base/'results/current_process.json')['status']=='idle'
    assert not (base/'runs/timing/deadline.json').exists() and not (base/'runs/timing/completion_error.json').exists()
    return run,process,path


def pair_path_job(path,inputs):return inputs.read(path)['job_id']


def functional_inputs(base,proof,pair,inputs):
    files=proof['numerical_files'];assert proof['status']=='closed_finite_functional_launch_prerequisites_observed'
    assert hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()==proof['numerical_identity']
    assert proof['validator_sha256']==files['scripts/closed_finite_proof.py']
    assert proof['job_id']==pair['job_id'] and proof['hostname']==pair['hostname']
    assert proof['allocated_GPU_UUIDs']==[pair['roles'][r]['gpu_uuid'] for r in ('producer','consumer')]
    assert proof['arm']==pair['consumer_control']
    for path,digest in proof['input_sha256'].items():inputs.checked(path,digest)
    for path,digest in proof['dependency_sha256'].items():
        if Path(path).parent.name=='scripts' and 'scripts/'+Path(path).name in files:
            assert digest==files['scripts/'+Path(path).name];snapshot(base,Path(path).name,files,inputs)
        else:inputs.checked(path,digest)
    original=inputs.read(proof['source_pair'],proof['source_pair_sha256'])
    assert original['protocol']=='native_distinct_finite_functional_v1' and original['payload_proof'] is True
    assert original['job_id']==pair['job_id'] and original['hostname']==pair['hostname']
    assert original['finite_completion_protocol']=='native_eager_finite_v1'
    assert [original['roles'][r]['gpu_uuid'] for r in ('producer','consumer')]==proof['allocated_GPU_UUIDs']
    native_review=module(snapshot(base,'native_finite_review.py',files,inputs))
    pd=module(snapshot(base,'h200_native_pd_contract.py',files,inputs))
    old=sys.modules.get('h200_native_pd_contract');sys.modules['h200_native_pd_contract']=pd
    try:
        raw={}
        completion=module(snapshot(base,'h200_actor_completion.py',files,inputs))
        expected_scripts={Path(n).name:h for n,h in files.items() if Path(n).parent==Path('scripts') and Path(n).suffix=='.py'}
        for role in ('producer','consumer'):
            provenance=proof['role_proofs'][role]
            for field,digest in (('process','process_sha256'),('log','log_sha256'),('monitor','monitor_sha256'),('idle_check','idle_sha256')):inputs.checked(provenance[field],provenance[digest])
            functional_base=Path(provenance['process']).parents[2];run_path=functional_base/'runs/finite/run.json'
            assert str(run_path) in proof['input_sha256'], 'functional run absent from proof input map'
            raw[role]=inputs.read(run_path,proof['input_sha256'][str(run_path)])
            process=inputs.read(provenance['process']);session=inputs.read(functional_base/'session.json')
            assert process['status']=='complete' and process['exit_code']==0 and process['monitor']['failure'] is None
            assert process['script_sha256']==expected_scripts
            assert process['source_freeze_identity']==session['frozen_source_identity']==proof['numerical_identity']
            assert raw[role]['gpu_uuid']==session['gpu_uuid']==pair['roles'][role]['gpu_uuid']
            assert raw[role]['frozen_source_identity']==proof['numerical_identity'] and raw[role]['versions']==proof['versions']
            command=process['command']
            for flag,value in (('--role',role),('--gpu-uuid',session['gpu_uuid']),('--pair-config',proof['source_pair']),('--output',str(functional_base/'runs/finite'))):
                assert command.count(flag)==1 and command[command.index(flag)+1]==value
            assert command.count(str(Path(session['frozen_source_root'])/'scripts/h200_eager_native_capture.py'))==1
            samples=[json.loads(line) for line in inputs.checked(provenance['monitor']).read_text().splitlines() if line.strip()]
            completion.verify(process,samples,session)
        assert native_review.review(raw['producer'],raw['consumer'],proof['requests'],proof['source_pair_sha256'])==proof['artifact_review']
    finally:
        if old is None:sys.modules.pop('h200_native_pd_contract',None)
        else:sys.modules['h200_native_pd_contract']=old
    reference_module=module(snapshot(base,'h200_priority_campaign.py',files,inputs))
    for i,reference in enumerate(proof['references']):
        source=inputs.read(reference['source'],reference['source_sha256']);hf=inputs.read(reference['HF_reference'],reference['HF_reference_sha256'])
        assert reference_module.valid_tokens(source) and reference_module.strict_reference_record(hf,reference['source_sha256'])
        assert source['hardware']['uuid']==hf['gpu_uuid']==pair['roles']['producer']['gpu_uuid']
        assert 'H200' in source['hardware']['name'] and source['hardware']['sm_count']==132
        cfg=source['config'];assert cfg['seed']==20261013 and cfg['precision']=='BF16'
        assert cfg['model_id']=='Qwen/Qwen2.5-32B-Instruct' and cfg['model_revision']=='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
        assert not cfg.get('decode_conditioning')
        case=source['cases'][0];assert (case['batch_size'],case['context_length'],case['generated_tokens'])==(1,4096,64)
        expected=proof['requests'][i]['expected_output_ids'];assert case['prompt_ids']==[proof['requests'][i]['prompt_token_ids']]
        assert source['engine_settings']==proof['engine_settings'] and source['versions']==proof['versions']
        assert all(v==[expected] for v in case['warmup_output_ids']+[t['output_ids'] for t in case['trials']])
        for gate in (hf,hf['static_cache_gate']):
            assert all(len(gate[k])==3 and all(t['output_ids']==[expected] for t in gate[k]) for k in ('warmups','trials'))
        assert hf['static_cache_gate']['adapter_sha256']==files['scripts/software_decode_experiments.py']
    return pd.request_id,native_review.validate_queries


def expected_phases(question):
    if question=='decoder_full_vs_restricted':return [('green132','native'),('green112','native')]
    assert question=='producer_connector_penalty';return [('stock','stock_before'),('stock','native'),('stock','stock_after')]


def runtime_bound(elapsed_s,run):
    assert run['mode']=='pilot' and len(run['trials'])==12
    assert type(elapsed_s) in (int,float) and math.isfinite(elapsed_s) and elapsed_s>0
    elapsed_s=float(elapsed_s)
    requests=[(r['raw_energy_counter']['after']['query_end_unix_ns']-r['raw_energy_counter']['before']['query_start_unix_ns'])/1e9 for r in run['trials']]
    assert all(math.isfinite(v) and v>0 for v in requests) and sum(requests)<=elapsed_s+.001
    timed=[v for r,v in zip(run['trials'],requests) if not r['warmup']];assert len(timed)==6
    oneoff=max(0,elapsed_s-sum(timed))
    bound=max(120,math.ceil(1.25*(oneoff+20*max(timed))+30))
    return dict(timeout_s=bound,within_actor900second_watchdog=bound<=900,
        observed_process_s=elapsed_s,observed_initialization_warmup_other_s=oneoff,
        slowest_timed_request_s=max(timed),future_timed_requests=20,future_warmup_requests=6,
        pilot_samples_in_performance_estimator=0,scope='Lifecycle budget only for26requests across2documents; no latency/goodput prediction or qualification.')


def review(root):
    root=Path(root).resolve();inputs=Inputs();outcome=inputs.read(root/'results/worker_outcome.json')
    planned=expected_phases(outcome['question']);errors=[];rows=[];keys=[];native={}
    manifest=inputs.read(root/'case_manifest.json');admission=inputs.read(root/'environment/admission.json')
    assert outcome['mode']==manifest['mode']=='pilot' and manifest['protocol']==PROTOCOL
    for capture in outcome['captures']:
        arm,condition=capture['arm'],capture['condition'];keys.append((arm,condition))
        try:
            assert (arm,condition) in planned and keys.count((arm,condition))==1
            index=planned.index((arm,condition));case=manifest['cases'][index]
            assert (case['index'],case['arm'],case['condition'],case['status'])==(index,arm,condition,'closed_lifecycles_pending_independent_review')
            assert Path(capture['phase'])==root/f'p{index}_{condition}_{arm}'
            wanted={'producer','consumer'} if condition=='native' else {'stock'}
            records=capture['records'];assert {r['role'] for r in records}==wanted and len(records)==len(wanted)
            for record in records:
                base=Path(record['base']);assert base==Path(capture['phase'])/condition/record['role']
                session=inputs.read(base/'session.json');pair_path=base.parent/'pair.json';pair=inputs.read(pair_path)
                assert pair['consumer_control']==arm and pair['mode']=='pilot' and pair['acquisition']==0
                proof=inputs.read(pair['functional_proof'],pair['functional_proof_sha256'])
                files=proof['numerical_files'];assert files==admission['source']['numerical_files']
                assert proof['numerical_identity']==admission['source']['numerical_identity']
                inputs.checked(root/'environment/controller_source.py',files['scripts/h200_eager_worker_host_campaign.py'])
                assert admission['source']['controller_sha256']==files['scripts/h200_eager_worker_host_campaign.py']
                assert sha(pair['functional_proof'])==admission['proof_sha256'][arm]
                assert pair['job_id']==admission['allocation']['job_id'] and pair['hostname']==admission['allocation']['hostname']
                assert pair['deadline_unix_s']<=admission['allocation']['effective_launch_cutoff_unix_s']
                assert session['allocated_GPU_UUIDs']==proof['allocated_GPU_UUIDs']
                assert Path(record['run'])==base/'runs/timing/run.json'
                assert Path(record['process'])==base/'results/processes'/(LABEL+'.json')
                assert Path(record['monitor'])==base/'results/monitors'/(LABEL+'.jsonl')
                inputs.checked(record['monitor'],record['monitor_sha256'])
                inputs.checked(record['run'],record['run_sha256']);inputs.checked(record['process'],record['process_sha256'])
                request_id,queries=functional_inputs(base,proof,pair,inputs)
                run,process,monitor=process_review(base,session,pair_path,proof,record['role'],inputs)
                assert sha(pair_path)==run['pair_sha256'] and sha(pair['functional_proof'])==run['functional_proof_sha256']
                accounting=literal(snapshot(base,'h200_producer_timing_role.py',proof['numerical_files'],inputs),'ACCOUNTING_SOURCES')
                metrics=trial_metrics(run,pair,proof,request_id,queries,accounting)
                clocks=pinned_clock(snapshot(base,'shoreline_campaign.py',proof['numerical_files'],inputs),metrics['clock_windows'],monitor)
                rows.append(dict(arm=arm,condition=condition,role=run['role'],gpu_uuid=run['gpu_uuid'],source_identity=run['source_identity'],
                    run=str(record['run']),run_sha256=sha(record['run']),metrics=metrics,clock=clocks,runtime_budget=runtime_bound(process['elapsed_s'],run),
                    reference_signature=hashlib.sha256(json.dumps(dict(requests=[(r['prompt_token_ids'],r['expected_output_ids']) for r in proof['requests']],references=proof['references'],engine_settings=proof['engine_settings'],transport=proof['effective_native_transport']),sort_keys=True).encode()).hexdigest(),
                    hardware_signature={k:run['hardware'][k] for k in ('sm_count','l2_bytes','power_limit_w')}))
                if condition=='native':native.setdefault(arm,{})[run['role']]=run
            if condition=='native':paired(native[arm]['producer'],native[arm]['consumer'])
        except (AssertionError,KeyError,OSError,ValueError,TypeError) as error:errors.append(dict(arm=arm,condition=condition,error=repr(error),traceback=traceback.format_exc()))
    if keys!=planned:errors.append(dict(scope='missing or reordered pilot arms',expected=planned,observed=keys))
    if outcome['status']!='pilot_captured_pending_independent_review':errors.append(dict(scope='coordinator status',status=outcome['status']))
    complete=(outcome['status']=='pilot_captured_pending_independent_review' and keys==planned and not errors)
    if complete:
        try:
            assert len({r['source_identity'] for r in rows})==1
            assert len({r['reference_signature'] for r in rows})==1
            for uuid in {r['gpu_uuid'] for r in rows}:assert len({json.dumps(r['hardware_signature'],sort_keys=True) for r in rows if r['gpu_uuid']==uuid})==1
            assert len({r['gpu_uuid'] for r in rows if r['role']=='consumer'})==1
            assert len({r['gpu_uuid'] for r in rows if r['role']!='consumer'})==1
        except AssertionError as error:errors.append(dict(scope='same source/physical pair',error=repr(error)));complete=False
    phase_bounds={}
    for row in rows:
        key=row['arm']+'/'+row['condition'];phase_bounds[key]=max(phase_bounds.get(key,0),row['runtime_budget']['timeout_s'])
    inputs.unchanged()
    return dict(runtime_phase_timeout_s=phase_bounds,all_runtime_bounds_within_900s=complete and all(r['runtime_budget']['within_actor900second_watchdog'] for r in rows),status='pilot_artifact_checks_passed_runtime_only' if complete else 'pilot_incomplete_or_rejected',capture_complete_and_correct=complete,
        clock_envelopes_passed=complete and all(r['clock']['passed'] for r in rows),rows=rows,errors=errors,input_sha256=inputs.hashes,
        inputs_unchanged=True,reader_sha256=hashlib.sha256(SOURCE_AT_IMPORT).hexdigest(),
        actual_decoder_kernel_restriction_qualified=False,clean_timing_qualified=False,performance_qualified=False,
        serving_qualified=False,end_to_end_goodput=None,primary_J_per_token=None,pilot_samples_in_performance_estimator=0,
        scope='Read-only retained pilot artifacts and per-role clock envelopes; no terminal/archive/semantic admission or quantitative latency comparison. Raw documents/roles stay separate. Runtime budgets only; fresh3acquisitions/10timed and independent placement/source/clock/isolation/drift review remain required.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(review(args.root),indent=2))
