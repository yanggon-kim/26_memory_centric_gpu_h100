"""Read-only fixed-cohort eager host interval statistics, pending final admission.

Requires all3fresh acquisitions/10timed per document and bracket controls. Saved
snapshots supply the exact shared trial/process/clock/statistics implementation.
No pilot samples, GPU calls, original-run writes or end-to-end goodput estimate.
Terminal/archive/semantic assessment remains an explicit external requirement.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
import traceback

SOURCE_AT_IMPORT=Path(__file__).read_bytes()
SHARED='h200_review_eager_worker_host.py'
ENTRY='h200_eager_worker_host_role.py'
CONTROLLER='h200_consumer_post_prompt_quant.py'
import consumer_post_prompt_contract as scope_contract
import h200_consumer_post_prompt_review as scope_reader


def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def module(p):
    spec=importlib.util.spec_from_file_location('quant_review_'+sha(p),p)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def phases(question):
    assert question=='decoder_full_vs_restricted', 'Consumer-only scope cannot admit producer penalty'
    return [('full_before','green132','native'),('restricted','green112','native'),('full_after','green132','native')]


def analyze(rows,errors,question,stats,draws=10000):
    plan=phases(question)
    expected={(a,label,role) for a in range(3) for label,arm,condition in plan for role in (('producer','consumer') if condition=='native' else ('stock',))}
    keys=[(r['acquisition'],r['label'],r['role']) for r in rows]
    complete=len(keys)==len(expected) and set(keys)==expected and not errors
    source_ok=bool(rows) and len({r['source_identity'] for r in rows})==1 and len({r['reference_signature'] for r in rows})==1
    producer={r['gpu_uuid'] for r in rows if r['role']!='consumer'};consumer={r['gpu_uuid'] for r in rows if r['role']=='consumer'}
    pair_ok=len(producer)==len(consumer)==1 and producer.isdisjoint(consumer)
    identities=[tuple(r['process_identity']) for r in rows]
    processes_ok=bool(rows) and len(set(identities))==len(identities)
    hardware_ok=bool(rows) and all(len({json.dumps(r['hardware_signature'],sort_keys=True) for r in rows if r['gpu_uuid']==uuid})==1 for uuid in producer|consumer)
    clocks_ok=bool(consumer) and all(r['clock']['passed'] is True for r in rows if r['role']=='consumer');pooled={}
    joint_clocks_ok=bool(rows) and all(r['clock']['passed'] is True for r in rows)
    transfer_ok=bool(rows) and all(r.get('post_transfer_scope_passed') is True for r in rows)
    for row in rows:
        if row['role']!='consumer':continue
        clocks=row['clock'].get('clocks',{})
        if set(clocks)!={'sm_clock_mhz','memory_clock_mhz'}:clocks_ok=False;continue
        for key,value in clocks.items():
            lo,hi=value['minimum'],value['maximum']
            if not all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in (lo,hi)):clocks_ok=False;continue
            pooled.setdefault(row['gpu_uuid'],{}).setdefault(key,[]).extend((lo,hi))
    ratios={u:{k:max(values)/min(values) for k,values in metrics.items()} for u,metrics in pooled.items()}
    clocks_ok=clocks_ok and set(pooled)==consumer and all(set(v)=={'sm_clock_mhz','memory_clock_mhz'} and all(r<=1.05 for r in v.values()) for v in ratios.values())
    nonoverlap_ok=bool(rows)
    for uuid in producer|consumer:
        ordered=sorted((r for r in rows if r['gpu_uuid']==uuid),key=lambda r:(r['acquisition'],[p[0] for p in plan].index(r['label'])))
        nonoverlap_ok=nonoverlap_ok and all(type(r['phase_start_unix_ns']) is int and type(r['phase_end_unix_ns']) is int and 0<r['phase_start_unix_ns']<=r['phase_end_unix_ns'] for r in ordered)
        nonoverlap_ok=nonoverlap_ok and all(a['phase_end_unix_ns']<=b['phase_start_unix_ns'] for a,b in zip(ordered,ordered[1:]))
    lookup={(r['acquisition'],r['label'],r['role']):r for r in rows}
    labels=('full_before','restricted','full_after') if question=='decoder_full_vs_restricted' else ('stock_before','native','stock_after')
    role='consumer' if question=='decoder_full_vs_restricted' else 'producer'
    before_role='consumer' if role=='consumer' else 'stock'
    per_document={};counts_ok=True;drift_ok=True
    for document in ('0','1'):
        cohorts={label:[] for label in labels};drifts={};controls=[]
        for acquisition in range(3):
            for label in labels:
                active=role if label==labels[1] else before_role
                row=lookup.get((acquisition,label,active));values=[]
                if row:
                    metrics=row['metrics']['by_document'][document]
                    if role=='consumer':
                        calls=metrics['post_prompt_decode_calls_host_ms']
                        counts_ok=counts_ok and len(calls)==10 and all(len(v)==62 for v in calls)
                        values=[statistics.mean(v) for v in calls if len(v)==62]
                    else:values=metrics['prefill_first_call_host_ms']
                counts_ok=counts_ok and len(values)==10 and all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in values)
                cohorts[label].append(values)
            before,after=cohorts[labels[0]][-1],cohorts[labels[2]][-1]
            if before and after:
                medians=[statistics.median(before),statistics.median(after)];drifts[str(acquisition)]=max(medians)/min(medians);controls.extend(medians)
        pooled_drift=max(controls)/min(controls) if len(controls)==6 else None
        this_drift=len(drifts)==3 and all(v<=1.05 for v in drifts.values()) and pooled_drift is not None and pooled_drift<=1.05
        drift_ok=drift_ok and this_drift
        per_document[document]=dict(raw_primary_request_values_ms=cohorts,bracket_drift_by_acquisition=drifts,pooled_full_control_drift=pooled_drift,
            unadmitted_ratio=None,unadmitted_reference_ms=None,unadmitted_candidate_ms=None)
    observed=complete and source_ok and pair_ok and processes_ok and hardware_ok and nonoverlap_ok and clocks_ok and transfer_ok and counts_ok and drift_ok
    if observed:
        for value in per_document.values():
            cohorts=value['raw_primary_request_values_ms'];numerator=cohorts[labels[1]];denominator=cohorts[labels[0]]
            value.update(unadmitted_ratio=stats.paired_ratio(numerator,denominator,draws=draws),
                unadmitted_reference_ms=stats.hierarchical_interval(denominator,draws=draws),
                unadmitted_candidate_ms=stats.hierarchical_interval(numerator,draws=draws))
    return dict(status='source_clock_trial_statistics_observed_final_admission_pending' if observed else 'fixed_cohort_incomplete_or_rejected',
        source_clock_trial_structure_passed=observed,complete=complete,source_gate=source_ok,same_physical_pair_gate=pair_ok,
        independent_process_gate=processes_ok,hardware_gate=hardware_ok,nonoverlapping_role_windows_gate=nonoverlap_ok,clock_gate=clocks_ok,consumer_clock_gate=clocks_ok,post_transfer_isolation_gate=transfer_ok,
        original_joint_clock_gate=joint_clocks_ok,original_joint_rejection_changed=False,counts_gate=counts_ok,drift_gate=drift_ok,
        pooled_clock_ratios_by_UUID=ratios,by_document=per_document,rows=rows,errors=errors,
        performance_qualified=False,clean_timing_qualified=False,actual_decoder_kernel_restriction_qualified=False,
        serving_qualified=False,end_to_end_goodput=None,decoder_GPU_event_ms=None,primary_J_per_token=None,pilot_samples_in_estimator=0,
        primary_metric='Mean of62post-handoff host calls per request' if role=='consumer' else 'Prefill-and-first-token host call',
        primary_denominator='Same-acquisition full-before/stock-before; after-control is an independent<=5percent within/across-acquisition drift guard',
        inference_scope='Consumer-only post-transfer host intervals. Producer clock failures remain recorded; no joint producer/TTFT admission. Hierarchical resampling uses3acquisitions then10requests;62calls and2documents are not independent acquisition samples.',
        missing_final_admission=['Verified terminal parent accounting','Strict complete archive checksum/source declaration review','Independent actual decoder/kernel-context/semantic and instrumentation assessment'],
        scope='Statistics remain unadmitted until terminal/archive/semantic assessment. No optimized-path, GPU-event, serving/SLO/capacity, physical-traffic, all-board energy or area conclusion.')


def review(root,draws=10000):
    root=Path(root).resolve();outcome=load(root/'results/worker_outcome.json');manifest=load(root/'case_manifest.json');admission=load(root/'environment/admission.json')
    assert outcome['mode']==manifest['mode']=='comparison' and outcome['pilot_samples_in_performance_estimator']==0
    assert admission['pilot_samples_in_performance_estimator']==0
    assert outcome['captures'],'no completed phase records to review'
    first=outcome['captures'][0]['records'][0];base=Path(first['base']);pair_path=base.parent/'pair.json';pair=load(pair_path)
    proof=load(pair['functional_proof']);files=proof['numerical_files']
    shared_path=base/'environment/source_snapshots'/(files['scripts/'+SHARED]+'.py');assert sha(shared_path)==files['scripts/'+SHARED]
    assert scope_reader.sha(scope_reader.__file__)==files['scripts/h200_consumer_post_prompt_review.py']
    assert sha(scope_contract.__file__)==files['scripts/consumer_post_prompt_contract.py']
    shared=scope_reader.build(shared_path);inputs=shared.Inputs()
    for path in (root/'results/worker_outcome.json',root/'case_manifest.json',root/'environment/admission.json'):inputs.checked(path)
    assert hashlib.sha256(SOURCE_AT_IMPORT).hexdigest()==files['scripts/h200_consumer_post_prompt_quant_review.py'], 'quantitative reader not registered'
    assert files==admission['source']['numerical_files'] and proof['numerical_identity']==admission['source']['numerical_identity']
    inputs.checked(root/'environment/controller_source.py',files['scripts/'+CONTROLLER])
    assert len(manifest['cases'])==9
    stats_path=shared.snapshot(base,'shoreline_statistics.py',files,inputs);stats=module(stats_path)
    rows=[];errors=[];seen=[];scope_phases=[]
    plan=phases(outcome['question'])
    for capture in outcome['captures']:
        a,label,arm,condition=capture['acquisition'],capture['label'],capture['arm'],capture['condition']
        try:
            assert type(a) is int and a in range(3)
            i=[p[0] for p in plan].index(label);assert (label,arm,condition)==plan[i]
            key=(a,label);assert key not in seen;seen.append(key)
            phase=root/f'a{a}'/f'p{i}_{label}_{arm}';assert Path(capture['phase'])==phase
            case=manifest['cases'][3*a+i]
            assert (case['acquisition'],case['phase_index'],case['label'],case['arm'],case['condition'],case['status'])==(a,i,label,arm,condition,'closed_lifecycles_pending_independent_review')
            expected={'producer','consumer'} if condition=='native' else {'stock'}
            records=capture['records'];assert {r['role'] for r in records}==expected and len(records)==len(expected)
            native={};phase_rows={}
            for record in records:
                role=record['role'];base=phase/condition/role;assert Path(record['base'])==base
                assert Path(record['run'])==base/'runs/timing/run.json' and Path(record['process'])==base/'results/processes/matched_eager_worker_host.json'
                assert Path(record['monitor'])==base/'results/monitors/matched_eager_worker_host.jsonl'
                for name in ('run','process','monitor'):inputs.checked(record[name],record[name+'_sha256'])
                session=inputs.read(base/'session.json');pair_path=base.parent/'pair.json';pair=inputs.read(pair_path)
                proof=inputs.read(pair['functional_proof'],pair['functional_proof_sha256'])
                assert files==proof['numerical_files'] and proof['numerical_identity']==admission['source']['numerical_identity']
                assert sha(pair['functional_proof'])==admission['proof_sha256'][arm]
                assert pair['mode']=='comparison' and pair['acquisition']==a and pair['consumer_control']==arm
                assert session['allocated_GPU_UUIDs']==proof['allocated_GPU_UUIDs']
                assert pair['job_id']==admission['allocation']['job_id'] and pair['hostname']==admission['allocation']['hostname']
                assert pair['deadline_unix_s']<=admission['allocation']['effective_launch_cutoff_unix_s']
                request_id,queries=shared.functional_inputs(base,proof,pair,inputs)
                run,process,monitor=shared.process_review(base,session,pair_path,proof,role,inputs)
                assert sha(pair_path)==run['pair_sha256'] and sha(pair['functional_proof'])==run['functional_proof_sha256']
                accounting=shared.literal(shared.snapshot(base,'h200_producer_timing_role.py',files,inputs),'ACCOUNTING_SOURCES')
                metrics=shared.trial_metrics(run,pair,proof,request_id,queries,accounting)
                clocks=shared.pinned_clock(shared.snapshot(base,'shoreline_campaign.py',files,inputs),metrics['clock_windows'],monitor)
                ready=inputs.read(process['monitor']['completion_boundary']['ready'])
                signature=hashlib.sha256(json.dumps(dict(requests=[(r['prompt_token_ids'],r['expected_output_ids']) for r in proof['requests']],references=proof['references'],engine_settings=proof['engine_settings'],transport=proof['effective_native_transport']),sort_keys=True).encode()).hexdigest()
                rows.append(dict(acquisition=a,label=label,arm=arm,condition=condition,role=role,gpu_uuid=run['gpu_uuid'],source_identity=run['source_identity'],reference_signature=signature,
                    process_identity=[ready['actor_pid'],ready['actor_start_ticks']],phase_start_unix_ns=run['trials'][0]['calibration']['submit_unix_ns'],phase_end_unix_ns=run['cleanup_completed_unix_ns'],metrics=metrics,clock=clocks,run=record['run'],run_sha256=record['run_sha256'],
                    hardware_signature={k:run['hardware'][k] for k in ('sm_count','l2_bytes','power_limit_w')}))
                native[role]=run;phase_rows[role]=rows[-1]
            if condition=='native':
                shared.paired(native['producer'],native['consumer'])
                scope_phases.append(scope_contract.phase_gate(phase_rows['producer'],phase_rows['consumer'],native['producer'],native['consumer'],'comparison'))
                for row in phase_rows.values():row['post_transfer_scope_passed']=True
        except (AssertionError,KeyError,OSError,ValueError,TypeError) as error:errors.append(dict(acquisition=a,label=label,error=repr(error),traceback=traceback.format_exc()))
    expected_order=[(a,label) for a in range(3) for label,arm,condition in plan]
    if seen!=expected_order:errors.append(dict(scope='missing/reordered phases',expected=expected_order,observed=seen))
    if outcome['status']!='fixed3x10_captured_pending_independent_review':errors.append(dict(scope='coordinator status',status=outcome['status']))
    try:
        scope_contract.prospective_epoch_gate(admission['consumer_scope'],files,scope_phases,'comparison')
    except (AssertionError,KeyError,ValueError,TypeError) as error:
        errors.append(dict(scope='prospective_consumer_component_epoch',error=repr(error)))
    result=analyze(rows,errors,outcome['question'],stats,draws)
    result.update(protocol=scope_contract.PROTOCOL,consumer_scope_phases=scope_phases,
        producer_penalty_qualified=False,original_joint_rejection_changed=False)
    inputs.unchanged();result.update(input_sha256=inputs.hashes,inputs_unchanged=True,reader_sha256=hashlib.sha256(SOURCE_AT_IMPORT).hexdigest(),analysis_runtime=dict(python=sys.version,numpy=getattr(sys.modules.get('numpy'),'__version__',None)))
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(review(args.root),indent=2))
