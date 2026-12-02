"""Bounded pilot, then separately admitted3x10exact-window intrusion comparison.

No submission or source promotion. Run only on an allocated idle UUID using the
new frozen adapter. Full comparison additionally needs same-job pilot and an
independent actual event/kernel-stream coverage certificate. No invented proof.
"""
import argparse
import json
from pathlib import Path
import sys
import time
PREP=Path(__file__).resolve().parent
sys.path.append(str(PREP.parent/'longoutput_first_preparation_20261130'))
from common import REPO,prepare,finish
from h200_priority_campaign import config,load,write,sha,publish,limitation,strict_reference_record
from analyze_windows import read_capture,analyze,CONDITIONS
from window_budget import case_bound
from h200_review_native_model import verified_process
SOURCE_AT_IMPORT=Path(__file__).read_bytes()


def pilot_inputs(path,worker,context):
    path=Path(path).resolve();outcome=load(path/'results/worker_outcome.json');session=load(path/'session.json')
    assert outcome['status']=='pilot_captured_source_output_clocks_passed' and outcome['context']==context
    assert outcome['thermal_qualification']['passed'] is True
    assert session['slurm_job_id']==worker.settings['slurm_job_id']
    assert session['gpu_uuid']==worker.uuid and session['frozen_source_identity']==worker.settings['frozen_source_identity']
    receipts=list((path/'results').glob('archive_transfer_*.json'));assert len(receipts)==1
    assert load(receipts[0])['status']=='archive_transfer_verified'
    reference=outcome['reference']
    assert len(outcome['pilot_rows'])==4 and {r['condition'] for r in outcome['pilot_rows']}==set(CONDITIONS)
    assert sha(reference['run'])==reference['run_sha256'] and sha(reference['HF'])==reference['HF_sha256']
    assert strict_reference_record(load(reference['HF']),reference['run_sha256'])
    reference_data=load(reference['run'])
    assert reference_data['hardware']['uuid']==load(reference['HF'])['gpu_uuid']==session['gpu_uuid']
    assert reference_data['cases'][0]['context_length']==context
    verified_process(path,Path(reference['run']).parent.name,'shoreline_restricted_decode.py',session)
    verified_process(path,'exact_window_reference_hf','hf_full_reference.py',session)
    expected=reference_data['cases'][0]['trials'][0]['output_ids']
    rows=[]
    for condition in CONDITIONS:
        saved=next(r for r in outcome['pilot_rows'] if r['condition']==condition)
        assert sha(saved['run'])==saved['run_sha256']
        row=read_capture(path,Path(saved['run']).parent.name,condition,0,expected,session,trials=3)
        assert row['signature']['context']==context
        assert row['whole_clock']['passed'] and all(q['passed'] for q in row['window_clocks'].values())
        rows.append(row)
    assert len({json.dumps(r['signature'],sort_keys=True) for r in rows})==1
    return outcome,expected,rows[0]['signature']


def pilot_admission(path,worker,context,coverage_path):
    path=Path(path).resolve()
    outcome,expected,signature=pilot_inputs(path,worker,context)
    session=load(path/'session.json')
    coverage=load(coverage_path)
    coverage_root=Path(coverage_path).resolve().parents[1]
    receipts=list((coverage_root/'results').glob('archive_transfer_*.json'));assert len(receipts)==1
    assert load(receipts[0])['status']=='archive_transfer_verified','coverage case must finish sealing before comparison'
    assert coverage['status']=='three_window_event_stream_coverage_verified'
    assert load(coverage_root/'results/worker_outcome.json')['thermal_qualification']['passed'] is True
    assert coverage['actual_supervised_GPU_capture_verified'] is True and coverage['inputs_unchanged'] is True
    assert coverage['job_id']==session['slurm_job_id'] and coverage['gpu_uuid']==worker.uuid
    assert coverage['source_identity']==session['frozen_source_identity'] and coverage['context']==context
    assert set(coverage['routes'])=={'control','wall_control','event_treatment'}
    assert coverage['pilot_root']==str(path) and coverage['pilot_outcome_sha256']==sha(path/'results/worker_outcome.json')
    assert coverage['signature']==signature
    for source,digest in coverage['input_sha256'].items():assert sha(source)==digest
    return outcome,expected,signature


def main(args):
    worker,cutoff=prepare(args.root,args.session,1800 if args.mode=='pilot' else 3600,
        '# Exact-window instrumentation comparison\n\nFullGPU optimized BF16 B1,64outputs,memory_settle_v3. Pilot3warm/3timed is separate from3independent10timed acquisitions. Local wall control omits selected CUDA-event records; ordinary event controls bound endpoint/ledger effects. Original source/output/ownership/clock gates remain. No bandwidth,serving or energy acceptance from this controller alone.\n')
    root=worker.root;result=dict(status='initializing',mode=args.mode,context=args.context,comparison_qualified=False,
        clean_bandwidth_GB_s=None,primary_J_per_token=None,reference=None,pilot_rows=[],rows=[])
    expected=None;anchor=None
    def produce(condition,acquisition,trials):
        label=f'window_c{args.context}_a{acquisition}_{condition}_t{trials}'
        cfg=load(config(root,'graph',args.context,trials,1))
        cfg['decode_conditioning']=dict(protocol='memory_settle_v3',seconds=1.,buffer_bytes=268435456,scope='conditioned_decode_only')
        path=root/'configs'/(label+'.json');write(path,cfg);out=root/'runs'/label
        command=[worker.py,worker.script/'shoreline_decode.py','--config',path,'--gpu-uuid',worker.uuid,
            '--output',out,'--mode','timing','--generated-tokens','64','--ordinary-control']
        if condition in ('wall_control','event_treatment'):command.append('--window-endpoints')
        if condition=='wall_control':command.append('--window-wall-control')
        proc=worker.execute(label,command,timeout=900)
        assert proc['status']=='complete' and not proc['monitor']['failure']
        row=read_capture(root,label,condition,acquisition,expected,worker.settings,trials=trials)
        assert anchor is None or row['signature']==anchor
        row['producer_elapsed_s']=proc['elapsed_s']
        row['clock_passed']=row['whole_clock']['passed'] and all(q['passed'] for q in row['window_clocks'].values())
        write(root/'results'/(label+'.json'),row)
        return row
    try:
        for name in ('shoreline_decode.py','shoreline_exact_window.py','controlled_vllm_experiments.py',
                     'h200_session.py','shoreline_campaign.py','shoreline_statistics.py','h200_review_native_model.py'):
            assert sha(REPO/'scripts'/name)==sha(worker.script/name)
        sources=root/'environment/window_controller_sources';sources.mkdir()
        for path in PREP.glob('*.py'):(sources/path.name).write_bytes(path.read_bytes())
        if args.mode=='comparison':
            assert args.pilot_root is not None and args.coverage_review is not None,'same-job pilot and actual coverage review required'
            prior,expected,anchor=pilot_admission(args.pilot_root,worker,args.context,args.coverage_review)
            result['reference']=prior['reference'];pilots=prior['pilot_rows']
            write(root/'environment/coverage_admission.json',dict(path=str(args.coverage_review),sha256=sha(args.coverage_review),
                pilot_root=str(args.pilot_root),pilot_outcome_sha256=sha(args.pilot_root/'results/worker_outcome.json')))
            bounds={r['condition']:case_bound(r['producer_elapsed_s'],load(r['run']))['estimated_process_s'] for r in pilots}
            required=3*sum(bounds.values())+180
            write(root/'results/cohort_budget.json',dict(required_s=required,available_s=cutoff-time.time(),phase_bounds=bounds,admitted=required<=cutoff-time.time(),counters_included=False))
            assert required<=cutoff-time.time(),'complete3acquisition control matrix does not fit'
            for acquisition in range(3):
                assert (3-acquisition)*sum(bounds.values())+120<=cutoff-time.time(),'remaining complete matrix no longer fits'
                for condition in CONDITIONS:
                    row=produce(condition,acquisition,10);result['rows'].append(row)
                    write(root/'results/acquisitions.json',result['rows'])
                    publish(root,f'H200 exact windows: persist acquisition{acquisition} {condition} with original clocks and full outputs')
                    assert row['clock_passed'],'original clock gate failed; no favorable-clock retry'
                observed={c:max(r['producer_elapsed_s'] for r in result['rows'] if r['condition']==c) for c in CONDITIONS}
                bounds={c:observed[c]*1.25+30 for c in CONDITIONS}
            analysis=analyze(result['rows']);write(root/'results/intrusion_analysis.json',analysis)
            result.update(status=analysis['status'],complete_control_matrix=analysis['complete_control_matrix'],
                candidate_intrusion_gate_passed=analysis['candidate_local_and_whole_intrusion_gate_passed'])
            if not result['candidate_intrusion_gate_passed']:
                limitation(root,'window_intrusion_rejected','Predeclared local/whole intrusion or drift gates did not all pass',
                    'results/intrusion_analysis.json','Three independent acquisitions, all4routes and10timed trials, same-source full outputs and original clock gates',
                    'Retain rejection; inspect actual cause before one bounded identified repair; no bandwidth promotion')
        else:
            proof=worker.case('graph',1.,0,pilot=True,stock=True,suffix='_exact_window_reference',context=args.context,conditioned=True)
            assert proof['qualified'] and worker.reference(proof['run'],'exact_window_reference')
            hf=root/'results/exact_window_reference_hf.json';source=load(proof['run'])
            expected=source['cases'][0]['trials'][0]['output_ids']
            result['reference']=dict(run=proof['run'],run_sha256=sha(proof['run']),HF=str(hf),HF_sha256=sha(hf),
                graph_placement_proof=proof,scope='Full64strict source/output/physicalUUID prerequisites only; selected-event stream coverage remains separate.')
            for condition in CONDITIONS:
                assert cutoff-time.time()>=1020,'remaining pilot case and publication bound do not fit'
                row=produce(condition,0,3)
                if anchor is None:anchor=row['signature']
                result['pilot_rows'].append(row);write(root/'results/pilot_rows.json',result['pilot_rows'])
                publish(root,f'H200 exact windows: publish bounded {condition}3warm3pilot; no quantitative comparison')
                assert row['clock_passed'],'original pilot clock gate failed; no expansion/retry'
            result['status']='pilot_captured_source_output_clocks_passed'
            result['required_next']='Independent actual three-window event/kernel stream coverage on this same source/job/UUID before3x10comparison; matched physical counts remain separate.'
    except BaseException as error:
        result.update(status='failed_or_partial',error=repr(error))
        limitation(root,'exact_window_controller',repr(error),'results/worker_outcome.json; logs; results/processes',
            'Canonical frozen producers, strict full64HF, exact flags/geometry/outputs/source and original owned-process/clock rules',
            'Preserve partials; inspect first failing gate before bounded repair. No automatic clock retry or bandwidth/energy acceptance')
        raise
    finally:
        write(root/'results/worker_outcome.json',result)
        with (root/'analysis/report.md').open('a') as stream:stream.write('\nActual disposition: '+result['status']+'. Physical bandwidth and primary energy remainNA.\n')
        finish(root,'H200 exact windows: publish bounded pilot/comparison outcome before sealing')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--context',type=int,choices=(4096,16384,32704),default=4096)
    parser.add_argument('--mode',choices=('pilot','comparison'),default='pilot')
    parser.add_argument('--pilot-root',type=Path);parser.add_argument('--coverage-review',type=Path)
    main(parser.parse_args())
