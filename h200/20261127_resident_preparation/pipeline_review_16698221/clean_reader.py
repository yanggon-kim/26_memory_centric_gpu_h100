"""Terminal-only independent reader for the separate R36 clean comparison."""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
NUM = '14424e93249c66c64d581a01df9a46548ca77123de4b6c2ef957e7ddb6384023'


def load(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean_command(process, session, root, label, treatment):
    expected = [session['python'], str(Path(session['frozen_source_root'])/'scripts/shoreline_competition_v3.py'),
                '--gpu-uuid',session['gpu_uuid'],'--output',str(root/'runs'/label),
                '--decoder-sms','80','--config',str(root/'configs'/('qwen32b_eager_b1_c'+root.name[1:]+'_t10_memory_settle_v3.json')),
                '--treatment',treatment,'--generated-tokens','64']
    assert process['command'] == expected, 'clean command differs or has profiler/instrumentation flags'


def pairs(rows):
    keys = [(r['acquisition'], r['treatment']) for r in rows]
    assert len(keys) == len(set(keys))
    assert set(keys) <= {(a, t) for a in range(3) for t in ('idle', 'memory100','arithmetic50')}
    return set(keys) == {(a, t) for a in range(3) for t in ('idle', 'memory100','arithmetic50')}


def summarize(rows):
    assert pairs(rows) and all(len(r['step_ms'])==10 for r in rows)
    values={(r['acquisition'],r['treatment']):statistics.mean(r['step_ms']) for r in rows}
    result={}
    for treatment in ('memory100','arithmetic50'):
        ratios=[values[a,treatment]/values[a,'idle'] for a in range(3)]
        logs=[math.log(value) for value in ratios]
        center=statistics.mean(logs);margin=4.302652729911275*statistics.stdev(logs)/math.sqrt(3)
        result[treatment]=dict(acquisition_mean_ms=[dict(acquisition=a,idle=values[a,'idle'],treatment=values[a,treatment],ratio=ratios[a]) for a in range(3)],
            geometric_mean_latency_ratio=math.exp(center),paired_log_t_95CI=[math.exp(center-margin),math.exp(center+margin)],
            independent_acquisitions=3,timed_trials_per_arm_per_acquisition=10,
            uncertainty_scope='Student t interval on three paired log acquisition-mean ratios,df2; timed trials are not independent acquisitions.')
    return result


def helper():
    path = HERE/'pilot_prefill_reader.py'
    spec = importlib.util.spec_from_file_location('R36_terminal_reader', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def verify(root):
    # This must precede every read of active measurement/archive inputs.
    reader = helper()
    accounting = subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','16698221','-o','JobIDRaw,State,ExitCode'], text=True)
    terminal = reader.terminal_rows(accounting)
    root = root.resolve()
    assert root.name in ('c4096','c16384') and root.parent.name.endswith('_job16698221_paired_pipeline_competition')
    context=int(root.name[1:])
    archive, inputs = reader.sealed_snapshot(root.parent)
    declaration = load(HERE.parent/'dose50_prefill32k_preparation_16673999/candidate/results/activation.json')
    current = {str(p.relative_to(REPO)): sha(p) for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*')
               if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    reader.verify_declaration(declaration, current)
    session = load(root/'session.json')
    assert session['slurm_job_id'] == '16698221' and session['frozen_source_identity'] == NUM
    prior=root
    pilot = reader.verify(prior, 'competition')
    assert pilot['gpu_uuid'] == session['gpu_uuid'] and len(pilot['results']) == 3
    assert all(r['clock']['passed'] for r in pilot['results'])
    sys.path.insert(0, str(REPO/'scripts'))
    from h200_priority_campaign import valid_tokens, case_conditioning_verified, strict_reference_record
    from h200_review_native_model import verified_process
    from shoreline_campaign import clock_qualification
    anchor_path = prior/'runs/P2b_pilot_idle/run.json';anchor = load(anchor_path)
    expected = anchor['cases'][0]['trials'][0]['output_ids']
    reference=prior/'results/P2b_pilot_idle_hf.json'
    assert strict_reference_record(load(reference),sha(anchor_path))
    recorded = load(root/'results/clean_comparison.json'); rows = recorded['rows']
    complete = pairs(rows); reviewed = []
    for row in rows:
        label = f"P2b_clean_a{row['acquisition']}_{row['treatment']}"
        run = root/'runs'/label/'run.json'; data = load(run)
        assert str(run) == row['run'] and sha(run) == row['run_sha256']
        assert row['source_identity'] == NUM and row['gpu_uuid'] == session['gpu_uuid'] == data['hardware']['uuid']
        assert valid_tokens(data, expected) and case_conditioning_verified(data, True, 10)
        assert data['versions'] == anchor['versions']
        cfg = dict(data['config']); assert cfg['trials'] == 10; cfg['trials'] = 3
        assert cfg == anchor['config'], 'clean cohort differs from matched pilot beyond timed-trial count'
        case = data['cases'][0]
        assert (case['batch_size'],case['context_length'],case['generated_tokens']) == (1,context,64)
        assert len(case['trials']) == 10 and len(case['warmup_output_ids']) == 3
        allocation = load(run.parent/'disjoint_allocation.json')
        assert allocation['disjoint_api_resources'] is True
        assert allocation['decoder']['actual_sm_count'] == row['actual_decoder_sms'] == 80
        assert allocation['competitor']['actual_sm_count'] == row['actual_competitor_sms'] == 52
        assert len(allocation['observed_smids']) == 2
        assert [len(ids) for ids in allocation['observed_smids']] == [80,52]
        assert not set(allocation['observed_smids'][0]) & set(allocation['observed_smids'][1])
        trials = case['trials']; clock = clock_qualification(data, root/'results/monitors'/(label+'.jsonl'))
        assert clock == row['clock']
        provenance = verified_process(root,label,'shoreline_competition_v3.py',session)
        assert provenance['entry_sha256'] == sha(REPO/'scripts/shoreline_competition_v3.py')
        process = load(root/'results/processes'/(label+'.json'))
        clean_command(process,session,root,label,row['treatment'])
        expected_sources = {Path(name).name:digest for name,digest in declaration['numerical_files'].items()
                            if Path(name).parent == Path('scripts') and Path(name).suffix == '.py'}
        assert process['script_sha256'] == expected_sources
        assert process['actual_loaded_supervisor_source_sha256'] == declaration['numerical_files']['scripts/h200_session.py']
        for digest in expected_sources.values(): assert sha(root/'environment/source_snapshots'/(digest+'.py')) == digest
        lifecycle = [t['competition_lifecycle'] for t in trials]
        assert all(x['protocol']=='post_barrier_pre_timing_competitor_v3' and x['startup_inside_primary_window'] is False and x['drain_inside_primary_window'] is False for x in lifecycle)
        assert all(x['ready_unix_ns']<=t['wall_start_unix_ns']<t['wall_end_unix_ns']<=x['stop_requested_unix_ns'] for x,t in zip(lifecycle,trials))
        assert all(t['competition']['treatment']==row['treatment'] and t['competition']['errors']==[] and t['competition']['competitor_max_lifetime_s']==30 for t in trials)
        if row['treatment']!='idle': assert all(t['competition']['active_gpu_ms']>0 and t['competition']['host_enclosures_intersecting_primary']>0 for t in trials)
        step = [t['wall_ms']/t['decode_iterations'] for t in trials]
        events = [t['cuda_event_ms']/t['decode_iterations'] for t in trials]
        assert step == row['step_ms'] and events == row['gpu_event_step_ms']
        reviewed.append(dict(acquisition=row['acquisition'],treatment=row['treatment'],step_ms=step,gpu_event_step_ms=events,clock=clock,provenance=provenance))
    outcome = load(root/'results/worker_outcome.json')
    parent_root=root.parent.with_name(root.parent.name[:-len('_competition')])
    parent_outcome=load(parent_root/'results/worker_outcome.json')
    reader.thermal_parent(parent_outcome,'competition',session['gpu_uuid'])
    case_rows=load(root.parent/'results/contexts.json')
    matches=[r for r in case_rows if Path(r['root'])==root and r['context']==context]
    assert len(matches)==1
    qualified=complete and matches[0]['exit_code']==0 and outcome['status']=='contention_clean_3x3x10_complete_pending_external_review' and all(r['clock']['passed'] for r in reviewed)
    assert all(sha(path)==value for path,value in inputs.items()), 'sealed clean inputs changed'
    return dict(status='clean_comparison_independently_reproduced',job_id='16698221',context=context,terminal_parent=terminal,
                reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),numerical_identity=NUM,gpu_uuid=session['gpu_uuid'],
                complete_capture=complete,qualified_clean_timing_comparison=qualified,rows=reviewed,
                summary=summarize(reviewed) if qualified else None,matched_instrumented_pilot=pilot,
                archive=archive,input_sha256=inputs,original_inputs_unchanged=True,
                physical_HBM_bandwidth_GB_s=None,serving_goodput=None,primary_J_per_token=None,
                scope='Conditioned eager full64 decode timing at80SMs versus owned memory/arithmetic competitors on52SMs. Actual decoder/competitor GPU overlap proof is the separately identified same-source/UUID selected-ticks4–6 NSYS pilot. Clean-process host enclosures and positive competitor GPU events do not independently trace every clean tick. No optimized restriction, physical HBM dose, causal bandwidth, serving or architecture claim.')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); target=a.output.resolve();assert target.is_relative_to(HERE/'results')
    result=verify(a.root)
    with target.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print({k:result[k] for k in ('status','complete_capture','qualified_clean_timing_comparison')})
