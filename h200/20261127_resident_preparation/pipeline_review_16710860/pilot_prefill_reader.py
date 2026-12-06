"""Terminal-only independent R37 review; original run roots are read only."""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
PREP = HERE.parent / 'selected_prefill16k_preparation_16698221/candidate'
JOB = '16710860'
NUM = 'f3cbd90fd542c3af0455601d33382a2045f5d0236fde3e18d8c2bf7e396aa6ad'
TERMINAL = {'COMPLETED', 'FAILED', 'PREEMPTED', 'CANCELLED', 'TIMEOUT',
            'OUT_OF_MEMORY', 'NODE_FAIL', 'BOOT_FAIL', 'DEADLINE', 'REVOKED'}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''): value.update(block)
    return value.hexdigest()


def load(path): return json.loads(Path(path).read_text())


def terminal_rows(raw):
    rows = [line.split('|') for line in raw.splitlines() if line.split('|')[0] == JOB]
    assert len(rows) == 1 and rows[0][1].split()[0].rstrip('+') in TERMINAL
    return rows[0]


def verify_declaration(declaration, actual):
    files = declaration['numerical_files']
    assert declaration['numerical_identity'] == NUM
    assert hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() == NUM
    assert actual == files, 'current reviewer numerical epoch differs from declared323-file source'
    return files


def snapshot(root):
    return {str(p.resolve()): digest(p) for p in root.rglob('*')
            if p.is_file() and not p.is_symlink()}


def sealed_snapshot(root):
    helper_path = HERE.parent / 'allocation_closeout_16473859/review.py'
    spec = importlib.util.spec_from_file_location('archive_reader_R29', helper_path)
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    proof = helper.verify_archive(root)
    inputs = snapshot(root)
    receipt = load(REPO / proof['receipt']); manifest = load(receipt['source_manifest'])
    for row in manifest['files']:
        assert inputs[str((root/row['path']).resolve())] == row['sha256']
    return proof, inputs


def prerequisite(base, label, source, session):
    from h200_priority_campaign import strict_reference_record
    from h200_review_native_model import verified_process
    path = base / 'results' / (label + '_hf.json')
    assert strict_reference_record(load(path), digest(source))
    return dict(reference=str(path), sha256=digest(path),
                provenance=verified_process(base, label + '_hf', 'hf_full_reference.py', session))


def thermal_parent(outcome, kind, uuid):
    children = [row for row in outcome['children'] if row['kind'] == kind]
    assert len(children) == 1 and children[0]['exit_code'] == 0
    rows = [row for row in outcome['thermal_qualification'] if row['gpu_uuid'] == uuid]
    assert len(rows) == 1 and rows[0]['passed'] is True and rows[0]['blocked'] is None
    assert outcome['safe_to_archive'] is True
    return rows[0]



def complete_pairs(records):
    keys=[(r['acquisition'],r['condition']) for r in records]
    assert len(keys)==len(set(keys))
    assert set(keys)<={(a,c) for a in range(3) for c in ('whole','chunk256')}
    return set(keys)=={(a,c) for a in range(3) for c in ('whole','chunk256')}


def selected_command_gate(row, process, condition):
    assert row['capture_history_protocol']=='resident_prefill_selected_v1'
    assert row['selected_condition_only'] is True
    command=process['command']
    assert command.count('--selected-condition-only')==1
    assert command.count('--external-profiler')==1 and '--full-conditions' not in command
    assert command.count('--profile-condition')==1
    assert command[command.index('--profile-condition')+1]==condition


def review_prefill(root,session,context):
    from h200_priority_campaign import valid_tokens
    from h200_prefill_replay_review import qualify
    from h200_review_functional_pilots import prefix_coverage
    from h200_review_native_model import verified_process
    from h200_ncu_read import parse_csv
    prefix='P4a_prefill_c'+str(context)
    first=root/'runs'/(prefix+'_smoke')/'run.json';anchor=load(first)
    assert valid_tokens(anchor) and anchor['hardware']['uuid']==session['gpu_uuid']
    assert anchor['config']['precision']=='BF16' and anchor['config']['seed']==20261013
    assert anchor['config']['model_revision']=='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
    case=anchor['cases'][0];assert (case['batch_size'],case['context_length'],case['generated_tokens'])==(1,context,64)
    reference=prerequisite(root,prefix+'_smoke',first,session)
    verified_process(root,prefix+'_smoke','h200_prefill_resident.py',session)
    smoke=load(first.parent/'prefill_resident.json');assert smoke['status']=='complete' and set(smoke['conditions'])=={'whole','chunk256'}
    for arm in smoke['conditions'].values():
        assert arm['status']=='complete' and len(arm['warmups'])==len(arm['trials'])==3
        for trial in arm['warmups']+arm['trials']:
            prefix_coverage(trial['prefill_and_first_token'],context)
            assert trial['output_ids']==case['trials'][0]['output_ids'] and trial['decode_iterations']==63 and trial['prefill_barrier']['passed']
    recorded=load(root/'results/prefill_traffic.json');rows=recorded['records'];assert rows
    complete=complete_pairs(rows);results=[]
    for row in rows:
        assert row['status']=='physical_capture_passed_pending_external_review'
        assert row['source_identity']==NUM and row['gpu_uuid']==session['gpu_uuid']
        acquisition,condition=row['acquisition'],row['condition'];label=prefix+'_a'+str(acquisition)+'_'+condition
        output=root/'runs'/label;report=Path(row['report'])
        assert report.parent==root/'profiles' and digest(report)==row['report_sha256']
        values=parse_csv((root/'logs'/(label+'_import.log')).read_text(),include_l2=True)
        assert values==row['ranges'] and len(values)==1
        for metrics in values.values():assert metrics['dram__bytes_read.sum']>0 and metrics['dram__bytes_write.sum']>=0 and metrics['lts__t_bytes.sum']>0 and metrics['gpu__time_duration.sum']>0
        replay=qualify(output,anchor,condition,session['gpu_uuid'])
        assert replay==row['replays'] and replay['passed']
        provenance=verified_process(root,label,'h200_prefill_replay.py',session)
        process=load(root/'results/processes'/(label+'.json'))
        selected_command_gate(row,process,condition)
        assert process['script_sha256']['h200_prefill_replay.py']==digest(REPO/'scripts/h200_prefill_replay.py')
        samples=[json.loads(line) for line in (root/'results/monitors'/(label+'.jsonl')).read_text().splitlines()]
        raw_clocks={key:dict(minimum=min(s[key] for s in samples),maximum=max(s[key] for s in samples)) for key in ('sm_clock_mhz','memory_clock_mhz')}
        for proof in replay['passes']:
            native=load(proof['native']);assert native['versions']==anchor['versions']
        results.append(dict(acquisition=acquisition,condition=condition,ranges=values,replays=replay,provenance=provenance,raw_process_clocks=raw_clocks,ordinary_latency=None,bandwidth_GB_s=None,primary_J_per_token=None))
    assert recorded['physical_comparison_complete']==complete
    return results,reference,complete,('Physical selected complete context-specific input prefill plus first-token DRAM/L2 totals only. Three independent acquisitions per arm required for complete capture. No clean latency, ordinary TTFT/SLO, causal bandwidth ratio, sustainable goodput or primary energy qualification; process clocks retained without filtering.')


def verify(root, kind):
    raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j', JOB,
                                   '-o', 'JobIDRaw,State,ExitCode'], text=True)
    parent = terminal_rows(raw)
    root = root.resolve()
    assert root.is_relative_to(REPO/'h200') and root.name.startswith('c')
    context=int(root.name[1:])
    assert context in ((16384,) if kind=='competition' else (32704,))
    pipeline=root.parent
    assert '_job'+JOB+'_' in pipeline.name and pipeline.name.endswith('_paired_pipeline_'+kind)
    declaration = load(PREP/'results/activation.json')
    assert len(declaration['orchestration_files'])==12
    actual = {str(p.relative_to(REPO)): digest(p) for folder in ('scripts','configs','patches')
              for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
              and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    verify_declaration(declaration, actual)
    for name, expected in declaration['orchestration_files'].items():
        assert digest(PREP/name) == expected
    archive, inputs = sealed_snapshot(pipeline)
    session = load(root/'session.json')
    assert session['slurm_job_id'] == JOB and session['frozen_source_identity'] == NUM
    parent_root = pipeline.with_name(pipeline.name[:-len('_'+kind)])
    parent_archive, parent_inputs = sealed_snapshot(parent_root)
    inputs.update(parent_inputs)
    thermal = thermal_parent(load(parent_root/'results/worker_outcome.json'), kind, session['gpu_uuid'])
    thermal_dir=parent_root/'environment'/('thermal_'+kind)
    initial=load(thermal_dir/'initial.json');assert not initial['thermal_active']
    samples=[json.loads(line) for line in (thermal_dir/'samples.jsonl').read_text().splitlines()]
    assert samples and all(not sample['thermal_active'] and sample['gpu_uuid']==session['gpu_uuid'] for sample in samples)
    assert not (thermal_dir/'blocked.json').exists()
    sys.path.insert(0, str(REPO/'scripts'))
    sys.path.insert(0, str(PREP))
    from h200_priority_campaign import valid_tokens, case_conditioning_verified
    from h200_review_native_model import verified_process
    if kind == 'prefill_traffic':
        results,reference,qualified,scope = review_prefill(root,session,context)
    else:
        from shoreline_timeline import read, competition_gate
        from shoreline_campaign import clock_qualification
        recorded = load(root/'results/contention_pilot.json')
        rows = recorded['rows']; assert rows
        native_record=load(root/'runs/native_split80/thread_binding_probe.json')
        assert native_record['status']=='initialized_worker_native_thread_probe_passed' and native_record['source_identity']==NUM
        initialized=[r for r in native_record['rows'] if r['binding']=='initialized_worker']
        assert len(initialized)==2 and {r['role'] for r in initialized}=={'decoder','competitor'}
        for native_row in initialized:
            assert native_row['status']=='passed' and not native_row['thread_alive_after_join']
            assert len(native_row['iterations'])==3 and native_row['error'] is None
            assert all(v['actual_sm_count']==native_row['allocation']['actual_sm_count'] and len(v['observed_smids'])==v['actual_sm_count'] and v['gpu_active_ms']>0 for v in native_row['iterations'])
        verified_process(root,'native_split80','h200_competition_thread_probe.py',session)
        first = root/'runs/P2b_pilot_idle/run.json'
        reference = prerequisite(root, 'P2b_pilot_idle', first, session)
        expected = load(first)['cases'][0]['trials'][0]['output_ids']
        results = []
        assert [r['treatment'] for r in rows] == ['idle','memory100','arithmetic50'][:len(rows)]
        assert len(rows) <= 3
        for row in rows:
            label = 'P2b_pilot_' + row['treatment']; output = root/'runs'/label
            run = output/'run.json'; data = load(run)
            assert str(run) == row['run'] and digest(run) == row['run_sha256']
            assert valid_tokens(data, expected) and case_conditioning_verified(data, True, 3)
            cfg = data['config']
            assert cfg['model_id'] == 'Qwen/Qwen2.5-32B-Instruct'
            assert cfg['model_revision'] == '5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
            assert cfg['seed'] == 20261013 and cfg['precision'] == 'BF16' and cfg['compile'] is False
            assert (data['cases'][0]['batch_size'], data['cases'][0]['context_length'],
                    data['cases'][0]['generated_tokens']) == (1,context,64)
            assert data['hardware']['uuid'] == session['gpu_uuid'] == row['gpu_uuid']
            assert row['source_identity'] == NUM
            assert len(data['cases'][0]['trials']) == 3
            assert all(t['competition']['errors']==[] and (row['treatment']=='idle' or t['competition']['active_gpu_ms']>0) for t in data['cases'][0]['trials'])
            allocation = load(output/'disjoint_allocation.json')
            assert digest(output/'disjoint_allocation.json') == row['allocation_sha256']
            assert allocation['decoder']['actual_sm_count'] == 80
            timeline = read(root/'profiles'/(label+'.sqlite'),
                allocation['decoder']['green_context_id'] if row['treatment'] == 'idle' else None)
            passed = (timeline['restriction_passed'] if row['treatment'] == 'idle'
                      else competition_gate(timeline, allocation, True, True))
            assert passed is True and row['placement_passed'] is True and timeline == row['timeline']
            clock = clock_qualification(data, root/'results/monitors'/(label+'.jsonl'))
            assert clock == row['clock']
            provenance = verified_process(root, label, 'shoreline_competition_v3.py', session)
            results.append(dict(treatment=row['treatment'], placement_passed=True,
                                clock=clock, provenance=provenance))
        qualified = False
        scope = ('Three-warmup/three-trial placement/overlap pilot only, even if all gates pass. '
                 'No3x10 measured-dose causal latency, physical HBM bandwidth or primary energy.')
    assert all(digest(Path(path)) == value for path, value in inputs.items()), 'sealed inputs changed'
    return dict(status='recorded_evidence_independently_reproduced', kind=kind, job_id=JOB,context=context,
        reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(), parent=parent,
        numerical_source_identity=NUM, gpu_uuid=session['gpu_uuid'], results=results,
        strict_reference=reference, verified_archive=archive, original_inputs_unchanged=True,
        verified_parent_archive=parent_archive, own_thermal_qualification=thermal,
        input_sha256=inputs, complete_physical_prefill_totals_reproduced=qualified,
        ordinary_serving_or_SLO_qualified=False, decoder_step_latency_ms=None,
        physical_HBM_bandwidth_GB_s=None, primary_J_per_token=None, scope=scope)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--kind', choices=('competition','prefill_traffic'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); target = args.output.resolve()
    assert target.is_relative_to(HERE.parent) and not target.is_relative_to(args.root.resolve())
    result = verify(args.root, args.kind)
    with target.open('x') as stream: json.dump(result, stream, indent=2); stream.write('\n')
    print({k: result[k] for k in ('status','kind','original_inputs_unchanged','complete_physical_prefill_totals_reproduced')})
