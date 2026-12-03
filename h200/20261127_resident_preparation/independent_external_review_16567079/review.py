"""Terminal-only independent R32 review; original run roots are read only."""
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
PREP = HERE.parent / 'independent_cases_preparation_16530714'
JOB = '16567079'
NUM = 'c2e241df308e6f9f2c371166a5ee0399c629207e105e723cf92b797e15973813'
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
    assert actual == files, 'current reviewer numerical epoch differs from declared320-file source'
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


def verify(root, kind):
    raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j', JOB,
                                   '-o', 'JobIDRaw,State,ExitCode'], text=True)
    parent = terminal_rows(raw)
    root = root.resolve()
    assert root.is_relative_to(REPO/'h200') and '_job'+JOB+'_' in root.name
    assert root.name.endswith('_independent_cases_' + kind)
    declaration = load(PREP/'results/activation.json')
    actual = {str(p.relative_to(REPO)): digest(p) for folder in ('scripts','configs','patches')
              for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
              and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    verify_declaration(declaration, actual)
    for name, expected in declaration['orchestration_files'].items():
        assert digest(PREP/name) == expected
    archive, inputs = sealed_snapshot(root)
    session = load(root/'session.json')
    assert session['slurm_job_id'] == JOB and session['frozen_source_identity'] == NUM
    parent_root = root.with_name(root.name.rsplit('_', 1)[0])
    parent_archive, parent_inputs = sealed_snapshot(parent_root)
    inputs.update(parent_inputs)
    thermal = thermal_parent(load(parent_root/'results/worker_outcome.json'), kind, session['gpu_uuid'])
    sys.path.insert(0, str(REPO/'scripts'))
    sys.path.insert(0, str(PREP))
    from h200_priority_campaign import valid_tokens, case_conditioning_verified
    from h200_review_native_model import verified_process
    if kind == 'serving':
        from finite_review import review_acquisition
        recorded = load(root/'results/finite_policy_comparison.json')
        acquisitions = recorded['acquisitions']; assert acquisitions
        first = root/'runs/P3a_finite_a0/run.json'
        anchor = load(first)
        expected = anchor['cases'][0]['trials'][0]['output_ids'][0]
        reference = prerequisite(root, 'P3a_finite_a0', first, session)
        results = []
        for row in acquisitions:
            acquisition = row['acquisition']
            assert acquisition == len(results) and acquisition in range(3)
            output = root/'runs'/('P3a_finite_a'+str(acquisition))
            result = review_acquisition(root, output, acquisition, expected)
            assert result == row, 'recorded finite acquisition review differs'
            source = load(output/'run.json')
            for field in ('config','engine_settings','versions'):
                assert source[field] == anchor[field], 'acquisition settings/runtime differ'
            assert source['cases'][0]['prompt_ids'] == anchor['cases'][0]['prompt_ids']
            provenance = verified_process(root, 'P3a_finite_a'+str(acquisition),
                                          'h200_serving_load.py', session)
            results.append(dict(result=result, provenance=provenance))
        qualified = len(results) == 3 and all(r['result']['clock_gate_passed'] for r in results)
        scope = ('Instrumented finite12request/64output policy observations only. '
                 'No clean decoder latency, steady-state/tuned/heldout201/202 serving or primary energy.')
    else:
        from shoreline_timeline import read, competition_gate
        from shoreline_campaign import clock_qualification
        recorded = load(root/'results/contention_pilot.json')
        rows = recorded['rows']; assert rows
        first = root/'runs/P2b_pilot_idle/run.json'
        reference = prerequisite(root, 'P2b_pilot_idle', first, session)
        expected = load(first)['cases'][0]['trials'][0]['output_ids']
        results = []
        assert [r['treatment'] for r in rows] == ['idle','memory100','arithmetic100'][:len(rows)]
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
                    data['cases'][0]['generated_tokens']) == (1,4096,64)
            assert data['hardware']['uuid'] == session['gpu_uuid'] == row['gpu_uuid']
            assert row['source_identity'] == NUM
            assert len(data['cases'][0]['trials']) == 3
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
    return dict(status='recorded_evidence_independently_reproduced', kind=kind, job_id=JOB,
        reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(), parent=parent,
        numerical_source_identity=NUM, gpu_uuid=session['gpu_uuid'], results=results,
        strict_reference=reference, verified_archive=archive, original_inputs_unchanged=True,
        verified_parent_archive=parent_archive, own_thermal_qualification=thermal,
        input_sha256=inputs, instrumented_finite_comparison_qualified=qualified,
        ordinary_serving_or_SLO_qualified=False, decoder_step_latency_ms=None,
        physical_HBM_bandwidth_GB_s=None, primary_J_per_token=None, scope=scope)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--kind', choices=('competition','serving'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); target = args.output.resolve()
    assert target.is_relative_to(HERE.parent) and not target.is_relative_to(args.root.resolve())
    result = verify(args.root, args.kind)
    with target.open('x') as stream: json.dump(result, stream, indent=2); stream.write('\n')
    print({k: result[k] for k in ('status','kind','original_inputs_unchanged','instrumented_finite_comparison_qualified')})
