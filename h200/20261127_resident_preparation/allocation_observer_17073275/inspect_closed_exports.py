"""Nonfinal, read-only observations of already closed exports; no admission."""
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
sys.path.insert(0, str(REPO / 'scripts'))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main():
    from h200_connector_timeline import read as timeline_read
    from native_actor_inputs import validate
    reviewer = module('observer_export_utilities', PREP / 'outer_forward_review_preparation_17061439/review_arm.py')
    semantic = module('observer_semantic_utilities', PREP / 'outer_forward_review_preparation_17061439/semantic_launches.py')
    closure = module('observer_closure_utilities', PREP / 'outer_forward_launch_closure_preparation_17061439/launch_closure.py')
    worker = module('observer_worker_utilities', PREP / 'eager_kernel_review_preparation_16951498/read_kernels.py')
    inputs = reviewer.retained.Inputs()
    declaration = inputs.read(PREP / 'outer_forward_launch_preparation_17061439/candidate/results/activation.json')
    files = declaration['numerical_files']
    for name, digest in files.items():
        assert hashlib.sha256(inputs.data(REPO / name)).hexdigest() == digest
    parent = REPO / 'h200/20261213_job17073275_native_functional_c4096_eagerref_finite_eager_workers'
    arms = sys.argv[1:]
    assert arms and len(arms) == len(set(arms)) and set(arms) <= {'stock', 'green132', 'green112'}
    output = HERE / 'results' / ('live_exports_' + '_'.join(arms) + '.json')
    assert not output.exists()
    rows = []
    for arm in arms:
        case = parent / ('eager_worker_' + arm) / 'pair'
        pair = inputs.read(case / 'finite_pair.json')
        supervision = inputs.read(case / 'results/finite_pair_supervision.json')
        assert supervision['status'] == 'finite_pair_artifact_checks_passed_external_gates_pending'
        for role in ('producer', 'consumer'):
            base = case / role
            session = inputs.read(base / 'session.json')
            process = inputs.checked(supervision['roles'][role]['process'], supervision['roles'][role]['process_sha256'])
            run = inputs.checked(supervision['roles'][role]['run'], supervision['roles'][role]['run_sha256'])
            assert process['status'] == 'complete' and process['exit_code'] == 0
            assert inputs.read(base / 'results/current_process.json')['status'] == 'idle'
            descriptor = validate(pair, session, role, session['gpu_uuid'], '17073275', pair['hostname'])
            export = reviewer.export_contract(base, session, supervision['profiles'][role], inputs)
            gate = inputs.read(base / 'runs/finite/eager_worker_capture_gate.json')
            actor_pid = gate['actor_pid']
            timeline = timeline_read(Path(export['database']), actor_pid, 'eager_worker_client_and_drain:' + role)
            observed = semantic.read(base, session, pair, role, files, inputs, timeline,
                                     normalized_requests=descriptor['requests'])
            bidirectional = closure.read(export['database'], actor_pid, 'eager_worker_client_and_drain:' + role)
            observed['coverage'] = {k: v for k, v in observed['coverage'].items() if k != 'observed_module_calls'}
            row = dict(arm=arm, role=role, export=export, semantic=observed, exported_launch_closure=bidirectional,
                       captured_context_ids=sorted({k.get('greenContextId') or 0 for k in timeline['selected_kernels']}),
                       unresolved_API_kernel_records=timeline['missing_or_ambiguous_API_kernel_records'],
                       outside_capture_launch_rowids=timeline['outside_selected_launch_window_kernel_rowids'],
                       foreign_kernel_globalPids=timeline['foreign_kernel_globalPids'])
            if role == 'consumer' and arm != 'stock':
                green = inputs.read(base / 'runs/finite/eager_decoder_green.json')
                row['worker_steps'] = worker.read(Path(export['database']), actor_pid, run, green)
            rows.append(row)
            print(json.dumps(dict(arm=arm, role=role,
                module_launch_checks=observed['all_core_callbacks_have_launch_correlated_kernels'],
                exported_launch_closure=bidirectional['passed'], contexts=row['captured_context_ids'])), flush=True)
    inputs.unchanged()
    result = dict(observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), job_id='17073275',
                  status='nonfinal_closed_export_observations', rows=rows, input_sha256=inputs.hashes,
                  actual_decoder_kernel_restriction_qualified=False, trace_completeness_qualified=False,
                  clean_timing_qualified=False, serving_qualified=False,
                  scope='Closed export observations only while parent allocation remains active. No terminal/archive admission or whole functional comparison review. Terminal reviewer remains mandatory; no timing, goodput, physical bytes or energy claim.')
    output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
