"""Bounded read-only reference-device correction; never final admission."""
import ast
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
READER = REPO / 'scripts/h200_review_eager_worker_host.py'
PIN = '7d5e1be3ebec8bbc9c7608eb1a2decd9eed792208a59f88a84848870809e252c'
PILOT = REPO / 'h200/20261213_job17093091_native_functional_c4096_eagerref_finite_eager_workers_clean_decoder_full_vs_restricted_pilot'


def reference_device(source, hf, pair, inputs, original_request, reference, proof):
    for source_key, reference_key in (('reference_run', 'source'), ('HF_reference', 'HF_reference')):
        assert original_request[source_key] == reference[reference_key]
        assert original_request[source_key + '_sha256'] == reference[reference_key + '_sha256']
    session = inputs.read(original_request['reference_session'], original_request['reference_session_sha256'])
    assert session['slurm_job_id'] == pair['job_id'] == proof['job_id']
    assert session['expected_hostname'] == pair['hostname'] == proof['hostname']
    assert session['frozen_source_identity'] == proof['numerical_identity']
    assert session['gpu_uuid'] in proof['allocated_GPU_UUIDs']
    assert source['hardware']['uuid'] == hf['gpu_uuid'] == session['gpu_uuid']
    return True


def build():
    data = READER.read_bytes()
    assert hashlib.sha256(data).hexdigest() == PIN
    spec = importlib.util.spec_from_file_location('pinned_original_pilot_reader', READER)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    tree = ast.parse(data)
    function, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'functional_inputs']
    wanted = ast.parse("assert source['hardware']['uuid']==hf['gpu_uuid']==pair['roles']['producer']['gpu_uuid']").body[0]
    replacements = 0
    for index, node in enumerate(function.body):
        if not isinstance(node, ast.For):
            continue
        for position, statement in enumerate(node.body):
            if ast.dump(statement, include_attributes=False) == ast.dump(wanted, include_attributes=False):
                node.body[position] = ast.parse("assert _reference_device(source,hf,pair,inputs,original['requests'][i],reference,proof)").body[0]
                replacements += 1
    assert replacements == 1
    reader.__dict__['_reference_device'] = reference_device
    code = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(code, str(HERE / 'corrected_functional_inputs.py'), 'exec'), reader.__dict__)
    return reader, ast.unparse(function) + '\n'


def main():
    for folder in ('results', 'analysis'):
        (HERE / folder).mkdir(exist_ok=True)
    output = HERE / 'results/corrected_pilot_review.json'
    assert not output.exists()
    reader, correction = build()
    (HERE / 'corrected_functional_inputs.py').write_text(correction)
    result = reader.review(PILOT)
    result['external_reader_correction'] = dict(original_reader=str(READER), original_sha256=PIN,
        adapter=str(Path(__file__).resolve()), adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        changed_function='functional_inputs', changed_predicate_count=1,
        replacement='Reference hardware UUID must match its hash-bound original reference session on the allocated pair.',
        original_run_modified=False, canonical_source_modified=False, final_admission=False,
        observed_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('status', 'capture_complete_and_correct', 'clock_envelopes_passed', 'all_runtime_bounds_within_900s', 'errors')}))


if __name__ == '__main__':
    main()
