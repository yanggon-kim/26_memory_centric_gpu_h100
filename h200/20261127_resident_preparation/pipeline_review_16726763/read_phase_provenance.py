"""R38 terminal/archive/process reviewer; native clock-response evidence only."""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p/'.git').is_dir())
TERMINAL = {'COMPLETED', 'FAILED', 'PREEMPTED', 'CANCELLED', 'TIMEOUT',
            'OUT_OF_MEMORY', 'NODE_FAIL', 'BOOT_FAIL', 'DEADLINE', 'REVOKED'}
ENTRY = 'h200_producer_compute_phase.py'
EXPECTED_JOB = '16726763'
EXPECTED_NUM = 'c35b614f3736c7083ef622aa2ec24a052d321c72afc89a625abb6b83d2a8e8fe'


def load(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def terminal(raw, job):
    assert job.isdigit()
    rows = [r.split('|') for r in raw.splitlines() if r.strip()]
    parents = [r for r in rows if r[0] == job]
    assert len(parents) == 1, 'exact terminal parent required'
    assert all(len(r) >= 3 and (r[0] == job or r[0].startswith(job+'.'))
               and r[1].split()[0].rstrip('+') in TERMINAL for r in rows)
    return rows


def complete_terminal(raw, job):
    rows=terminal(raw,job)
    assert {r[0] for r in rows} == {job,job+'.batch',job+'.extern',job+'.0'}, 'complete parent and step accounting required'
    return rows


def parent_source_contract(admission,declaration,job,kind,uuid):
    assert admission['job_id']==job
    assert admission['numerical_source_identity']==declaration['numerical_identity']
    assert admission['orchestration_files']==declaration['orchestration_files']
    assert admission['uuid_roles'][kind]==uuid


def source_contract(declaration, actual):
    files = declaration['numerical_files']
    identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    assert declaration['numerical_identity'] == identity and files == actual
    assert all('scripts/'+name in files for name in
               (ENTRY, 'h200_producer_compute_clock_pilot.py', 'h200_session.py',
                'shoreline_native.py', 'shoreline_kernels.py', 'shoreline_green.py'))
    return identity


def process_contract(process, session, root, label, acquisition, files):
    entry = 'shoreline_native.py' if acquisition is None else ENTRY
    expected = [session['python'], str(Path(session['frozen_source_root'])/'scripts'/entry),
                '--gpu-uuid', session['gpu_uuid'], '--output', str(root/'runs'/label),
                '--acquisition', '0', '--fraction', '1.0', '--pilot', '--profile-case', 'stream_512mib']
    if acquisition is not None:
        expected = expected[:4]+['--acquisition', str(acquisition), '--output', str(root/'runs'/label)]
    assert process['command'] == expected, 'exact unprofiled diagnostic command required'
    assert process['status'] == 'complete' and process['exit_code'] == 0
    assert type(process['pid']) is int and process['pid'] > 0
    assert process['source_freeze_identity'] == session['frozen_source_identity']
    scripts = {Path(name).name: digest for name, digest in files.items()
               if Path(name).parent == Path('scripts') and Path(name).suffix == '.py'}
    assert process['script_sha256'] == scripts
    assert process['actual_loaded_supervisor_source_sha256'] == files['scripts/h200_session.py']
    return entry


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result)
    return result


def seal(root, archive_reader):
    proof = archive_reader.verify_archive(root)
    paths = list(root.rglob('*'))
    assert not any(p.is_symlink() for p in paths), 'symlink input unsupported'
    inputs = {str(p): sha(p) for p in paths if p.is_file()}
    receipt_path = (REPO/proof['receipt']).resolve()
    receipt = load(receipt_path); manifest_path = Path(receipt['source_manifest']).resolve()
    assert receipt_path.is_relative_to(root) and manifest_path.is_relative_to(root)
    manifest = load(manifest_path)
    expected = {str((root/r['path']).resolve()): r['sha256'] for r in manifest['files']}
    assert len(expected) == len(manifest['files'])
    assert all(Path(path).is_relative_to(root) for path in expected)
    assert str(manifest_path) not in expected and str(receipt_path) not in expected
    # The archive contains its manifest; its transfer receipt is written afterward.
    expected.update({str(manifest_path): sha(manifest_path), str(receipt_path): sha(receipt_path)})
    assert expected == inputs
    return proof, inputs


def review(root, parent_root, job, kind, declaration_path):
    # No run-root, declaration or archive reads before live accounting is terminal.
    raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j', job,
                                   '-o', 'JobIDRaw,State,ExitCode'], text=True)
    accounting = complete_terminal(raw, job)
    root, parent_root = root.resolve(), parent_root.resolve()
    assert root != parent_root and root.is_relative_to(REPO/'h200') and parent_root.is_relative_to(REPO/'h200')
    assert job == EXPECTED_JOB and kind in ('producer_clock','consumer_clock')
    assert root.name == 'clock_phase'
    pipeline_root = root.parent
    assert pipeline_root.name.endswith('_job'+job+'_paired_pipeline_'+kind)
    assert parent_root.name.endswith('_job'+job+'_paired_pipeline') and pipeline_root.parent == parent_root.parent
    archive_reader = module('phase_archive_reader', HERE.parent/'allocation_closeout_16473859/review.py')
    run_archive, inputs = seal(pipeline_root, archive_reader)
    parent_archive, parent_inputs = seal(parent_root, archive_reader)
    inputs.update(parent_inputs)
    declaration_path = declaration_path.resolve(); declaration_sha = sha(declaration_path)
    declaration = load(declaration_path)
    actual = {str(p.relative_to(REPO)): sha(p) for folder in ('scripts', 'configs', 'patches')
              for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
              and p.suffix in ('.py', '.sh', '.cu', '.json', '.txt', '.patch')}
    identity = source_contract(declaration, actual)
    assert identity == EXPECTED_NUM
    private_root = declaration_path.parent.parent
    assert declaration['orchestration_files'], 'parent orchestration declaration required'
    for name, digest in declaration['orchestration_files'].items():
        path = (private_root/name).resolve()
        assert path.is_relative_to(private_root) and sha(path) == digest
    session = load(root/'session.json')
    assert session['slurm_job_id'] == job and session['frozen_source_identity'] == identity
    uuid = session['gpu_uuid']; assert uuid.startswith('GPU-')
    parent_source_contract(load(parent_root/'environment/admission.json'),declaration,job,kind,uuid)
    parent = load(parent_root/'results/worker_outcome.json')
    children = [r for r in parent['children'] if r['kind'] == kind]
    assert len(children) == 1 and children[0]['exit_code'] == 0
    assert Path(children[0]['root']).resolve() == pipeline_root
    thermal = [r for r in parent['thermal_qualification'] if r['gpu_uuid'] == uuid]
    assert len(thermal) == 1 and thermal[0]['passed'] is True and thermal[0]['blocked'] is None
    assert parent['safe_to_archive'] is True
    thermal_root = parent_root/'environment'/('thermal_'+kind)
    assert not load(thermal_root/'initial.json')['thermal_active'] and not (thermal_root/'blocked.json').exists()
    thermal_samples = [json.loads(line) for line in (thermal_root/'samples.jsonl').read_text().splitlines()]
    assert thermal_samples and all(r['gpu_uuid'] == uuid and not r['thermal_active'] for r in thermal_samples)
    recorded = load(root/'results/producer_compute_phase_pilot.json')
    assert recorded['status'] == 'fixed_native_phase_pilot_captured_pending_independent_review'
    assert recorded['producer_timing_qualified'] is False and recorded['serving_qualified'] is False
    captures = recorded['captures']; assert len(captures) == 3
    assert all(type(r['acquisition']) is int for r in captures)
    assert [r['acquisition'] for r in captures] == [0, 1, 2]
    sys.path.insert(0, str(REPO/'scripts'))
    from h200_review_native_model import verified_process
    data, provenance, pids = [], [], []
    control = recorded['native_memory_control']; assert control['correctness_passed'] is True
    for acquisition, record in [(None, control)]+list(enumerate(captures)):
        label = 'producer_compute_memory_control' if acquisition is None else 'producer_compute_phase_a'+str(acquisition)
        path = root/'runs'/label/'run.json'
        assert Path(record['run']) == path and record['run_sha256'] == sha(path)
        process = load(root/'results/processes'/(label+'.json'))
        assert record['process'] == process
        entry = process_contract(process, session, root, label, acquisition, declaration['numerical_files'])
        proof = verified_process(root, label, entry, session)
        for name, digest in process['script_sha256'].items():
            assert sha(root/'environment/source_snapshots'/(digest+'.py')) == digest
        pids.append(process['pid']); provenance.append(proof)
        data.append(load(path))
    assert len(set(pids)) == 4, 'independent process acquisitions required'
    for acquisition, capture in enumerate(data[1:]):
        assert type(capture['acquisition']) is int and capture['acquisition'] == acquisition
        allocation = capture['allocation']
        assert allocation['job_id'] == job and allocation['state'] == 'RUNNING'
        assert allocation['hostname'] == session['expected_hostname']
    expected = dict(gpu_uuid=uuid, numerical_identity=identity,
                    entry_sha256=actual['scripts/'+ENTRY],
                    native_sources={name:actual['scripts/'+name] for name in
                                    ('shoreline_native.py', 'shoreline_kernels.py', 'shoreline_green.py')})
    reader = module('independent_phase_data', HERE/'read_phase_data.py')
    result = reader.analyze(data[1:], data[0], expected)
    assert all(sha(path) == digest for path, digest in inputs.items())
    assert sha(declaration_path) == declaration_sha
    result.update(status='native_phase_records_independently_verified', job_id=job,
                  reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  terminal_Slurm_verified=True, archives_verified=True, process_provenance_verified=True,
                  numerical_identity=identity, gpu_uuid=uuid, accounting=accounting,
                  archives=[run_archive, parent_archive], process_provenance=provenance,
                  input_sha256=inputs, declaration_sha256=declaration_sha,
                  reviewer_source_sha256={p.name:sha(p) for p in (Path(__file__), HERE/'read_phase_data.py')})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('root', 'parent-root', 'declaration', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--job-id', choices=[EXPECTED_JOB], required=True); parser.add_argument('--parent-kind', choices=['producer_clock','consumer_clock'], required=True)
    args = parser.parse_args()
    assert args.output.resolve().is_relative_to(HERE/'results')
    result = review(args.root, args.parent_root, args.job_id, args.parent_kind, args.declaration)
    with args.output.open('x') as stream: json.dump(result, stream, indent=2); stream.write('\n')
    print(result['status'])
