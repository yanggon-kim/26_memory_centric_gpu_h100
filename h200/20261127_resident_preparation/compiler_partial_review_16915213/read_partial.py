"""Strict terminal failure audit; never qualifies compiler or timing evidence."""
import datetime as dt
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
sys.path.insert(0, str(PREP / 'compiler_repair16K_review_preparation_16891958'))
import physical_common as common


def review():
    # This must precede every read of run/declaration/archive inputs.
    raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j',
        common.JOB, '-o', 'JobIDRaw,State,ExitCode'], text=True)
    accounting = common.terminal(raw)
    parent = REPO / 'h200/20261210_job16915213_compiler4096'
    root = parent.with_name(parent.name + '_compilerOrigin')
    for owned in (parent, root):
        receipts = list(owned.rglob('results/publications/*.json'))
        assert receipts
        for path in receipts:
            row = common.load(path)
            assert row['status'] == 'completed' and row['returncode'] == 0
            assert row['cleanup_complete'] and not row['remaining_pids']
    seal = common.module('R45_partial_strict_seal',
        PREP / 'pipeline_review_16726763/read_phase_provenance.py').seal
    archiver = common.module('R45_partial_strict_archive',
        PREP / 'allocation_closeout_16473859/review.py')
    parent_archive, inputs = seal(parent, archiver)
    case_archive, case_inputs = seal(root, archiver)
    inputs.update(case_inputs)
    declaration = common.load(common.DECLARATION)
    actual = {str(p.relative_to(REPO)): common.sha(p)
        for folder in ('scripts', 'configs', 'patches')
        for p in (REPO / folder).rglob('*')
        if p.is_file() and '__pycache__' not in p.parts
        and p.suffix in ('.py', '.sh', '.cu', '.json', '.txt', '.patch')}
    private = {name: common.sha(common.DECLARATION.parent.parent / name)
        for name in declaration['orchestration_files']}
    files = common.source_contract(declaration, actual, private)
    declaration_sha = common.sha(common.DECLARATION)
    admission = common.load(parent / 'environment/admission.json')
    session = common.load(root / 'session.json')
    assert admission['job_id'] == session['slurm_job_id'] == common.JOB
    assert admission['numerical_source_identity'] == session['frozen_source_identity'] == common.NUM
    assert admission['orchestration_files'] == private
    assert admission['contexts'] == dict(compilerOrigin=1024, prefill16K4096=16384)
    assert len(set(admission['uuid_roles'].values())) == 2
    assert session['gpu_uuid'] == admission['uuid_roles']['compilerOrigin']
    assert session['protocol'] == 'independent_compiler_repair_prefill4096_v1'
    assert session['monitor_spool_protocol'] == 'node_local_jsonl_v1'
    parent_outcome = common.load(parent / 'results/worker_outcome.json')
    assert parent_outcome['safe_to_archive'] is True
    child = [r for r in parent_outcome['children'] if r['kind'] == 'compilerOrigin']
    assert len(child) == 1 and child[0]['exit_code'] != 0
    assert Path(child[0]['root']) == root
    outcome = common.load(root / 'results/worker_outcome.json')
    assert outcome['status'] == 'failed_or_partial'
    assert outcome['performance_qualified'] is outcome['serving_qualified'] is False

    label = 'compiler_origin_native'
    process_path = root / 'results/processes' / (label + '.json')
    process = common.load(process_path)
    assert process['status'] == 'failed' and process['exit_code'] == -11
    assert process['source_freeze_identity'] == common.NUM
    assert process['actual_loaded_supervisor_source_sha256'] == files['scripts/h200_session.py']
    scripts = {Path(name).name: digest for name, digest in files.items()
        if Path(name).parent == Path('scripts') and Path(name).suffix == '.py'}
    assert process['script_sha256'] == scripts
    for name, digest in scripts.items():
        assert common.sha(root / 'environment/source_snapshots' / (digest + '.py')) == digest
    allocation = process['allocation_verification']
    assert allocation['job_id'] == common.JOB and allocation['state'] == 'RUNNING'
    assert allocation['hostname'] == session['expected_hostname']
    assert 0 < allocation['effective_launch_cutoff_unix_s'] <= admission['cutoff_unix_s']
    command = process['command']
    entry = str(Path(session['frozen_source_root']) / 'scripts/h200_compiler_provenance_pilot.py')
    assert command.count(entry) == command.count('--gpu-uuid') == command.count('--output') == 1
    assert command[command.index('--gpu-uuid') + 1] == session['gpu_uuid']
    run = root / 'runs' / label
    assert command[command.index('--output') + 1] == str(run)
    log = root / process['log']
    assert common.sha(log) == process['log_sha256']
    text = log.read_text()
    error = 'Native SIGSEGV (exit -11); cause unresolved'
    assert 'unable to save AOT compiled function' in text
    assert "attribute name must be string, not 'tuple'" in text
    assert common.sha(log) == process['log_sha256']

    # A failed process may have a valid closed monitor, without a success claim.
    monitor = process['monitor']
    assert monitor['failure'] is None
    path = Path(monitor['source'])
    assert path == root / 'results/monitors' / (label + '.jsonl')
    publication = monitor['publication']
    assert publication['protocol'] == 'node_local_jsonl_v1'
    assert publication['status'] == 'closed_writer_bytes_verified'
    assert publication['writer_stopped_before_copy'] is True
    assert Path(publication['local_source']).is_relative_to(Path(session['workspace']) / 'monitor_spool')
    assert path.stat().st_size == publication['bytes'] > 0
    assert common.sha(path) == publication['sha256']
    samples = [json.loads(line) for line in path.read_text().splitlines()]
    assert samples and any(process['pid'] in r['pids'] for r in samples)
    assert all(r['gpu_uuid'] == session['gpu_uuid'] and not r.get('rejection')
        and all(v is True for v in r['owned_ancestry'].values()) for r in samples)
    native = common.load(run / 'run.json')
    ledger = common.load(run / 'compiler_origin.json')
    assert native['status'] == 'running' and native['cases'] == []
    assert ledger['status'] == 'starting' and ledger['ticks'] == []
    assert ledger['actual_compilation'] is None
    assert ledger['source_identity'] == common.NUM and ledger['gpu_uuid'] == session['gpu_uuid']
    assert ledger['semantic_associations_verified'] is False
    assert not (root / 'results/compiler_origin_native_hf.json').exists()
    assert not (root / 'profiles/compiler_origin_nsys.nsys-rep').exists()
    # SIGSEGV skipped the pilot's finally block. Recovery is a distinct observer artifact.
    observer = PREP / 'live_observations_16915213'
    recovery_path = observer / 'results/compiler_partial_recovery.json'
    recovery = common.load(recovery_path)
    assert recovery['status'] == 'failed_process_partial_text_recovered_not_qualified'
    assert recovery['native_exit_code'] == -11 and recovery['completed_trials'] == 0
    assert recovery['failed_pids_verified_absent'] == [1154275, process['pid']]
    assert recovery['export_helper_sha256'] == files['scripts/h200_compiler_artifacts.py']
    assert recovery['parent_owned_files_modified'] is False
    assert not (run / 'compiler_artifacts').exists()
    artifacts = recovery['artifacts']
    assert artifacts['complete_export'] is True and artifacts['nonempty_mapping_exported'] is True
    exports = []
    inputs[str(recovery_path)] = common.sha(recovery_path)
    for row in artifacts['rows']:
        if row['disposition'] != 'copied':
            continue
        relative = Path(row['preserved'])
        assert not relative.is_absolute() and '..' not in relative.parts
        p = observer / 'raw/compiler_partial_artifacts' / relative
        assert p.is_file() and not p.is_symlink()
        assert p.stat().st_size == row['bytes'] and common.sha(p) == row['sha256']
        assert p.suffix in {'.py','.json','.txt','.cpp','.cu','.h','.log'}
        inputs[str(p)] = row['sha256']
        exports.append(dict(path=str(p.relative_to(REPO)), bytes=row['bytes'], sha256=row['sha256']))
    assert 0 < len(exports) <= 10000
    assert sum(r['bytes'] for r in exports) == artifacts['copied_bytes'] <= 256 * 1024**2
    assert all(common.sha(p) == digest for p, digest in inputs.items()), 'sealed inputs changed'
    assert common.sha(common.DECLARATION) == declaration_sha
    return dict(status='terminal_compiler_SIGSEGV_independently_reproduced',
        reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(), job_id=common.JOB,
        numerical_identity=common.NUM, gpu_uuid=session['gpu_uuid'], accounting=accounting,
        terminal_parent_and_steps_verified=True, source_and_strict_archives_verified=True,
        archives=[parent_archive, case_archive], input_sha256=inputs,
        declaration_sha256=declaration_sha, failure=error, failed_process=process,
        closed_failure_monitor_samples=len(samples), partial_exports=exports,
        stale_running_metadata_identified=True, completed_trials=0,
        origin_capture_qualified=False, semantic_associations_verified=False,
        clean_timing_qualified=False, producer_timing_qualified=False,
        serving_qualified=False, primary_J_per_token=None,
        reviewer_sha256={str(p): common.sha(p) for p in [Path(__file__),
            Path(common.__file__), PREP / 'pipeline_review_16726763/read_phase_provenance.py',
            PREP / 'allocation_closeout_16473859/review.py']},
        scope='Failure/provenance audit only. Empty running/starting metadata and separately recovered partial compiler exports survive a native SIGSEGV; the preceding AOT warning does not establish its cause; they are not successful execution, full64 correctness or verified origins/launch associations. No clean latency, producer penalty, bandwidth, serving or energy inference.')


if __name__ == '__main__':
    result = review()
    output = HERE / 'results/compiler_failure_review.json'
    with output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(status=result['status'], partial_export_files=len(result['partial_exports']))))
