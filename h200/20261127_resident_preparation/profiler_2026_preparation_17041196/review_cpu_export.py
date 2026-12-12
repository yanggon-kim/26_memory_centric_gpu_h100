"""Compare one retained capture's old/new CPU exports without promoting GPU gates."""
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parent = REPO / 'h200/20261212_job17041196_native_functional_c4096_eagerref_finite_eager_workers'
    base = parent / 'eager_worker_green112/pair/consumer'
    review_path = PREP / 'eager_terminal_review_17041196_green112/results/review.json'
    review = json.loads(review_path.read_text())
    old = base / 'profiles/eager_worker.sqlite'
    report = base / 'profiles/eager_worker.nsys-rep'
    new = HERE / 'export/green112_retained.sqlite'
    for path in (old, report):
        assert sha(path) == review['input_sha256'][str(path)]
    counts = {}
    for label, path in (('original', old), ('candidate_export', new)):
        connection = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
        try:
            present = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            counts[label] = {table: connection.execute('SELECT count(*) FROM ' + table).fetchone()[0]
                             if table in present else None for table in
                             ('CUPTI_ACTIVITY_KIND_KERNEL', 'NVTX_EVENTS', 'CUPTI_ACTIVITY_KIND_RUNTIME',
                              'CUPTI_ACTIVITY_KIND_DRIVER', 'DIAGNOSTIC_EVENT')}
        finally:
            connection.close()
    assert counts['original'] == counts['candidate_export']
    assert all(counts['original'][name] > 0 for name in
               ('CUPTI_ACTIVITY_KIND_KERNEL', 'NVTX_EVENTS', 'CUPTI_ACTIVITY_KIND_RUNTIME', 'DIAGNOSTIC_EVENT'))
    reader_path = PREP / 'eager_kernel_review_preparation_16951498/read_kernels.py'
    reader = module('candidate_structural_reader', reader_path)
    run = json.loads((base / 'runs/finite/run.json').read_text())
    green = json.loads((base / 'runs/finite/eager_decoder_green.json').read_text())
    actual = reader.read(new, review['profiles']['consumer']['actor_pid'], run, green)
    prior = review['profiles']['consumer']['worker_steps']
    keys = ('status', 'requested_sm_count', 'granted_sm_count', 'engine_calls', 'worker_step_launches',
            'all_observed_worker_step_launches_expected_context', 'unexpected_context_launches',
            'graph_kernel_rowids', 'scheduled_calls_without_correlated_kernels', 'ambiguous_step_kernel_rowids',
            'unresolved_API_kernel_records', 'outside_capture_launch_rowids', 'foreign_kernel_globalPids',
            'kernel_context_counts')
    assert {k: actual[k] for k in keys} == {k: prior[k] for k in keys}
    assert len(actual['outside_step_kernel_rowids']) == 128
    archive = module('candidate_source_archive', PREP / 'allocation_closeout_16473859/review.py')
    sealer = module('candidate_source_seal', PREP / 'pipeline_review_16726763/read_phase_provenance.py')
    proof, _ = sealer.seal(parent, archive)
    result = dict(reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        status='CPU_export_schema_and_existing_structural_reader_agree',
        original_parent_strict_archive=proof, original_report_sha256=sha(report),
        original_database_sha256=sha(old), candidate_database=str(new), candidate_database_sha256=sha(new),
        table_counts=counts, structural_comparison_fields=keys, candidate_structural_result=actual,
        implementation_sha256=sha(__file__), structural_reader_sha256=sha(reader_path), GPU_execution=False,
        scope='Existing2025capture re-exported by2026CLI. No recovered events, new GPU compatibility, trace completeness, decoder semantics or clean timing qualification.')
    with (HERE / 'results/CPU_export_review.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(dict(status=result['status'], table_counts=counts['candidate_export'],
               engine_calls=actual['engine_calls'], worker_step_launches=actual['worker_step_launches']))


if __name__ == '__main__':
    main()
