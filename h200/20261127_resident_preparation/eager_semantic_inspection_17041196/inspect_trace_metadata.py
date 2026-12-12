"""Inspect retained Nsight diagnostics; never qualify completeness by absence alone."""
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import subprocess

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    path = PREP / 'eager_terminal_review_preparation_17041196/contracts.py'
    spec = importlib.util.spec_from_file_location('metadata_contracts', path)
    contracts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(contracts)
    raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j', '17041196',
                                  '-o', 'JobIDRaw,State,ExitCode'], text=True)
    contracts.terminal(raw, '17041196')
    records = []
    for arm in ('stock', 'green132', 'green112'):
        review_path = PREP / ('eager_terminal_review_17041196_' + arm) / 'results/review.json'
        review_hash = sha(review_path)
        review = json.loads(review_path.read_text())
        assert review['status'] == 'terminal_functional_and_structural_kernel_review_complete_semantics_pending'
        for role in ('producer', 'consumer'):
            database = REPO / 'h200/20261212_job17041196_native_functional_c4096_eagerref_finite_eager_workers' / ('eager_worker_' + arm) / 'pair' / role / 'profiles/eager_worker.sqlite'
            before = sha(database)
            assert str(database.resolve()) in review['input_sha256']
            assert before == review['input_sha256'][str(database.resolve())]
            connection = sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)
            connection.row_factory = sqlite3.Row
            tables = {}
            try:
                present = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                for name in ('ANALYSIS_FILE', 'ANALYSIS_DETAILS', 'DIAGNOSTIC_EVENT',
                             'ENUM_DIAGNOSTIC_SEVERITY_LEVEL', 'META_DATA_CAPTURE', 'META_DATA_EXPORT'):
                    if name not in present:
                        tables[name] = {'present': False}
                        continue
                    count = connection.execute('SELECT count(*) FROM ' + name).fetchone()[0]
                    tables[name] = {'present': True, 'count': count,
                                    'rows': [dict(row) for row in connection.execute('SELECT * FROM ' + name + ' LIMIT 100')],
                                    'truncated': count > 100}
            finally:
                connection.close()
            assert sha(database) == before and sha(review_path) == review_hash
            records.append(dict(arm=arm, role=role, database=str(database), database_sha256=before,
                                review=str(review_path), review_sha256=review_hash, tables=tables))
    output = HERE / 'results/trace_metadata.json'
    with output.open('x') as stream:
        json.dump(dict(observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(), accounting=raw,
            implementation_sha256=sha(__file__), records=records,
            status='retained_trace_diagnostics_inspected_no_completeness_qualification',
            scope='Raw diagnostic metadata only. No warnings or missing tables cannot prove trace completeness. No GPU execution, clean timing, serving or semantic qualification.'),
            stream, indent=2, default=str)
        stream.write('\n')
    print(output)


if __name__ == '__main__':
    main()
