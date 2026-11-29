"""Read immutable completed placement captures; write only observer evidence."""
import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts'))
from h200_review_native_model import verified_process
from shoreline_timeline import read


def verify():
    root = REPO / 'h200/20261129_job16312781_priority/gpu0'
    inputs = {}

    def pin(path):
        path = Path(path)
        inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    session = json.loads(pin(root / 'session.json').read_text())
    label = 'resident_b1_c16384_a0_proof'
    provenance = verified_process(root, label, 'h200_resident_sweep.py', session)
    for key in ('process', 'monitor', 'log', 'entry_snapshot', 'idle_check'):
        pin(provenance[key])
    databases = list((root / 'profiles').glob(label + '*.sqlite'))
    assert len(databases) == 7
    cases = []
    for path in sorted((root / 'results').glob(label + '_*.json')):
        row = json.loads(pin(path).read_text())
        assert row['qualified'] and row['placement_passed'] and row['sm_grant_matches_requested_scope']
        assert row['gpu_uuid'] == session['gpu_uuid'] and row['source_identity'] == session['frozen_source_identity']
        assert hashlib.sha256(pin(row['run']).read_bytes()).hexdigest() == row['run_sha256']
        name = row['id'][len(label) + 1:]
        range_name = f'resident_{name}_ticks_4_6'
        matches = []
        for db in databases:
            with sqlite3.connect('file:' + str(db.resolve()) + '?mode=ro', uri=True) as connection:
                if connection.execute('SELECT count(*) FROM NVTX_EVENTS WHERE text=? AND end IS NOT NULL', (range_name,)).fetchone()[0]:
                    matches.append(db)
        assert len(matches) == 1
        timeline = read(pin(matches[0]), row['allocation']['green_context_id'] or 0, range_name)
        assert timeline['windows'] == row['timeline']['windows']
        assert timeline['restriction_passed']
        assert len(timeline['windows']) == 1
        window = timeline['windows'][0]
        assert window['launches'] > 0 and window['graph_kernel_count'] == 0
        cases.append({'case': name, 'SM_grant': row['actual_sm_count'],
                      'kernel_launches': window['launches'],
                      'graph_kernels': window['graph_kernel_count'],
                      'green_context_ids': window['green_context_ids']})
    assert len(cases) == 7 and {c['SM_grant'] for c in cases} == {132,112,96,80,56,40}
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest for p, digest in inputs.items())
    result = {'observed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'job_id': '16312781', 'context': 16384, 'batch': 1,
              'gpu_uuid': session['gpu_uuid'], 'NUM': session['frozen_source_identity'],
              'actual_decoder_placement_independently_reproduced': True,
              'cases': cases, 'input_sha256': inputs, 'all_inputs_unchanged': True,
              'scope': 'Instrumented three-step decoder windows verify context membership and available SM grants. They do not prove occupancy or use of every granted SM, clean latency, complete curve, traffic or serving performance.'}
    destination = Path(__file__).parent / 'results/resident_16k_full_placement_gate_16312781.json'
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'input_sha256'}))


if __name__ == '__main__':
    verify()
