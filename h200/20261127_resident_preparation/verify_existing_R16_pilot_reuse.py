"""Read archived R16 captures and exercise current helper in a fresh output root."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import types

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts'))
from h200_resident_campaign import reuse_pilot_placement
from h200_review_native_model import verified_process
from shoreline_timeline import read


def verify(output):
    output.mkdir(parents=True, exist_ok=False)
    (output / 'results').mkdir()
    source = REPO / 'h200/20261129_job16312781_priority/gpu0'
    session = json.loads((source / 'session.json').read_text())
    inputs = {}

    def pin(path):
        path = Path(path)
        inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    rows = []
    for name in ['resident_pilot_hf.json'] + [f'resident_b1_c16384_a0_pilot_{n}.json' for n in ('stock','green132','green40')]:
        path = pin(source / 'results' / name)
        shutil.copyfile(path, output / 'results' / name)
        if name != 'resident_pilot_hf.json':
            rows.append(json.loads(path.read_text()))
    provenance = verified_process(source, 'resident_b1_c16384_a0_pilot', 'h200_resident_sweep.py', session)
    for key in ('process','monitor','log','entry_snapshot','idle_check'):
        pin(provenance[key])
    for row in rows:
        pin(row['run'])
        name = row['id'].rsplit('_pilot_', 1)[1]
        range_name = f'resident_{name}_ticks_4_6'
        matches = []
        for db in (source / 'profiles').glob('resident_b1_c16384_a0_pilot*.sqlite'):
            with sqlite3.connect('file:' + str(db) + '?mode=ro', uri=True) as connection:
                if connection.execute('SELECT count(*) FROM NVTX_EVENTS WHERE text=? AND end IS NOT NULL', (range_name,)).fetchone()[0]:
                    matches.append(db)
        assert len(matches) == 1
        timeline = read(pin(matches[0]), row['allocation']['green_context_id'] or 0, range_name)
        assert timeline['restriction_passed'] and timeline['windows'] == row['timeline']['windows']
    worker = types.SimpleNamespace(root=output, uuid=session['gpu_uuid'], settings={'frozen_source_identity':session['frozen_source_identity']})
    reused = reuse_pilot_placement(worker, rows)
    assert len(reused) == 3
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest for p, digest in inputs.items())
    result = {'observed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'status':'CPU_reuse_validation_of_existing_real_H200_pilot_passed',
              'original_job':'16312781', 'original_gpu_uuid':session['gpu_uuid'],
              'original_NUM':session['frozen_source_identity'],
              'reused_cases':[r['id'] for r in reused], 'actual_NSYSTraces_reproduced':3,
              'original_inputs_unchanged':True, 'input_sha256':inputs,
              'implementation_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [REPO/'scripts/h200_resident_campaign.py', REPO/'scripts/h200_resident_sweep.py']},
              'new_GPU_measurements':False, 'new_proof_schedule_GPU_validated':False,
              'scope':'Existing captures remain in their original UUID/source/shape/protocol scope. Current helper validated using only a fresh preparation copy. New integrated pilot-plus-four capture schedule requires first allocated GPU validation; no new timing or curve qualification.'}
    (output / 'results/CPU_review.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('input_sha256','implementation_sha256')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-root', type=Path, required=True)
    verify(parser.parse_args().output_root.resolve())
