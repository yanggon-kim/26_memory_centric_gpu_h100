"""Reproduce the closed R16 pilot HF gate; write only observer evidence."""
import datetime
import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts'))
from h200_priority_campaign import strict_reference_record, valid_tokens
from h200_review_native_model import verified_process


def verify():
    root = REPO / 'h200/20261129_job16312781_priority/gpu0'
    inputs = {}

    def pin(path):
        path = Path(path)
        payload = path.read_bytes()
        inputs[str(path)] = hashlib.sha256(payload).hexdigest()
        return json.loads(payload)

    session = pin(root / 'session.json')
    row = pin(root / 'results/resident_b1_c16384_a0_pilot_stock.json')
    data = pin(row['run'])
    hf = pin(root / 'results/resident_pilot_hf.json')
    assert strict_reference_record(hf, inputs[row['run']])
    expected = data['cases'][0]['trials'][0]['output_ids']
    assert len(expected) == 1 and len(expected[0]) == 64
    assert valid_tokens(data, expected)
    assert row['gpu_uuid'] == session['gpu_uuid']
    assert row['source_identity'] == session['frozen_source_identity']
    for arm in (hf, hf['static_cache_gate']):
        assert len(arm['warmups']) == len(arm['trials']) == 3
        assert all(t['output_ids'] == expected for t in arm['warmups'] + arm['trials'])
    provenance = verified_process(root, 'resident_pilot_hf', 'hf_full_reference.py', session)
    for key in ('process', 'monitor', 'log', 'entry_snapshot', 'idle_check'):
        path = Path(provenance[key])
        inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    adapter = root / 'environment/source_snapshots' / (hf['static_cache_gate']['adapter_sha256'] + '.py')
    inputs[str(adapter)] = hashlib.sha256(adapter.read_bytes()).hexdigest()
    assert inputs[str(adapter)] == hf['static_cache_gate']['adapter_sha256']
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest for p, digest in inputs.items())
    result = {
        'observed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'job_id': '16312781', 'context': 16384, 'batch': 1,
        'gpu_uuid': session['gpu_uuid'], 'NUM': session['frozen_source_identity'],
        'strict_dual_HF_independently_passed': True,
        'output_tokens': 64, 'warmups_per_HF_route': 3, 'trials_per_HF_route': 3,
        'provenance': provenance, 'input_sha256': inputs,
        'all_inputs_unchanged': True,
        'scope': 'Exact full-length reference gate for the conditioned eager pilot only. No clean timing, complete SM curve, threshold, physical traffic, energy or serving qualification.'}
    destination = Path(__file__).parent / 'results/resident_16k_HF_verification_16312781.json'
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('provenance', 'input_sha256')}))


if __name__ == '__main__':
    verify()
