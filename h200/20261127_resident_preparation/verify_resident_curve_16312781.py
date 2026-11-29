"""Reproduce closed R16 acquisitions without writing to coordinator-owned files."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import statistics
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts'))
from h200_priority_campaign import analyze_curve, valid_tokens
from h200_clock_conditioning_pilot import conditioning_gate
from h200_review_native_model import verified_process
from shoreline_campaign import clock_qualification


def verify(count):
    root = REPO / 'h200/20261129_job16312781_priority/gpu0'
    prep = Path(__file__).parent
    inputs = {}

    def pin(path):
        path = Path(path)
        payload = path.read_bytes()
        inputs[str(path)] = hashlib.sha256(payload).hexdigest()
        return path

    def load(path):
        return json.loads(pin(path).read_text())

    for name, gate in [('resident_16k_HF_verification_16312781.json', 'strict_dual_HF_independently_passed'),
                       ('resident_16k_full_placement_gate_16312781.json', 'actual_decoder_placement_independently_reproduced')]:
        certificate = load(prep / 'results' / name)
        assert certificate[gate]
        for path, digest in certificate['input_sha256'].items():
            pin(path)
            assert inputs[path] == digest
    session = load(root / 'session.json')
    hf = load(root / 'results/resident_pilot_hf.json')
    expected = hf['trials'][0]['output_ids']
    rows = []
    drifts = []
    for acquisition in range(count):
        label = f'resident_b1_c16384_a{acquisition}'
        provenance = verified_process(root, label, 'h200_resident_sweep.py', session)
        for key in ('process', 'monitor', 'log', 'entry_snapshot', 'idle_check'):
            pin(provenance[key])
        manifest = load(root / 'runs' / label / 'resident_sweep.json')
        assert manifest['status'] == 'complete' and len(manifest['conditions']) == 9
        selected = []
        for name, condition in manifest['conditions'].items():
            row = load(root / 'results' / (label + '_' + name + '.json'))
            data = load(row['run'])
            assert inputs[row['run']] == row['run_sha256']
            assert row['status'] == 'complete' and not row['pilot']
            assert row['source_identity'] == session['frozen_source_identity']
            assert row['gpu_uuid'] == session['gpu_uuid']
            assert row['sm_grant_matches_requested_scope']
            assert valid_tokens(data, expected) and conditioning_gate(data, True, 10)
            assert len(condition['warmups']) == 3
            assert all(t['output_ids'] == expected for t in condition['warmups'])
            assert conditioning_gate({'config': data['config'], 'cases': [{'trials': condition['warmups']}]}, True, 3)
            trials = data['cases'][0]['trials']
            assert len(trials) == 10 and all(t['decode_iterations'] == 63 for t in trials)
            assert data['config']['seed'] == 20261013 and data['config']['generated_tokens'] == 64
            assert data['config']['precision'].lower() in ('bf16', 'bfloat16')
            assert row['step_ms'] == [t['wall_ms'] / 63 for t in trials]
            assert row['gpu_event_step_ms'] == [t['cuda_event_ms'] / 63 for t in trials]
            clock = clock_qualification(data, provenance['monitor'])
            assert row['clock'] == clock and row['qualified'] == clock['passed']
            selected.append(row)
        assert len(selected) == 9 and sum(r['stock'] for r in selected) == 1
        controls = [statistics.median(r['step_ms']) for r in selected if not r['stock'] and r['fraction'] == 1.]
        assert len(controls) == 3
        drifts.append({'acquisition': acquisition, 'full_Green_control_medians_ms': controls,
                       'max_min_ratio': max(controls) / min(controls),
                       'scope': 'Retrospective drift diagnostic; original acceptance rule unchanged.'})
        rows.extend(selected)
    curve = None
    if count == 3:
        for path in sorted((root / 'results').glob('resident_b1_c16384_a0_proof_*.json')):
            rows.append(load(path))
        observer = prep / 'resident_curve_reproduction_16312781_a3'
        for folder in ('results', 'analysis'):
            (observer / folder).mkdir(parents=True, exist_ok=True)
        curve = analyze_curve(observer, rows, 'eager', batch=1, context=16384)
        parent = load(root / 'results/curve_eager_b1_c16384.json')
        assert all(parent[k] == value for k, value in curve.items() if k != 'scope')
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest for p, digest in inputs.items())
    result = {'observed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'job_id': '16312781', 'batch': 1, 'context': 16384,
              'gpu_uuid': session['gpu_uuid'], 'NUM': session['frozen_source_identity'],
              'complete_acquisitions_verified': count, 'timed_requests': count * 90,
              'pure_decode_ticks': count * 5670,
              'individual_clock_passes': sum(r['qualified'] for r in rows if not r['pilot']),
              'qualified_complete_curve': curve['complete_qualified_curve'] if curve else False,
              'thresholds': curve['thresholds'] if curve else None,
              'full_Green_reference_drift': drifts,
              'input_sha256': inputs, 'all_inputs_unchanged': True,
              'scope': 'Conditioned resident eager decode only. Complete qualification requires all three acquisitions and pooled curve gates. No optimized restriction, ordinary TTFT, physical bandwidth, energy or serving claim.'}
    destination = prep / 'results' / f'resident_curve_verification_a{count}_16312781.json'
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'input_sha256'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--acquisitions', type=int, choices=(1, 2, 3), default=3)
    verify(parser.parse_args().acquisitions)
