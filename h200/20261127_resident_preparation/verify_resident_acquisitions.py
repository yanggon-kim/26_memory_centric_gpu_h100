"""Verify completed resident acquisitions using a separately reproduced placement certificate.

Reads coordinator-owned files without mutation; all outputs stay under preparation.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import statistics
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts'))
from h200_priority_campaign import analyze_curve, valid_tokens, case_conditioning_verified, sm_grant_matches_case
from h200_clock_conditioning_pilot import conditioning_gate
from h200_review_native_model import verified_process
from shoreline_campaign import clock_qualification


def verify(root, batch, context, count):
    root = root.resolve()
    prep = Path(__file__).parent
    inputs = {}

    def pin(path):
        path = Path(path)
        payload = path.read_bytes()
        inputs[str(path)] = hashlib.sha256(payload).hexdigest()
        return path

    def load(path):
        return json.loads(pin(path).read_text())

    session = load(root / 'session.json')
    job = session['slurm_job_id']
    observer_numpy = None
    if count == 3:
        assert Path(sys.prefix).resolve() == Path(session['python']).parent.parent.resolve(), 'Full bootstrap reproduction requires the measurement Python/NumPy environment; no tolerance or scientific gate change'
        import numpy as np
        observer_numpy = np.__version__
        runtime_snapshot = root.parent / 'environment/runtime.txt'
        if runtime_snapshot.exists():
            versions = [line.split('==',1)[1] for line in pin(runtime_snapshot).read_text().splitlines() if line.lower().startswith('numpy==')]
            assert versions == [observer_numpy], 'NumPy version differs from original allocated runtime snapshot'

    certificate_path = prep / 'results' / f'combined_placement_verification_{job}_{root.name}_b{batch}_c{context}.json'
    certificate = load(certificate_path)
    assert certificate['seven_actual_decoder_proofs_and_dual_HF_independently_reproduced']
    assert (certificate['job_id'],certificate['batch'],certificate['context'],certificate['gpu_uuid'],certificate['NUM']) == (job,batch,context,session['gpu_uuid'],session['frozen_source_identity'])
    for path,digest in certificate['input_sha256'].items():
        pin(path)
        assert inputs[path] == digest
    hf = load(root / 'results/resident_pilot_hf.json')
    expected = hf['trials'][0]['output_ids']
    rows = []
    drifts = []
    for acquisition in range(count):
        label = f'resident_b{batch}_c{context}_a{acquisition}'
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
            assert (row['batch'],row['context'],row['acquisition']) == (batch,context,acquisition)
            assert row['sm_grant_matches_requested_scope'] and sm_grant_matches_case(row['stock'],row['fraction'],row['actual_sm_count'],row['physical_sm_count'])
            assert data['cases'][0]['prompt_ids'] == hf['prompt_ids']
            assert data['config']['model_revision'] == '5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
            assert case_conditioning_verified(data, True, 10)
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
        assert manifest['condition_order'] == ['stock','green132','green112','green96','green132_interleaved','green80','green56','green40','green132_end']
        assert {r['actual_sm_count'] for r in selected} == {132,112,96,80,56,40}
        controls = [statistics.median(r['step_ms']) for r in selected if not r['stock'] and r['fraction'] == 1.]
        assert len(controls) == 3
        drifts.append({'acquisition': acquisition, 'full_Green_control_medians_ms': controls,
                       'max_min_ratio': max(controls) / min(controls),
                       'scope': 'Retrospective drift diagnostic; original acceptance rule unchanged.'})
        rows.extend(selected)
    curve = None
    if count == 3:
        for path in sorted((root / 'results').glob(f'resident_b{batch}_c{context}_a0_proof_*.json')):
            rows.append(load(path))
        observer = prep / f'resident_curve_reproduction_{job}_{root.name}_b{batch}_c{context}_a3'
        for folder in ('results', 'analysis'):
            (observer / folder).mkdir(parents=True, exist_ok=True)
        curve = analyze_curve(observer, rows, 'eager', batch=batch, context=context)
        parent = load(root / 'results' / f'curve_eager_b{batch}_c{context}.json')
        assert all(parent[k] == value for k, value in curve.items() if k != 'scope')
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest for p, digest in inputs.items())
    result = {'observed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'job_id': job, 'batch': batch, 'context': context,
              'gpu_uuid': session['gpu_uuid'], 'NUM': session['frozen_source_identity'],
              'observer_python':sys.executable, 'observer_numpy':observer_numpy,
              'complete_acquisitions_verified': count, 'timed_requests': count * 90,
              'pure_decode_ticks': count * 5670,
              'individual_clock_passes': sum(r['qualified'] for r in rows if not r['pilot']),
              'qualified_complete_curve': curve['complete_qualified_curve'] if curve else False,
              'thresholds': curve['thresholds'] if curve else None,
              'full_Green_reference_drift': drifts,
              'input_sha256': inputs, 'all_inputs_unchanged': True,
              'scope': 'Conditioned resident eager decode only. Complete qualification requires all three acquisitions and pooled curve gates. No optimized restriction, ordinary TTFT, physical bandwidth, energy or serving claim.'}
    destination = prep / 'results' / f'resident_curve_verification_a{count}_{job}_{root.name}_b{batch}_c{context}.json'
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'input_sha256'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--acquisitions', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--batch',type=int,required=True)
    parser.add_argument('--context',type=int,required=True)
    args=parser.parse_args()
    verify(args.root,args.batch,args.context,args.acquisitions)
