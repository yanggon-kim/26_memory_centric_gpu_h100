"""Read completed R16 GPU1 context bundles; reproduce acceptance or rejection without modifying parent files."""
import datetime
import json
from pathlib import Path
import statistics
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts'))
from h200_priority_campaign import load, sha, valid_tokens, strict_reference_record, case_conditioning_verified
from h200_review_native_model import verified_process
from shoreline_campaign import clock_qualification
from shoreline_statistics import hierarchical_interval
from shoreline_timeline import read


def verify(context):
    root = REPO / 'h200/20261129_job16312781_priority/gpu1'
    inputs = {}

    def pin(path):
        path = Path(path)
        inputs[str(path)] = sha(path)
        return path

    def provenance(label, entry, session):
        result = verified_process(root, label, entry, session)
        for key in ('process', 'monitor', 'log', 'entry_snapshot', 'idle_check'):
            pin(result[key])
        return result

    session = load(pin(root / 'session.json'))
    summary = load(pin(root / f'results/full_graph_b1_c{context}.json'))
    proof_paths = list((root / 'results').glob(f'graph_b1_c{context}_stock_f100_a0_proof_resident_followup*.json'))
    assert len(proof_paths) == 1
    proof = load(pin(proof_paths[0]))
    assert proof['qualified'] and proof['placement_passed'] and proof['actual_sm_count'] == 132
    proof_data = load(pin(proof['run']))
    expected = proof_data['cases'][0]['trials'][0]['output_ids']
    assert len(expected) == 1 and len(expected[0]) == 64
    assert valid_tokens(proof_data, expected)
    provenance(proof['id'], 'shoreline_restricted_decode.py', session)
    export = load(pin(root / 'results/processes' / (proof['id'] + '_export.json')))
    assert export['status'] == 'complete' and export['exit_code'] == 0
    assert export['source_freeze_identity'] == session['frozen_source_identity']
    assert sha(pin(root / 'logs' / (proof['id'] + '_export.log'))) == export['log_sha256']
    db = pin(root / 'profiles' / (proof['id'] + '.sqlite'))
    timeline = read(db, 0)
    assert timeline == proof['timeline'] and timeline['restriction_passed']
    assert all(w['graph_kernel_count'] > 0 and w['green_context_ids'] == [0] for w in timeline['windows'])
    hf = load(pin(root / f'results/full_graph_c{context}_hf.json'))
    assert strict_reference_record(hf, sha(Path(proof['run'])))
    hf_process = provenance(f'full_graph_c{context}_hf', 'hf_full_reference.py', session)
    static = hf['static_cache_gate']
    snapshot = pin(root / 'environment/source_snapshots' / (static['adapter_sha256'] + '.py'))
    assert sha(snapshot) == static['adapter_sha256']
    for arm in (hf, static):
        assert len(arm['warmups']) == len(arm['trials']) == 3
        assert all(r['output_ids'] == expected for r in arm['warmups'] + arm['trials'])
    rows = []
    for label in summary['sources']:
        row = load(pin(root / 'results' / (label + '.json')))
        assert row['status'] == 'complete' and not row['pilot'] and row['actual_sm_count'] == 132
        assert row['gpu_uuid'] == session['gpu_uuid'] and row['source_identity'] == session['frozen_source_identity']
        run_path = pin(row['run'])
        assert sha(run_path) == row['run_sha256']
        data = load(run_path)
        assert valid_tokens(data, expected) and case_conditioning_verified(data, True, 10)
        assert len(data['cases'][0]['warmup_output_ids']) == 3
        trials = data['cases'][0]['trials']
        assert len(trials) == 10 and all(t['decode_iterations'] == 63 for t in trials)
        assert all(o == expected for o in data['cases'][0]['warmup_output_ids'])
        assert sha(pin(row['config_path'])) == row['case_config_sha256']
        proc = provenance(label, 'shoreline_restricted_decode.py', session)
        clock = clock_qualification(data, proc['monitor'])
        assert clock == row['clock']
        assert row['qualified'] == clock['passed']
        assert row['step_ms'] == [t['wall_ms'] / 63 for t in trials]
        assert row['gpu_event_step_ms'] == [t['cuda_event_ms'] / 63 for t in trials]
        rows.append(row)
    assert {r['acquisition'] for r in rows} == {0, 1, 2} and len(rows) == 3
    pooled = {m: max(r['clock']['clocks'][m]['maximum'] for r in rows) /
              min(r['clock']['clocks'][m]['minimum'] for r in rows)
              for m in ('sm_clock_mhz', 'memory_clock_mhz')}
    assert pooled == summary['pooled_clock_ratios']
    qualified = all(r['qualified'] for r in rows) and max(pooled.values()) <= 1.05
    assert summary['qualified_timing'] == qualified
    interval = hierarchical_interval([r['step_ms'] for r in rows]) if qualified else None
    assert interval == summary['latency_ms']
    assert [statistics.median(r['step_ms']) for r in rows] == summary['raw_acquisition_medians_ms']
    assert all(sha(Path(path)) == digest for path, digest in inputs.items())
    result = {'observed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'job_id': '16312781', 'context': context, 'batch': 1,
              'gpu_uuid': session['gpu_uuid'], 'NUM': session['frozen_source_identity'],
              'qualification_independently_reproduced': qualified,
              'qualification_status_independently_reproduced': True,
              'qualified_timing': qualified, 'timed_requests': 30,
              'pure_decode_ticks': 1890, 'latency_ms': interval, 'pooled_clocks': pooled,
              'provenance_HF': hf_process, 'acquisition_clock_gates': [r['clock'] for r in rows], 'placement_windows':
              [{k: w[k] for k in ('launches', 'graph_kernel_count', 'green_context_ids')} for w in timeline['windows']],
              'input_sha256': inputs, 'all_inputs_unchanged': True,
              'scope': 'Conditioned full-device graph decode only; private memory_settle_v3 changes cache history and adds untimed TTFT. No unconditioned latency, restricted threshold, HBM bandwidth, clean energy, or serving-goodput claim.'}
    dest = Path(__file__).parent / 'results' / f'full_context_c{context}_verification_16312781.json'
    dest.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('input_sha256', 'provenance_HF')}))


if __name__ == '__main__':
    verify(int(sys.argv[1]))
