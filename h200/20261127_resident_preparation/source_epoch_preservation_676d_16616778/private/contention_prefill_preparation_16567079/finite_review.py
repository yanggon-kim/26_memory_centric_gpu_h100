"""Read-only finite-policy evidence review, with explicit instrumented scope."""
import json
import math
from pathlib import Path

from h200_priority_campaign import load, sha, valid_tokens
from h200_serving_trace import make_trace, trial_seed, summarize
from h200_review_serving_pilot import check_requests, check_schedule, POLICIES


def expected_combinations():
    return {(phase, number, policy) for phase, count in [('warmup', 3), ('judging', 10)]
            for number in range(count) for policy in POLICIES}


def clocks(traces, samples):
    values = {'sm_clock_mhz': [], 'memory_clock_mhz': []}
    for trace in traces:
        start, end = trace['start_unix_ns'], trace['end_unix_ns']
        assert type(start) is int and type(end) is int and start < end
        selected = [s for s in samples if start <= s['unix_ns'] <= end]
        assert selected, 'no interior clock/isolation sample in a judging trace'
        for sample in [trace['hardware_before'], trace['hardware_after'], *selected]:
            assert sample is not None, 'missing trace endpoint hardware'
            for name in values:
                value = sample[name]
                assert type(value) in (int, float) and math.isfinite(value) and value > 0
                values[name].append(value)
    extrema = {k: dict(minimum=min(v), maximum=max(v), ratio=max(v)/min(v), samples=len(v))
               for k, v in values.items()}
    return dict(passed=all(v['ratio'] <= 1.05 for v in extrema.values()), extrema=extrema,
                scope='Original5% envelope, every judging-trace endpoint and interior sample; idle/offered/drain intervals retained. No sample selection or rescaling.')


def review_acquisition(root, output, acquisition, expected):
    session = load(root / 'session.json')
    source = load(output / 'run.json')
    assert valid_tokens(source, [expected])
    assert source['classification'] == 'measured-real-GPU-instrumented'
    assert source['baseline_comparison_eligible'] is False
    assert source['hardware']['uuid'] == session['gpu_uuid']
    assert source['config']['seed'] == 20261013 and source['config']['precision'] == 'BF16'
    assert source['config']['model_revision'] == '5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
    assert source['engine_settings']['enable_prefix_caching'] is False
    label = 'P3a_finite_a' + str(acquisition)
    process_path = root / 'results/processes' / (label + '.json')
    process = load(process_path)
    assert process['status'] == 'complete' and not process['monitor']['failure']
    assert process['source_freeze_identity'] == session['frozen_source_identity']
    monitor_path = root / 'results/monitors' / (label + '.jsonl')
    samples = [json.loads(line) for line in monitor_path.read_text().splitlines()]
    manifest_path = output / 'serving_load.json'; manifest = load(manifest_path)
    assert manifest['protocol'] == 'finite_open_loop_policy_v2' and manifest['pilot'] is False
    assert manifest['status'] == 'captured_pending_CPU_and_intrusion_review'
    assert manifest['acquisition'] == acquisition and manifest['tokens'] == 64
    assert manifest['request_count'] == 12 and manifest['context'] == 4096 and manifest['rate'] == 2
    assert manifest['quantitative_qualified'] is False
    assert len(manifest['captures']) == 39
    assert {(r['phase'], r['trial'], r['policy']) for r in manifest['captures']} == expected_combinations()
    cleanup = load(output / 'cleanup.json'); assert cleanup['status'] == 'complete'
    judged = []; records = []
    for row in manifest['captures']:
        path = Path(row['path']); assert path.parent == output and sha(path) == row['sha256']
        data = load(path)
        assert row['status'] == data['status'] == 'finite_trace_exact_outputs_and_composition_passed'
        seed = trial_seed(acquisition, row['trial'], row['phase'])
        trace = make_trace(seed, 2.0, 12, row['phase'])
        assert data['trace'] == trace and trace['sha256'] == row['trace_sha256']
        check_requests(data['requests'], expected, trace['offered_s'])
        schedule = check_schedule(data, 4096, row['policy'], source['script_sha256'])
        assert data['slo'] == manifest['slo']
        summary = summarize(data['requests'], data['summary']['observation_wall_s'], data['slo'])
        assert summary == data['summary'] and summary['all_requests_completed']
        assert summary['steady_state_demonstrated'] is False
        assert data['clean_serving_qualified'] is False and data['primary_J_per_token'] is None
        records.append(dict(phase=row['phase'], trial=row['trial'], policy=row['policy'],
                            path=str(path), sha256=sha(path), summary=summary, **schedule))
        if row['phase'] == 'judging': judged.append(data)
    clock = clocks(judged, samples)
    return dict(status='finite_acquisition_accounting_verified', acquisition=acquisition,
                gpu_uuid=session['gpu_uuid'], source_identity=session['frozen_source_identity'],
                run=str(output/'run.json'), run_sha256=sha(output/'run.json'),
                process_sha256=sha(process_path), monitor_sha256=sha(monitor_path),
                manifest_sha256=sha(manifest_path), traces=records, clock=clock,
                clock_gate_passed=clock['passed'], quantitative_performance_qualified=False,
                ordinary_serving_or_SLO_qualified=False, decoder_step_latency_ms=None,
                primary_J_per_token=None)
