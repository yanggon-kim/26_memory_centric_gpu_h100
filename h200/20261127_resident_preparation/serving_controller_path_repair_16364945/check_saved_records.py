"""Check saved records without changing the failed original producer gate."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO / 'scripts'))
from h200_priority_campaign import load, valid_tokens, strict_reference_record
from h200_review_serving_pilot import check_requests, check_schedule, POLICIES
from h200_serving_trace import make_trace, trial_seed, summarize


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    source_path = ROOT / 'runs/P3a_openloop_development_pilot/run.json'
    source = load(source_path)
    assert valid_tokens(source)
    assert source['classification'] == 'measured-real-GPU-instrumented'
    assert source['baseline_comparison_eligible'] is False
    original_path = ROOT / 'results/processes/P3a_openloop_development_pilot.json'
    original = load(original_path)
    assert original['status'] == 'failed' and original['exit_code'] == 1
    assert not original['monitor']['failure']
    reference_path = ROOT / 'results/P3a_instrumented_recovery_hf.json'
    assert strict_reference_record(load(reference_path), sha(source_path))
    hf_process = load(ROOT / 'results/processes/P3a_instrumented_recovery_hf.json')
    assert hf_process['status'] == 'complete' and not hf_process['monitor']['failure']
    session = load(ROOT / 'session.json')
    assert original['source_freeze_identity'] == hf_process['source_freeze_identity'] == session['frozen_source_identity']
    assert load(source_path.parent / 'cleanup.json')['status'] == 'complete'
    expected = source['cases'][0]['trials'][0]['output_ids'][0]
    context = source['cases'][0]['context_length']
    assert context == 4096 and source['config']['precision'] == 'BF16'
    assert source['config']['seed'] == 20261013
    assert source['engine_settings']['enable_prefix_caching'] is False
    manifest_path = source_path.parent / 'serving_load.json'
    manifest = load(manifest_path)
    assert manifest['status'] == 'captured_pending_CPU_and_intrusion_review'
    assert manifest['fresh_functional_policy_gate']['status'] == 'three_functional_policies_passed'
    assert len(manifest['captures']) == 18 and manifest['request_count'] == 12
    for path, policy in zip(manifest['fresh_functional_policy_gate']['paths'], POLICIES):
        data = load(path)
        assert data['status'] == 'functional_policy_and_exact_outputs_passed'
        check_requests(data['requests'], expected, [0., .01, .02])
        check_schedule(data, context, policy, source['script_sha256'])
    checked = []
    for row in manifest['captures']:
        path = Path(row['path'])
        assert sha(path) == row['sha256']
        data = load(path)
        assert data['status'] == 'finite_trace_exact_outputs_and_composition_passed'
        phase = 'warmup' if row['phase'] == 'warmup' else 'functional'
        seed = trial_seed(0, row['trial'], 'warmup' if phase == 'warmup' else 'development')
        trace = make_trace(seed, manifest['rate'], 12, phase)
        assert data['trace'] == trace and trace['sha256'] == row['trace_sha256']
        check_requests(data['requests'], expected, trace['offered_s'])
        accounting = check_schedule(data, context, row['policy'], source['script_sha256'])
        assert data['summary'] == summarize(data['requests'], data['summary']['observation_wall_s'], data['slo'])
        assert data['summary']['all_requests_completed']
        assert data['clean_serving_qualified'] is False and data['primary_J_per_token'] is None
        checked.append(dict(path=str(path), sha256=sha(path), policy=row['policy'], phase=row['phase'], **accounting))
    result = dict(status='saved_records_and_independent_HF_consistent_original_producer_gate_failed',
        functional_records_checked=True, original_producer_gate_passed=False,
        functional_evidence_valid=False, quantitative_qualified=False, serving_qualified=False,
        source_run_sha256=sha(source_path), original_process_sha256=sha(original_path),
        independent_HF_sha256=sha(reference_path), checker_sha256=sha(Path(__file__)),
        canonical_checker_sha256=sha(REPO / 'scripts/h200_review_serving_pilot.py'),
        source_identity=session['frozen_source_identity'], gpu_uuid=session['gpu_uuid'],
        checked_development_and_warmup_traces=len(checked), records=checked,
        scope='All18 instrumented records retain exact outputs, original arrivals, scheduler/query accounting and separate GPU-event/host-step/end-to-end summary fields. Original postclassification failure/exit1 and blocked disposition are unchanged. This diagnostic does not satisfy the successful-producer gate or qualify serving, SLOs, clean timing, independent-acquisition comparisons or energy.')
    output = ROOT / 'results/saved_records_continuity_review.json'
    assert not output.exists()
    output.write_text(json.dumps(result, indent=2) + '\n')
    print('Checked18 saved traces and independentHF; original producer gate remains failed', flush=True)


if __name__ == '__main__':
    main()
