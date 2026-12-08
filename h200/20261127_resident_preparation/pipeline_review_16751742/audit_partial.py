"""Audit the actual terminal R39 failures; no performance qualification."""
import datetime as dt
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
NUM = '7d5601a599ae11339fdbb95b79aa12c317ed4602a2598b1596e785f0a6fcb6a9'


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    terminal_path = PREP / 'allocation_closeout_16751742/results/partial_terminal_check.json'
    terminal = load(terminal_path)
    assert terminal['status'] == 'terminal_partial_disposition_archives_verified'
    assert len(terminal['archives']) == 3 and terminal['local_campaign_writers'] == []
    preserved_path = PREP / 'source_epoch_preservation_7d56_16751742/results/preservation.json'
    preserved = load(preserved_path)
    assert preserved['numerical_identity'] == NUM
    assert (preserved['numerical_files'], preserved['private_files']) == (331, 22)
    for item in preserved['records']:
        path = preserved_path.parents[1] / item['preserved']
        assert sha(path) == item['sha256']
    parent = REPO / 'h200/20261207_job16751742_paired_pipeline'
    admission = load(parent / 'environment/admission.json')
    assert admission['numerical_source_identity'] == NUM
    assert len(set(admission['uuid_roles'].values())) == 2
    cases = {}
    evidence = [terminal_path, preserved_path, parent / 'environment/admission.json']
    for kind, suffix, label, limit in (
        ('model_clock', 'model_phase', 'stock_model_phase_a0', 480),
        ('prefill_budget', 'c8192_chunk1024', 'P4a_prefill_c8192_a0_whole', 600),
    ):
        root = parent.with_name(parent.name + '_' + kind) / suffix
        process_path = root / 'results/processes' / (label + '.json')
        process = load(process_path)
        assert process['status'] == 'timeout' and process['exit_code'] == -15
        assert process['timeout_s'] == limit and process['elapsed_s'] >= limit
        assert process['source_freeze_identity'] == NUM
        assert process['monitor']['failure'] is None
        assert admission['uuid_roles'][kind] in process['command']
        log = root / process['log']
        log_matches = sha(log) == process['log_sha256']
        # This is an audit of rejected artifacts. Preserve the actual NCU
        # timeout log discrepancy; never treat it as a passing provenance gate.
        assert log_matches is (kind == 'model_clock')
        evidence += [process_path, log, root / 'results/worker_outcome.json']
        cases[kind] = dict(root=str(root.relative_to(REPO)), status='timeout',
            elapsed_s=process['elapsed_s'], timeout_s=limit,
            gpu_uuid=admission['uuid_roles'][kind], monitor_failure=None,
            log_tail=log.read_text(errors='replace').splitlines()[-6:],
            process_log_hash_matches=log_matches,
            declared_log_sha256=process['log_sha256'], sealed_log_sha256=sha(log))
        if kind == 'model_clock':
            ledger_path = root / 'runs' / label / 'model_prefill_clock.json'
            run_path = root / 'runs' / label / 'run.json'
            ledger, run = load(ledger_path), load(run_path)
            assert ledger['status'] == 'running' and ledger['records'] == []
            assert run['status'] == 'running' and run['cases'] == []
            assert 'engine_client_class' not in run
            evidence += [ledger_path, run_path]
            cases[kind].update(recorded_trials=0,
                conclusion='No conditioning trial or clock gate was reached; startup timeout, not clock rejection')
        else:
            arm_path = root / 'results' / (label + '.json')
            arm = load(arm_path)
            assert arm['status'] == 'failed_counter_or_replay'
            assert arm['ranges'] == {} and arm['replays']['passed'] is False
            assert arm['counter_reader_error'] == "ValueError('NCU CSV header missing')"
            report = Path(arm['report'])
            assert sha(report) == arm['report_sha256']
            passes = arm['replays']['passes']
            assert len(passes) == 1 and passes[0]['passed'] is False
            publication = Path(passes[0]['publication'])
            assert sha(publication) == passes[0]['publication_sha256']
            assert load(publication)['status'] == 'running'
            evidence += [arm_path, report, publication, root / 'results/prefill_traffic.json']
            cases[kind].update(usable_counter_ranges=0, completed_acquisition_pairs=0,
                conclusion='Incomplete first replay and unusable counter report; no physical traffic comparison')
    result = dict(status='terminal_partial_failures_audited',
        checked_utc=dt.datetime.now(dt.timezone.utc).isoformat(), job_id='16751742',
        numerical_identity=NUM, cases=cases,
        evidence_sha256={str(p.relative_to(REPO)): sha(p) for p in evidence},
        review_source_sha256=sha(Path(__file__)), performance_qualified=False,
        serving_qualified=False, physical_traffic_qualified=False,
        smoke_reference_scope='Controller successes retained; this failure audit does not independently qualify them',
        cause='Unresolved; both stalled around optimized engine initialization during overlapping NCU execution',
        inference='Concurrent-profiler interaction is a hypothesis, not an established cause',
        artifact_limitation='NCU shutdown log bytes differ from supervisor log hash; final bytes retained by strict archive. No passing process-provenance gate claimed.',
        next='Publish partial evidence; bounded serialized startup diagnostic with stage timestamps and stack dumps before any retry')
    with (HERE / 'results/partial_failure_audit.json').open('x') as stream:
        json.dump(result, stream, indent=2); stream.write('\n')
    print(json.dumps(dict(status=result['status'], cases=list(cases), qualified=False)))


if __name__ == '__main__':
    main()
