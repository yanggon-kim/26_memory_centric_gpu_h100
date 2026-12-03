"""Owned independent GPU cases: bounded contention proof or finite policy comparison."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import sys
import time
import traceback

REPO = next(p for p in Path(__file__).resolve().parents if (p / '.git').is_dir())
sys.path.insert(0, str(REPO / 'scripts'))
from h200_priority_campaign import Worker, config, load, write, sha, publish, limitation, valid_tokens


def admit(worker, seconds):
    available = worker.hs.verify_allocation()['effective_launch_cutoff_unix_s'] - time.time()
    assert available >= seconds + 60, 'complete case bound plus closeout margin does not fit'


def execute(worker, label, entry, arguments, limit=660):
    admit(worker, limit)
    result = worker.execute(label, [worker.py, worker.script / entry, *arguments], timeout=limit)
    assert result['status'] == 'complete', label + ' supervised process failed'
    return result


def competition(worker):
    from shoreline_timeline import read, competition_gate
    from shoreline_campaign import clock_qualification
    root = worker.root
    proof = root / 'runs/native_split80'
    execute(worker, 'native_split80', 'shoreline_competition_v3.py',
            ['--gpu-uuid', worker.uuid, '--output', proof, '--decoder-sms', '80', '--probe'], 240)
    allocation = load(proof / 'disjoint_allocation.json')
    assert allocation['returned_group_sm_count'] == 80
    rows = []
    expected = None
    for treatment in ('idle', 'memory100', 'arithmetic100'):
        label = 'P2b_pilot_' + treatment
        output = root / 'runs' / label
        original_cfg = config(root, 'eager', 4096, 3, 1)
        conditioned = load(original_cfg)
        conditioned['decode_conditioning'] = dict(protocol='memory_settle_v3', seconds=1.0,
            buffer_bytes=256*1024**2, scope='conditioned_decode_only')
        cfg = original_cfg.with_name(original_cfg.stem + '_memory_settle_v3.json')
        if cfg.exists():
            assert load(cfg) == conditioned
        else:
            write(cfg, conditioned)
        report = root / 'profiles' / label
        command = [worker.cuda / 'bin/nsys', 'profile', '--sample=none', '--cpuctxsw=none',
                   '--trace=cuda,nvtx', '--cuda-graph-trace=node', '--capture-range=cudaProfilerApi',
                   '--capture-range-end=stop', '--output=' + str(report), worker.py,
                   worker.script / 'shoreline_competition_v3.py', '--gpu-uuid', worker.uuid,
                   '--output', output, '--decoder-sms', '80', '--config', cfg,
                   '--treatment', treatment, '--generated-tokens', '64', '--external-profiler']
        admit(worker, 900)
        proc = worker.execute(label, command, timeout=660)
        assert proc['status'] == 'complete', treatment + ' contention pilot failed'
        run = output / 'run.json'; data = load(run)
        assert valid_tokens(data, expected)
        current = data['cases'][0]['trials'][0]['output_ids']
        if expected is None:
            expected = current
            assert worker.reference(str(run), label), 'fresh strict full64 reference failed'
        placement = load(output / 'disjoint_allocation.json')
        assert placement['decoder']['actual_sm_count'] == 80
        assert placement['observed_smids'] == allocation['observed_smids']
        database = report.with_suffix('.sqlite')
        export = worker.execute(label + '_export', [worker.cuda / 'bin/nsys', 'export',
            '--type=sqlite', '--output=' + str(database), report.with_suffix('.nsys-rep')],
            gpu=False, timeout=180)
        assert export['status'] == 'complete'
        timeline = read(database, placement['decoder']['green_context_id'] if treatment == 'idle' else None)
        placement_passed = (timeline['restriction_passed'] if treatment == 'idle'
                            else competition_gate(timeline, placement, True, True))
        assert placement_passed, 'actual decoder placement/competitor GPU overlap failed'
        clock = clock_qualification(data, root / 'results/monitors' / (label + '.jsonl'))
        trials = data['cases'][0]['trials']
        assert len(trials) == 3 and all(t['competition']['errors'] == [] for t in trials)
        if treatment != 'idle':
            assert all(t['competition']['active_gpu_ms'] > 0 for t in trials)
        row = dict(treatment=treatment, run=str(run), run_sha256=sha(run),
                   source_identity=worker.settings['frozen_source_identity'], gpu_uuid=worker.uuid,
                   placement_passed=True, timeline=timeline, clock=clock,
                   allocation_sha256=sha(output / 'disjoint_allocation.json'),
                   quantitative_performance_qualified=False)
        rows.append(row)
        write(root / 'results/contention_pilot.json', dict(status='partial_pilot', rows=rows,
              quantitative_performance_qualified=False, physical_HBM_bytes=None))
        publish(root, 'H200 32B contention: preserve ' + treatment + ' actual placement/overlap pilot')
        if not clock['passed']:
            limitation(root, 'P2b_pilot_clock', 'Original 5% clock envelope failed; no unchanged retry or quantitative expansion',
                       'results/contention_pilot.json', 'Bounded current-source disjoint80SM pilot with actual kernel placement/overlap and full64 correctness',
                       'Retain failed clocks and advance eligible independent work; distinct mechanism required before another cohort')
            return dict(status='contention_pilot_clock_rejected', performance_qualified=False)
    write(root / 'results/contention_pilot.json', dict(status='three_treatment_GPU_pilot_passed',
          rows=rows, quantitative_performance_qualified=False, physical_HBM_bytes=None,
          next_required='Measured-dose source-specific full3x10 cohort and short/long/mixed shapes; pilot is not quantitative evidence'))
    return dict(status='contention_GPU_pilot_passed_quant_pending', performance_qualified=False)


def serving(worker):
    from finite_review import review_acquisition
    root = worker.root
    cfg = config(root, 'graph', 4096, 3, 1)
    rows = []
    observed = []
    expected = None
    for acquisition in range(3):
        # Complete independent acquisition bounds derive from previous actual
        # producer cost. Never shorten the fixed three warmup/ten judging traces.
        limit = 1500 if not observed else max(900, min(2400, int(max(observed) * 1.5 + 120)))
        admit(worker, limit + 300)
        label = 'P3a_finite_a' + str(acquisition)
        output = root / 'runs' / label
        began = time.monotonic()
        proc = execute(worker, label, 'h200_serving_load.py',
            ['--config', cfg, '--gpu-uuid', worker.uuid, '--output', output,
             '--rate', '2', '--requests', '12', '--acquisition', str(acquisition),
             '--chunk-budget', '256', '--trace-timeout', '180'], limit)
        observed.append(time.monotonic() - began)
        source = output / 'run.json'; data = load(source)
        assert valid_tokens(data, expected)
        if expected is None:
            expected = data['cases'][0]['trials'][0]['output_ids']
            assert worker.reference(str(source), label), 'fresh full64 strict reference failed'
        reviewed = review_acquisition(worker.root, output, acquisition, expected[0])
        rows.append(reviewed)
        write(root / 'results/finite_policy_comparison.json', dict(
            status='complete_capture_pending_external_review' if len(rows) == 3 else 'partial_capture',
            acquisitions=rows, observed_producer_wall_s=observed,
            quantitative_performance_qualified=False, ordinary_serving_or_SLO_qualified=False,
            decoder_step_latency_ms=None, primary_J_per_token=None,
            scope='Instrumented finite12request B1/C4096/full64 policy traces only; host output/SLO and synchronized event scopes stay separate. No heldout201/202, tuning, steady-state or clean decode claim.'))
        publish(root, 'H200 finite policy comparison: acquisition' + str(acquisition) + ' exact trace/accounting/clock review')
        if not reviewed['clock_gate_passed']:
            limitation(root, 'P3a_finite_clock', 'Original 5% pooled clock envelope rejected finite policy traces; all traces retained',
                       'results/finite_policy_comparison.json', 'Independent complete3warm/10judging paired policy traces; strict full64 source/output/scheduler checks and raw clocks',
                       'No unchanged favorable-clock retry or clean serving inference; inspect rejection and advance another eligible case')
            return dict(status='finite_policy_clock_rejected', performance_qualified=False)
    return dict(status='finite_policy_complete_pending_independent_review', performance_qualified=False,
                independent_acquisitions=3, judging_traces_per_policy=30)


def main(args):
    worker = Worker(args.root, args.root / 'session.json')
    from h200_resident_campaign import build_environment
    build_environment(worker)
    outcome = dict(status='preparing', performance_qualified=False)
    try:
        execute(worker, 'inventory', 'inventory.py', ['--gpu-uuid', worker.uuid,
                '--check-cuda', '--output', args.root / 'environment/inventory.json'], 180)
        outcome = competition(worker) if args.kind == 'competition' else serving(worker)
    except BaseException as error:
        outcome.update(status='failed_or_partial', error=repr(error), traceback=traceback.format_exc())
        limitation(args.root, args.kind + '_controller', repr(error), 'results/worker_outcome.json; logs',
                   'Bounded owned independent case; original correctness/source/isolation/clock gates',
                   'Preserve all partials and inspect first failure at terminal boundary; no unchanged favorable retry')
        raise
    finally:
        write(args.root / 'results/worker_outcome.json', outcome)
        write(args.root / 'STATUS.json', outcome)
        publish(args.root, 'H200 independent ' + args.kind + ': final completed/blocked disposition')
        # Parent seals only after every child and its supervisor have stopped.


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--kind', choices=('competition', 'serving'), required=True)
    main(parser.parse_args())
