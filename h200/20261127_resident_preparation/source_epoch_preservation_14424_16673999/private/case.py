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
from publication import publish, journal


def admit(worker, seconds):
    available = worker.hs.verify_allocation()['effective_launch_cutoff_unix_s'] - time.time()
    assert available >= seconds + 60, 'complete case bound plus closeout margin does not fit'


def execute(worker, label, entry, arguments, limit=660):
    admit(worker, limit)
    result = worker.execute(label, [worker.py, worker.script / entry, *arguments], timeout=limit)
    assert result['status'] == 'complete', label + ' supervised process failed'
    return result


def competition(worker, context):
    from shoreline_timeline import read, competition_gate
    from shoreline_campaign import clock_qualification
    root = worker.root
    proof = root / 'runs/native_split80'
    execute(worker, 'native_split80', 'h200_competition_thread_probe.py',
            ['--gpu-uuid', worker.uuid, '--output', proof], 240)
    assert load(proof / 'thread_binding_probe.json')['status'] == 'initialized_worker_native_thread_probe_passed'
    allocation = load(proof / 'disjoint_allocation.json')
    assert allocation['returned_group_sm_count'] == 80
    rows = []
    expected = None
    for treatment in ('idle', 'memory100', 'arithmetic100'):
        label = 'P2b_pilot_' + treatment
        output = root / 'runs' / label
        original_cfg = config(root, 'eager', context, 3, 1)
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
        journal(root, 'H200 32B contention: preserve ' + treatment + ' actual placement/overlap pilot')
        if not clock['passed']:
            limitation(root, 'P2b_pilot_clock', 'Original 5% clock envelope failed; no unchanged retry or quantitative expansion',
                       'results/contention_pilot.json', 'Bounded current-source disjoint80SM pilot with actual kernel placement/overlap and full64 correctness',
                       'Retain failed clocks and advance eligible independent work; distinct mechanism required before another cohort')
            return dict(status='contention_pilot_clock_rejected', performance_qualified=False)
    write(root / 'results/contention_pilot.json', dict(status='three_treatment_GPU_pilot_passed',
          rows=rows, quantitative_performance_qualified=False, physical_HBM_bytes=None,
          next_required='Measured-dose source-specific full3x10 cohort and short/long/mixed shapes; pilot is not quantitative evidence'))
    return clean_comparison(worker, context, expected, allocation)


def treatment_order(acquisition):
    assert acquisition in range(3)
    return (('idle','memory100','arithmetic100'),
            ('arithmetic100','idle','memory100'),
            ('memory100','arithmetic100','idle'))[acquisition]


def clean_comparison(worker, context, expected, native):
    from h200_priority_campaign import case_conditioning_verified
    from shoreline_campaign import clock_qualification
    root=worker.root
    original=config(root,'eager',context,10,1)
    settings=load(original)
    settings['decode_conditioning']=dict(protocol='memory_settle_v3',seconds=1.0,
        buffer_bytes=256*1024**2,scope='conditioned_decode_only')
    cfg=original.with_name(original.stem+'_memory_settle_v3.json');write(cfg,settings)
    rows=[]
    for acquisition in range(3):
        for treatment in treatment_order(acquisition):
            admit(worker,900)
            label=f'P2b_clean_a{acquisition}_{treatment}'
            output=root/'runs'/label
            proc=worker.execute(label,[worker.py,worker.script/'shoreline_competition_v3.py',
                '--gpu-uuid',worker.uuid,'--output',output,'--decoder-sms','80','--config',cfg,
                '--treatment',treatment,'--generated-tokens','64'],timeout=660)
            assert proc['status']=='complete',label+' supervised process failed'
            run=output/'run.json';data=load(run)
            assert valid_tokens(data,expected) and case_conditioning_verified(data,True,10)
            trials=data['cases'][0]['trials'];assert len(trials)==10
            placement=load(output/'disjoint_allocation.json')
            assert placement['decoder']['actual_sm_count']==80
            assert placement['competitor']['actual_sm_count']==52
            assert placement['observed_smids']==native['observed_smids']
            assert all(t['competition']['errors']==[] for t in trials)
            if treatment!='idle':assert all(t['competition']['active_gpu_ms']>0 for t in trials)
            clock=clock_qualification(data,proc['monitor']['source'])
            row=dict(acquisition=acquisition,treatment=treatment,run=str(run),run_sha256=sha(run),
                source_identity=worker.settings['frozen_source_identity'],gpu_uuid=worker.uuid,
                clock=clock,actual_decoder_sms=80,actual_competitor_sms=52,
                step_ms=[t['wall_ms']/t['decode_iterations'] for t in trials],
                gpu_event_step_ms=[t['cuda_event_ms']/t['decode_iterations'] for t in trials],
                performance_qualified=False)
            rows.append(row)
            complete=len(rows)==9 and all(r['clock']['passed'] for r in rows)
            write(root/'results/clean_comparison.json',dict(
                status='complete_3x3x10_capture_pending_external_review' if complete else 'partial_capture',
                rows=rows,context=context,performance_qualified=False,
                scope='Same UUID/source eager32B BF16 full64,80 decoder/52 competitor SMs; three independent acquisitions per treatment and ten timed trials. Matched NSYS placement/overlap pilot is separate. Useful competitor payload is not physical HBM bytes; clean step latency is not end-to-end goodput or calibrated energy.'))
            if not clock['passed']:
                limitation(root,label,'Original5% clock gate rejected; stop unchanged expansion',
                    'results/clean_comparison.json','Preserve full3x10 design and every observed trial',
                    'Independent terminal review before a distinct versioned remedy; no favorable retry')
            with (root/'analysis/report.md').open('a') as stream:
                stream.write('\n'+label+': ten timed trials retained; clock passed='+str(clock['passed'])+'. Clean step timing pending independent review; no goodput or physical HBM claim. Evidence: results/clean_comparison.json.\n')
            journal(root,'H200 owned contention: preserve complete clean acquisition arm')
            if not clock['passed']:return dict(status='contention_clean_clock_rejected',performance_qualified=False)
    return dict(status='contention_clean_3x3x10_complete_pending_external_review',performance_qualified=False)


from prefill_traffic import capture as prefill_traffic


def main(args):
    worker = Worker(args.root, args.root / 'session.json')
    from h200_resident_campaign import build_environment
    build_environment(worker)
    outcome = dict(status='preparing', performance_qualified=False)
    try:
        execute(worker, 'inventory', 'inventory.py', ['--gpu-uuid', worker.uuid,
                '--check-cuda', '--output', args.root / 'environment/inventory.json'], 180)
        outcome = competition(worker,args.context) if args.kind == 'competition' else prefill_traffic(worker,args.context)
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
    parser.add_argument('--context',type=int,required=True)
    parser.add_argument('--kind', choices=('competition', 'prefill_traffic'), required=True)
    main(parser.parse_args())
