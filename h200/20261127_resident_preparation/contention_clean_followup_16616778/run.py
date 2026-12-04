"""Same-allocation, separate-root idle/memory timing capture after the R33 pilot."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
sys.path.insert(0, str(REPO / 'scripts'))
PREP = HERE.parent / 'contention_prefill_preparation_16567079'
sys.path.insert(0, str(PREP))
NUM = '676d8de21e951cc681d6b629203e12c90ed73767708bedde3ed8720860f0bba6'


def order(acquisition):
    assert acquisition in range(3)
    return ('memory100', 'idle') if acquisition == 1 else ('idle', 'memory100')


def ready(pilot, outcome, current, gpu_pids, child_live):
    assert pilot['status'] == 'three_treatment_GPU_pilot_passed'
    assert {r['treatment'] for r in pilot['rows']} == {'idle', 'memory100', 'arithmetic100'}
    assert len(pilot['rows']) == 3
    assert all(r['clock']['passed'] and r['placement_passed'] for r in pilot['rows'])
    assert outcome['status'] == 'contention_GPU_pilot_passed_quant_pending'
    assert current['status'] == 'idle' and not gpu_pids and not child_live


def main(args):
    from h200_priority_campaign import Worker, load, write, sha, publish, limitation, valid_tokens, strict_reference_record, case_conditioning_verified
    from h200_resident_campaign import build_environment
    from shoreline_campaign import clock_qualification
    from shoreline_timeline import read, competition_gate
    from thermal_guard import Guard
    old = load(args.source / 'session.json')
    assert old['slurm_job_id'] == os.environ['SLURM_JOB_ID'] == '16616778'
    assert old['expected_hostname'] == socket.gethostname() and os.getuid() == 3449576
    assert old['frozen_source_identity'] == NUM
    declaration = load(PREP / 'results/activation.json')
    actual = {str(p.relative_to(REPO)): sha(p) for folder in ('scripts', 'configs', 'patches')
              for p in (REPO / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
              and p.suffix in ('.py', '.sh', '.cu', '.json', '.txt', '.patch')}
    assert actual == declaration['numerical_files']
    assert hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest() == NUM
    for name, digest in declaration['orchestration_files'].items():
        assert sha(PREP / name) == digest
    import pynvml as nv
    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByUUID(old['gpu_uuid'])
        pids = [p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)]
    finally:
        nv.nvmlShutdown()
    parent = args.source.with_name(args.source.name[:-len('_competition')])
    children = load(parent / 'results/children.json')
    child = next(c for c in children if c['kind'] == 'competition')
    pilot = load(args.source / 'results/contention_pilot.json')
    ready(pilot, load(args.source / 'results/worker_outcome.json'),
          load(args.source / 'results/current_process.json'), pids, Path('/proc', str(child['pid'])).exists())
    expected = None
    proofs = []
    for row in pilot['rows']:
        run = Path(row['run']); assert sha(run) == row['run_sha256']
        data = load(run); assert valid_tokens(data, expected)
        expected = data['cases'][0]['trials'][0]['output_ids']
        placement = load(run.parent / 'disjoint_allocation.json')
        timeline = read(args.source / 'profiles' / ('P2b_pilot_' + row['treatment'] + '.sqlite'),
                        placement['decoder']['green_context_id'] if row['treatment'] == 'idle' else None)
        assert timeline == row['timeline']
        assert (timeline['restriction_passed'] if row['treatment'] == 'idle' else competition_gate(timeline, placement, True, True))
        assert clock_qualification(data, args.source / 'results/monitors' / ('P2b_pilot_' + row['treatment'] + '.jsonl')) == row['clock']
        proofs.append(dict(treatment=row['treatment'], run=str(run), run_sha256=sha(run), placement_sha256=sha(run.parent / 'disjoint_allocation.json')))
    anchor = args.source / 'runs/P2b_pilot_idle/run.json'
    reference = args.source / 'results/P2b_pilot_idle_hf.json'
    assert strict_reference_record(load(reference), sha(anchor))
    lock = (Path(old['workspace']) / 'producer.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    root = args.root.resolve(); root.mkdir(exist_ok=False)
    for folder in ('environment', 'results', 'logs', 'configs', 'runs', 'analysis', 'profiles'):
        (root / folder).mkdir()
    session = dict(old)
    session['workspace'] += '_clean_followup'
    Path(session['workspace']).mkdir(exist_ok=False)
    session['protocol'] = 'R33_idle_memory_clean_3acq_10trials_v1'
    session['orchestration_sha256'] = sha(Path(__file__))
    # Reuse the already immutable numerical tree; new measurements have a new root/workspace.
    write(root / 'session.json', session)
    scope = ('Three independent fresh-process acquisitions per idle/memory100 arm, ten timed trials and three warmups, '
             'Qwen32B BF16 eager B1/C4096/full64 at actual80 decoder/52 competitor SMs. '
             'Matched same-source/UUID NSYS pilot placement/overlap proofs are separate from these uninstrumented captures. '
             'Useful payload is not physical HBM traffic. No optimized restriction, causal bandwidth, goodput or primary energy claim. '
             'The allocation parent may finish before the scheduled EndTime; interrupted captures remain partial, never shortened.')
    (root / 'analysis/report.md').write_text('# R33 clean idle versus memory follow-up\n\n' + scope + '\n')
    write(root / 'environment/pilot_admission.json', dict(proofs=proofs, strict_reference=str(reference),
          strict_reference_sha256=sha(reference), reference_anchor_sha256=sha(anchor), expected_outputs=expected,
          prior_child_pid=child['pid'], prior_child_live=False, GPU_PIDs=pids, source_identity=NUM))
    worker = Worker(root, root / 'session.json')
    assert worker.hs.verify_allocation()['effective_launch_cutoff_unix_s'] - time.time() >= 4500
    build_environment(worker)
    guard = Guard(dict(gpu_uuid=worker.uuid, slurm_job_id='16616778'), root / 'environment/thermal')
    guard.case = root; guard.start()
    rows = []; outcome = dict(status='partial', performance_qualified=False)
    def interrupted(signum, frame): raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        publish(root, 'H200 R33: admit separate clean idle-memory3x10 capture after passed GPU pilot')
        cfg = load(args.source / 'configs/qwen32b_eager_b1_c4096_t3_memory_settle_v3.json')
        cfg['trials'] = 10
        config = root / 'configs/qwen32b_eager_b1_c4096_t10_memory_settle_v3.json'; write(config, cfg)
        for acquisition in range(3):
            for treatment in order(acquisition):
                assert not guard.blocked
                assert worker.hs.verify_allocation()['effective_launch_cutoff_unix_s'] - time.time() >= 900
                label = f'P2b_clean_a{acquisition}_{treatment}'
                output = root / 'runs' / label
                process = worker.execute(label, [worker.py, worker.script / 'shoreline_competition_v3.py',
                    '--gpu-uuid', worker.uuid, '--output', output, '--decoder-sms', '80', '--config', config,
                    '--treatment', treatment, '--generated-tokens', '64'], timeout=660)
                assert process['status'] == 'complete'
                run = output / 'run.json'; data = load(run)
                assert valid_tokens(data, expected) and case_conditioning_verified(data, True, 10)
                trials = data['cases'][0]['trials']; assert len(trials) == 10
                allocation = load(output / 'disjoint_allocation.json')
                assert allocation['decoder']['actual_sm_count'] == 80 and allocation['competitor']['actual_sm_count'] == 52
                assert all(t['competition']['errors'] == [] for t in trials)
                if treatment != 'idle': assert all(t['competition']['active_gpu_ms'] > 0 for t in trials)
                clock = clock_qualification(data, process['monitor']['source'])
                row = dict(acquisition=acquisition, treatment=treatment, run=str(run), run_sha256=sha(run),
                    source_identity=NUM, gpu_uuid=worker.uuid, clock=clock,
                    step_ms=[t['wall_ms']/t['decode_iterations'] for t in trials],
                    gpu_event_step_ms=[t['cuda_event_ms']/t['decode_iterations'] for t in trials],
                    actual_decoder_sms=80, actual_competitor_sms=52, performance_qualified=False)
                rows.append(row)
                write(root / 'results/clean_comparison.json', dict(status='partial_capture', rows=rows, scope=scope, performance_qualified=False))
                publish(root, 'H200 R33: preserve clean idle-memory acquisition arm before expansion')
                if not clock['passed']:
                    limitation(root, label, 'Original5% clock gate rejected; stop unchanged expansion',
                               'results/clean_comparison.json', scope, 'Retain every trial; independent terminal review before a distinct remedy')
                    outcome['status'] = 'clock_rejected'; return
        outcome['status'] = 'complete_3x2x10_capture_pending_external_review'
    except BaseException as error:
        outcome.update(error=repr(error), traceback=traceback.format_exc())
        limitation(root, 'clean_followup', repr(error), 'results/worker_outcome.json; logs', scope,
                   'Preserve completed arms and exact next acquisition; no favorable retries or shortened cohorts')
        raise
    finally:
        guard.close()
        outcome.update(rows_captured=len(rows), thermal_passed=guard.blocked is None, thermal_blocked=guard.blocked)
        write(root / 'results/worker_outcome.json', outcome); write(root / 'STATUS.json', outcome)
        publish(root, 'H200 R33: clean follow-up actual disposition; independent review pending')
        # Observer verifies terminal Slurm before final review/archive; parent does not own this root.


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True); p.add_argument('--root', type=Path, required=True)
    main(p.parse_args())
