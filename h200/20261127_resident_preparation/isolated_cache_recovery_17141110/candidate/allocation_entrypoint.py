"""Single owned1K4096 physical-traffic recovery; exact future declaration required."""
import argparse
import datetime as dt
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


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_gate(declaration):
    actual = {str(p.relative_to(REPO)): sha(p) for folder in ('scripts', 'configs', 'patches')
              for p in (REPO / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
              and p.suffix in ('.py', '.sh', '.cu', '.json', '.txt', '.patch')}
    private = {str(p.relative_to(HERE)): sha(p) for p in HERE.rglob('*') if p.is_file()
               and '__pycache__' not in p.parts and p.suffix in ('.py', '.sh')}
    assert declaration['status'] == 'activated_for_future_submission'
    assert declaration['preceding_job'] == '17141110'
    assert len(actual) == 353 and actual == declaration['numerical_files']
    assert len(private) == 6 and private == declaration['orchestration_files']
    identity = hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
    assert identity == declaration['numerical_identity']
    return identity


def allocation_gate(fields, job, hostname, uid, now):
    assert fields['JobId'] == job and fields['JobState'] == 'RUNNING'
    assert uid == 3449576 and fields['UserId'].endswith('(' + str(uid) + ')')
    assert fields['NodeList'] == hostname.split('.')[0]
    tres = dict(part.split('=', 1) for part in fields['AllocTRES'].split(',') if '=' in part)
    assert int(tres['gres/gpu']) == int(tres['gres/gpu:h200']) == 1
    end = dt.datetime.fromisoformat(fields['EndTime']).timestamp()
    assert end - 1200 - now >= 3600, 'single physical recovery does not fit protected budget'
    return end


def case_plan(uuids):
    assert len(uuids) == len(set(uuids)) == 1
    return [dict(budget=budget, gpu_uuid=uuid, context=1024,
                 conditions=['whole', 'chunk' + str(budget)], acquisitions=3)
            for budget, uuid in zip((4096,), uuids)]


def main(args):
    declaration = load(HERE / 'results/activation.json')
    identity = source_gate(declaration)
    if args.verify_source_only:
        print(json.dumps(dict(status='activated_source_verified_no_GPU_work', numerical_identity=identity)))
        return
    assert args.preceding_job == '17141110'
    job = os.environ['SLURM_JOB_ID']
    hostname = socket.gethostname()
    raw = subprocess.check_output(['timeout', '25s', 'scontrol', 'show', 'job', '-o', job], text=True)
    fields = dict(part.split('=', 1) for part in raw.split() if '=' in part)
    end = allocation_gate(fields, job, hostname, os.getuid(), time.time())
    progress = load(REPO / 'h200/20261127_resident_preparation/results/campaign_progress.json')
    assert '17141110' in progress['closed_job_ids'] and progress['current_job_id'] == job
    assert progress['current_source_identity_expected'] == identity
    visibility = load(os.environ['H200_VISIBILITY_MANIFEST'])
    assert visibility['slurm_job_id'] == job and visibility['hostname'] == hostname
    assert visibility['selected_cuda_visible_devices'] == os.environ['CUDA_VISIBLE_DEVICES']
    plan = case_plan(visibility['gpu_uuids'])
    sys.path.insert(0, str(REPO / 'scripts'))
    from h200_locality_bootstrap import active_receipt
    locality = active_receipt()
    assert locality is not None
    from publication import Publications, write
    import publication
    assert Path(publication.__file__).resolve() == HERE / 'publication.py'
    from h200_resident_campaign import verify_published_core
    gate = verify_published_core(REPO / 'h200/20261127_job16228671_priority/gpu0/results/resident_curve_CPU_review.json')
    parent = REPO / 'h200' / f'{dt.datetime.now():%Y%m%d}_job{job}_prefill1K_controls'
    for folder in ('results', 'environment', 'analysis', 'logs'):
        (parent / folder).mkdir(parents=True, exist_ok=False)
    manager = Publications(REPO, parent)
    outcome = dict(status='preparing', job_id=job, numerical_identity=identity, plan=plan,
                   performance_qualified=False, serving_qualified=False, primary_J_per_token=None)
    write(parent / 'environment/admission.json', dict(slurm=raw, visibility=visibility,
          declaration_sha256=sha(HERE / 'results/activation.json'), actual_end_unix_s=end,
          launch_cutoff_unix_s=end - 1200, numerical_identity=identity, plan=plan))
    (parent / 'analysis/report.md').write_text('# Independent1Kphysical controls\n\n'
        'Whole/chunk4096on one ownedUUID,3fresh independent pairs; isolatedFlashInfer cache and boundedCPU extension preflight. Accepted1024control is reused, never rerun. '
        'Whole and chunk4096 may both produce one prefill step: retain null results. Selected physicalDRAM/L2totals only, '
        'no cleanTTFT/BW/serving/energy or cross-device pooling. Parent and case publishers close before terminal archival.\n')
    children = []

    def interrupted(number, frame):
        raise SystemExit(128 + number)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    failure = None
    try:
        write(parent / 'results/outcome.json', outcome)
        manager.publish(parent, 'H2001Kcontrols: actual single-device recovery, fixed physical scope and source')
        for index, row in enumerate(plan):
            case = parent.with_name(parent.name + '_budget' + str(row['budget']))
            for folder in ('results', 'environment', 'analysis', 'logs', 'configs', 'runs', 'profiles'):
                (case / folder).mkdir(parents=True, exist_ok=False)
            (case / 'analysis/report.md').write_text('# Whole/chunk' + str(row['budget']) + '1Kphysical control\n\n'
                'Fresh source/UUID and full64dualHF required. Selected physical counts only; no clean latency/BW/energy.\n')
            session = dict(schema_version=1, slurm_job_id=job, expected_hostname=hostname,
                python=sys.executable, cuda_home=os.environ['CUDA_HOME'], gpu_uuid=row['gpu_uuid'],
                allocated_uuids=visibility['gpu_uuids'], prefill_context=1024, prefill_budget=row['budget'],
                allocation_end=dt.datetime.fromtimestamp(end).astimezone().isoformat(),
                launch_cutoff=dt.datetime.fromtimestamp(end - 1200).astimezone().isoformat(),
                closeout_buffer_s=1200, idle_required_s=10, monitor_period_s=.05,
                workspace=f'/tmp/h200_prefill_cache_recovery_{os.getuid()}_{job}_{index}',
                source_commit=subprocess.check_output(['git', '--no-optional-locks', 'rev-parse', 'HEAD'], text=True).strip(),
                protocol='isolated_cache_physical_prefill1K4096_v1',
                flashinfer_cache_protocol='per_worker_node_local_flashinfer_v1',
                flashinfer_workspace_base=f'/tmp/h200_prefill_cache_recovery_{os.getuid()}_{job}_{index}/cache/flashinfer_base', published_core_gate=gate,
                seed=20261013, monitor_spool_protocol='node_local_jsonl_v1',
                private_driver_sha256=sha(HERE / ('prefill' + str(row['budget']) + '.py')),
                locality_receipt=os.environ['H200_LOCALITY_RECEIPT'],
                locality_receipt_sha256=os.environ['H200_LOCALITY_RECEIPT_SHA256'],
                local_launchers_dir=locality['launchers_dir'], model_storage_relocation=locality['model'])
            Path(session['workspace']).mkdir(exist_ok=False)
            write(case / 'session.json', session)
            subprocess.run([sys.executable, REPO / 'scripts/freeze_shoreline.py', '--session', case / 'session.json', '--activate'], check=True, timeout=180)
            assert load(case / 'session.json')['frozen_source_identity'] == identity
            command = list(map(str, [sys.executable, '-u', HERE / ('prefill' + str(row['budget']) + '.py'), '--root', case]))
            stream = (parent / 'logs' / ('budget' + str(row['budget']) + '.log')).open('x')
            environment = os.environ.copy()
            environment.pop('H200_SESSION_CONFIG', None)
            process = subprocess.Popen(command, cwd=REPO, env=environment, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            children.append(dict(root=case, process=process, log=stream, budget=row['budget'], command=command))
            write(parent / 'results/children.json', [dict(root=str(c['root']), pid=c['process'].pid,
                  budget=c['budget'], command=c['command']) for c in children])
        while any(c['process'].poll() is None for c in children):
            assert time.time() < end - 1200, 'protected case deadline reached'
            time.sleep(1)
        outcome.update(status=('children_returned_terminal_review_pending' if all(c['process'].returncode == 0 for c in children)
                              else 'partial_cases_terminal_review_pending'), children=[dict(root=str(c['root']),
            budget=c['budget'], exit_code=c['process'].returncode) for c in children])
    except BaseException as error:
        failure = error
        outcome.update(status='partial_or_failed', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        from h200_native_transport_pair import stop_owned_role
        from h200_process_group import stop
        cleanup = []
        for child in children:
            process = child['process']
            stop_owned_role(process, child['root'])
            stopped = stop(process, grace_s=15, kill_grace_s=5)
            child['log'].close()
            cleanup.append(dict(root=str(child['root']), exit_code=process.returncode, cleanup=stopped))
        outcome['children_cleanup'] = cleanup
        manager.assert_stopped()
        bundle = manager.snapshot_closed(parent.with_name(parent.name + '_publication_evidence'))
        outcome.update(publication_evidence=str(bundle), publication_evidence_sha256=sha(bundle / 'results/evidence.json'),
                       closed_publisher_roots=list(manager.records), next_required='Terminal/source/process/monitor/reference/replay/counter and strict archive review. Retain every partial arm; no exit-status performance admission.')
        write(parent / 'results/outcome.json', outcome)
        if end - time.time() > 660 and not isinstance(failure, (SystemExit, KeyboardInterrupt)):
            manager.publish(parent, 'H2001Kcontrols: actual returned or partial cohorts and cleanup evidence')
            manager.assert_stopped()


def record_entry_failure(error):
    import fcntl
    job = os.environ.get('SLURM_JOB_ID', 'unknown')
    if not job.isdigit():
        job = 'unknown'
    root = REPO / 'h200' / f'{dt.datetime.now():%Y%m%d}_job{job}_prefill1K_entry_failure_{time.time_ns()}'
    for folder in ('results', 'analysis'):
        (root / folder).mkdir(parents=True, exist_ok=False)
    detail = dict(status='entrypoint_failed', job_id=job, hostname=socket.gethostname(),
                  error=repr(error), traceback=traceback.format_exc(), source=str(Path(__file__).resolve()),
                  source_sha256=sha(__file__), performance_qualified=False, serving_qualified=False,
                  resume='Preserve source/allocation/startup and partial case evidence. No unchanged retry or admission from exit status.')
    (root / 'results/failure.json').write_text(json.dumps(detail, indent=2) + '\n')
    entry = '\nH2001Kcontrols owner limitation: ' + str(root.relative_to(REPO)) + ' ' + json.dumps(detail) + '\n'
    (root / 'analysis/report.md').write_text('# Owner entrypoint limitation\n' + entry)
    try:
        with (REPO / '.git/h200_checkpoint.lock').open('a') as checkpoint:
            fcntl.flock(checkpoint, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with (REPO / '.git/h200_limitations.lock').open('a') as limitation:
                fcntl.flock(limitation, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with (REPO / 'docs/h200_measurement_limitations_20261125.md').open('a') as stream:
                    stream.write(entry)
    except BlockingIOError:
        (root / 'results/pending_central_limitation.txt').write_text(entry)
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preceding-job')
    parser.add_argument('--verify-source-only', action='store_true')
    arguments = parser.parse_args()
    try:
        main(arguments)
    except BaseException as error:
        try:
            record_entry_failure(error)
        except BaseException as journal_error:
            print('Failure journal unavailable: ' + repr(journal_error), file=sys.stderr, flush=True)
        raise
