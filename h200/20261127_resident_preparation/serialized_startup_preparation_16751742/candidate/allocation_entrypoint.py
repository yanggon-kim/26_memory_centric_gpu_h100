"""Serialized optimized startup diagnostic after terminal R39 timeouts; no submission here."""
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

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
sys.path.insert(0, str(REPO / 'scripts'))
from h200_priority_campaign import load, write, sha, publish, limitation
from publication import publish, assert_publishers_stopped
from thermal_guard import Guard


def numerical_files():
    return {str(p.relative_to(REPO)): sha(p) for folder in ('scripts', 'configs', 'patches')
            for p in (REPO / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
            and p.suffix in ('.py', '.sh', '.cu', '.json', '.txt', '.patch')}


def allocation_gate(fields, job, host, uid, now):
    assert job.isdigit() and fields['JobId'] == job and fields['JobState'] == 'RUNNING'
    assert uid == 3449576 and fields['UserId'].endswith('(' + str(uid) + ')')
    assert fields['NodeList'] == host.split('.')[0]
    tres = dict(p.split('=', 1) for p in fields['AllocTRES'].split(',') if '=' in p)
    assert int(tres['gres/gpu']) == int(tres['gres/gpu:h200']) == 2
    cutoff = dt.datetime.fromisoformat(fields['EndTime']).timestamp() - 900
    assert cutoff - now >= 2100, 'fresh complete independent case bounds do not fit'
    return cutoff


def wait_children(children,cutoff,now=time.time,sleep=time.sleep):
    while any(c['process'].poll() is None for c in children):
        assert now()<cutoff,'protected controller deadline reached'
        sleep(1)


def archive_children(children,parent,archiver):
    assert_publishers_stopped([parent] + [child['root'] for child in children])
    records=[]
    for child in children:
        budget=1024**3 if child['kind']=='model_clock' else 3*1024**3
        try:
            handoff=archiver(child['root'],max_source_bytes=budget,timeout_s=900)
            records.append(dict(kind=child['kind'],status='verified',handoff=str(handoff),max_source_bytes=budget))
        except Exception as error:
            records.append(dict(kind=child['kind'],status='failed',error=repr(error),max_source_bytes=budget))
            limitation(parent,'archive_'+child['kind'],repr(error),'results/archive_outcomes.json',
                'Every owned pipeline and thermal writer stopped before closeout; checksum gates unchanged',
                'Inspect failed handoff and sealed receipt state; recover terminal evidence with explicit recorded budget')
        write(parent/'results/archive_outcomes.json',records)
    return records


def main(args):
    declaration = load(HERE / 'results/activation.json')
    actual = numerical_files()
    assert actual == declaration['numerical_files']
    identity = hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
    assert identity == declaration['numerical_identity']
    for name, expected in declaration['orchestration_files'].items():
        assert sha(HERE / name) == expected
    job = os.environ['SLURM_JOB_ID']; hostname = socket.gethostname()
    raw = subprocess.check_output(['timeout', '25s', 'scontrol', 'show', 'job', '-o', job], text=True)
    fields = dict(item.split('=', 1) for item in raw.split() if '=' in item)
    cutoff = allocation_gate(fields, job, hostname, os.getuid(), time.time())
    assert args.preceding_job == '16751742'
    assert args.preceding_job in load(REPO / 'h200/20261127_resident_preparation/results/campaign_progress.json')['closed_job_ids']
    visibility = load(os.environ['H200_VISIBILITY_MANIFEST'])
    assert visibility['slurm_job_id'] == job and visibility['hostname'] == hostname
    assert visibility['selected_cuda_visible_devices'] == os.environ['CUDA_VISIBLE_DEVICES']
    uuids = visibility['gpu_uuids']; assert len(set(uuids)) == 2
    from h200_locality_bootstrap import active_receipt
    locality = active_receipt(); assert locality is not None
    root = REPO / 'h200' / (f'{dt.datetime.now():%Y%m%d}_job{job}_paired_pipeline')
    for name in ('results', 'analysis', 'environment', 'logs'):
        (root / name).mkdir(parents=True, exist_ok=False)
    (root / 'analysis/report.md').write_text('# Independent full-model clock pilot and8Kphysical-prefill comparison\n\n'
        'One stock-only actual-model prequeue priming startup diagnostic on one UUID;8Kwhole/chunk1024physical traffic on the other after verified numerical-group release. 60-second stack dumps stop after engine initialization; all timings are instrumented. '
        'Fresh full64 dual-HF and exact source/ownership/thermal gates. Original5%clock threshold retained; no automatic conditioning retry, '
        'connector expansion, clean timing, serving or primary energy inference. Physical counters are separate from instrumented timings.\n')
    write(root / 'environment/admission.json', dict(job_id=job, slurm=raw,
          cutoff_unix_s=cutoff, numerical_source_identity=identity,
          uuid_roles=dict(model_clock=uuids[0], prefill_budget=uuids[1]),
          orchestration_files=declaration['orchestration_files'], allocated_visibility=visibility))
    write(root / 'environment/topology.json', dict(output=subprocess.check_output(
        ['nvidia-smi', 'topo', '-m'], text=True, timeout=25)))
    params = Path('/proc/driver/nvidia/params')
    write(root / 'environment/profiler_permissions.json', dict(
        driver_params=params.read_text() if params.exists() else None,
        counter_permission_exercised=False, scope='Initial driver inventory only; NSYS and NCU permissions require actual case captures'))
    from h200_resident_campaign import verify_published_core
    gate = verify_published_core(REPO / 'h200/20261127_job16228671_priority/gpu0/results/resident_curve_CPU_review.json')
    children = []; guards = []; safe = True
    outcome = dict(status='preparing', performance_qualified=False, serving_qualified=False)
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        publish(root, 'H200 independent cases: actual pair, source and fixed scopes')
        for index, (kind, uuid) in enumerate(zip(('model_clock', 'prefill_budget'), uuids)):
            case = root.with_name(root.name + '_' + kind)
            for name in ('results', 'analysis', 'environment', 'logs', 'configs', 'runs', 'profiles'):
                (case / name).mkdir(parents=True, exist_ok=False)
            (case / 'analysis/report.md').write_text('# ' + kind + '\n\n'
                'Fresh owned UUID/source; see parent admission and per-case results. '
                'No qualification is inferred from exit status.\n')
            session = dict(schema_version=1, slurm_job_id=job, expected_hostname=hostname,
                python=sys.executable, cuda_home=os.environ['CUDA_HOME'], gpu_uuid=uuid,
                allocation_end=dt.datetime.fromisoformat(fields['EndTime']).astimezone().isoformat(),
                launch_cutoff=dt.datetime.fromtimestamp(cutoff).astimezone().isoformat(),
                closeout_buffer_s=900, idle_required_s=10, monitor_period_s=.05,
                workspace=f'/tmp/h200_independent_{os.getuid()}_{job}_{index}',
                source_commit=subprocess.check_output(['git', '--no-optional-locks', 'rev-parse', 'HEAD'], text=True).strip(),
                protocol='independent_' + kind + '_v1', published_core_gate=gate, seed=20261013,
                locality_receipt=os.environ['H200_LOCALITY_RECEIPT'],
                locality_receipt_sha256=os.environ['H200_LOCALITY_RECEIPT_SHA256'],
                local_launchers_dir=locality['launchers_dir'], model_storage_relocation=locality['model'])
            if kind == 'prefill_budget':
                session['model_release_path'] = str(root.with_name(root.name+'_model_clock')/'model_phase/results/model_startup_release.json')
            Path(session['workspace']).mkdir(exist_ok=False)
            write(case / 'session.json', session)
            subprocess.run([sys.executable, REPO / 'scripts/freeze_shoreline.py', '--session',
                            case / 'session.json', '--activate'], check=True, timeout=180)
            assert load(case / 'session.json')['frozen_source_identity'] == identity
            guard = Guard(dict(gpu_uuid=uuid, slurm_job_id=job), root / 'environment' / ('thermal_' + kind))
            guard.case = case; guards.append(guard); guard.start()
            env = os.environ.copy(); env.pop('H200_SESSION_CONFIG', None)
            log = (root / 'logs' / (kind + '.log')).open('x')
            command = [sys.executable, HERE / 'pipeline.py', '--root', case, '--kind', kind]
            process = subprocess.Popen(list(map(str, command)), cwd=REPO, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            children.append(dict(kind=kind, root=case, process=process, log=log,
                                 pid=process.pid, started_utc=dt.datetime.now(dt.timezone.utc).isoformat()))
            write(root / 'results/children.json', [dict(kind=c['kind'], root=str(c['root']),
                  pid=c['pid'], started_utc=c['started_utc']) for c in children])
        wait_children(children,cutoff)
        outcome['status'] = ('independent_cases_finished_pending_external_review'
                             if all(c['process'].returncode == 0 for c in children)
                             else 'independent_cases_partial_or_failed')
    except BaseException as error:
        outcome.update(status='failed_or_partial', error=repr(error))
        if isinstance(error, (SystemExit, KeyboardInterrupt)):
            safe = False
        limitation(root, 'independent_parent', repr(error), 'logs; results/children.json',
            'Independent owned UUIDs, frozen source, bounded cases and thermal guards',
            'Close writers and preserve partials at terminal boundary before replacement')
        raise
    finally:
        for child in children:
            process = child['process']
            if process.poll() is None:
                safe = False
                for guard in guards:
                    guard.stop_numerical()
                if os.getpgid(process.pid) == process.pid:
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    if process.poll() is None and os.getpgid(process.pid) == process.pid:
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)
            child['log'].close()
        for guard in guards:
            guard.close()
        closed = [dict(kind=c['kind'], root=str(c['root']), exit_code=c['process'].returncode)
                  for c in children]
        outcome.update(children=closed, safe_to_archive=safe,
            thermal_qualification=[dict(gpu_uuid=g.session['gpu_uuid'], passed=g.blocked is None,
                                        blocked=g.blocked) for g in guards])
        write(root / 'results/worker_outcome.json', outcome)
        write(root / 'STATUS.json', outcome)
        publish(root, 'H200 independent cases: final actual disposition; qualification separate')
        if safe:
            from h200_sealed_handoff import archive_and_handoff
            archive_children(children,root,archive_and_handoff)
            publish(root,'H200 owned pipeline: all child archive dispositions before parent seal')
            archive_and_handoff(root,max_source_bytes=256*1024**2,timeout_s=600)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preceding-job', required=True)
    main(parser.parse_args())
