"""Read-only parent observations; all writes remain in observer preparation."""
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
PREP = HERE.parent
JOB = '17093091'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    snapshot = {'observed_utc': now, 'job_id': JOB,
                'scope': 'Observer only. No scientific admission or active parent writes.'}
    raw = subprocess.check_output(['timeout', '25s', 'scontrol', 'show', 'job', '-o', JOB],
                                  text=True, env=dict(os.environ, TZ='UTC'))
    fields = dict(part.split('=', 1) for part in raw.split() if '=' in part)
    assert fields['JobId'] == JOB and fields['JobState'] == 'RUNNING'
    assert fields['UserId'].endswith('(3449576)')
    tres = dict(part.split('=', 1) for part in fields['AllocTRES'].split(','))
    assert int(tres['gres/gpu']) == int(tres['gres/gpu:h200']) == 2
    snapshot.update(slurm_raw=raw, slurm=fields)
    command = ['timeout', '25s', 'ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
               fields['NodeList'], 'cat /tmp/h200_native_visibility_17093091_3449576.json']
    response = subprocess.run(command, text=True, capture_output=True)
    snapshot['visibility_read'] = {'command': command, 'returncode': response.returncode,
                                   'stdout': response.stdout, 'stderr': response.stderr}
    visibility = None
    if response.returncode == 0:
        visibility = json.loads(response.stdout)
        assert visibility['slurm_job_id'] == JOB
        assert visibility['hostname'].split('.')[0] == fields['NodeList']
        assert len(set(visibility['gpu_uuids'])) == 2
        snapshot['allocated_visibility'] = visibility
    stage = REPO / 'h200/20261213_job17093091_locality_stage/results/locality_receipt.json'
    if stage.exists():
        content = stage.read_bytes()
        snapshot['stage'] = {'path': str(stage.relative_to(REPO)),
                             'sha256': hashlib.sha256(content).hexdigest(),
                             'receipt': json.loads(content)}
    snapshot['roots'] = [str(p.relative_to(REPO)) for p in sorted((REPO / 'h200').glob('*job' + JOB + '*'))]
    write(HERE / 'results/allocation_started.json', snapshot)
    lockpath = REPO / '.git/h200_checkpoint.lock'
    with lockpath.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({'status': 'observer_saved_manifest_update_deferred', 'path': str(HERE)}))
            return
        path = PREP / 'results/campaign_progress.json'
        progress = json.loads(path.read_text())
        assert progress['current_job_id'] == JOB
        progress.update(current_job_state='RUNNING', current_state='RUNNING',
            current_observed_state='RUNNING', current_job_observed_state='RUNNING',
            current_scheduler_observed_state='RUNNING', next_job_state='RUNNING',
            current_allocation_active=True, current_allocation_running=True,
            current_allocated_gpu_count=2, current_node=fields['NodeList'],
            current_allocation_node=fields['NodeList'], current_queue_reason=None,
            current_scheduler_verified_utc=now,
            current_allocation_start=fields['StartTime'] + '+00:00',
            current_allocation_end=fields['EndTime'] + '+00:00',
            current_first_preemption_eligible=fields['PreemptEligibleTime'] + '+00:00',
            current_allocation_observer=str(HERE.relative_to(REPO)),
            current_asset_stage=snapshot.get('stage'),
            current_scheduler_observation={'checked_utc': now, 'job_id': JOB,
                'state': 'RUNNING', 'evidence': str((HERE / 'results/allocation_started.json').relative_to(REPO))})
        end = dt.datetime.fromisoformat(fields['EndTime']).replace(tzinfo=dt.timezone.utc)
        progress['current_launch_cutoff'] = (end - dt.timedelta(minutes=20)).isoformat()
        if visibility:
            progress.update(current_GPU_UUIDs=visibility['gpu_uuids'],
                current_gpu_uuids=visibility['gpu_uuids'],
                current_allocation_UUIDs_verified=True)
        progress['current_stage'] = ('node_local_assets_verified' if snapshot.get('stage', {}).get('receipt', {}).get('status') == 'node_local_assets_verified' else 'node_local_staging')
        write(path, progress)
        write(HERE / 'results/manifest_update.json', {'updated_utc': now, 'job_id': JOB,
            'scope': 'Running allocation display reconciliation only; no scientific coverage change.'})
    print(json.dumps({'status': 'running_allocation_observed', 'node': fields['NodeList'],
        'end_utc': fields['EndTime'], 'uuid_count': len(visibility['gpu_uuids']) if visibility else None}))


if __name__ == '__main__':
    main()
