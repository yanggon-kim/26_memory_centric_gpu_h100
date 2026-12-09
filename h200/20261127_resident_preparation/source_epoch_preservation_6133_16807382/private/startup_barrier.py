"""Serialize NCU startup after the model pilot's numerical groups stop."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import time


def load(path): return json.loads(path.read_text())


def release_model(worker, outcome):
    from h200_process_group import members
    from h200_priority_campaign import write
    assert load(worker.root/'results/current_process.json')['status'] == 'idle'
    checked = []
    for path in sorted((worker.root/'results/processes').glob('*.json')):
        record = load(path)
        if record.get('pid'):
            assert record['status'] in ('complete', 'failed', 'timeout', 'rejected')
            assert not members(record['pid']), 'model numerical group still live'
            checked.append(record['pid'])
    assert checked
    write(worker.root/'results/model_startup_release.json', dict(
        status='released_after_numerical_groups_stopped',
        job_id=worker.settings['slurm_job_id'], gpu_uuid=worker.uuid,
        numerical_identity=worker.settings['frozen_source_identity'],
        released_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        checked_process_group_ids=checked, outcome_status=outcome['status'],
        qualification=False, scope='NCU startup serialization only'))


def verify_release(data, settings):
    assert data['status'] == 'released_after_numerical_groups_stopped'
    assert data['job_id'] == settings['slurm_job_id']
    assert data['numerical_identity'] == settings['frozen_source_identity']
    assert data['gpu_uuid'] != settings['gpu_uuid']
    assert data['checked_process_group_ids'] and data['qualification'] is False


def await_model_release(worker):
    from h200_priority_campaign import write
    pipeline = worker.root.parent
    assert pipeline.name.endswith('_prefill_budget')
    expected = pipeline.with_name(pipeline.name.removesuffix('_prefill_budget')+'_model_clock')
    expected = expected/'model_phase/results/model_startup_release.json'
    actual = Path(worker.settings['model_release_path'])
    assert actual.resolve() == expected.resolve()
    cutoff = worker.hs.verify_allocation()['effective_launch_cutoff_unix_s']
    deadline = min(time.time()+1800, cutoff-900)
    started = time.time()
    while not actual.exists():
        assert time.time() < deadline, 'serialized startup release did not arrive within protected budget'
        time.sleep(.25)
    content = actual.read_bytes(); data = json.loads(content)
    verify_release(data, worker.settings)
    write(worker.root/'results/profiler_startup_barrier.json', dict(
        status='verified_release_before_first_NCU', release=data,
        release_path=str(actual), release_sha256=hashlib.sha256(content).hexdigest(),
        waited_s=time.time()-started, observed_unix_ns=time.time_ns(),
        classification='startup diagnostic cohort; no clean latency inference'))
