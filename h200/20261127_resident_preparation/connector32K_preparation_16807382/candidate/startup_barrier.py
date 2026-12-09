"""Post-pair barrier; never invent or reuse an R41 model-release receipt."""
from pathlib import Path
import time
from h200_priority_campaign import load,write,sha

def stopped_records(root,job,identity,members):
    records=[]
    for path in sorted(root.rglob('results/processes/*.json')):
        record=load(path)
        if not record.get('pid'):continue
        assert record['status'] in ('complete','failed','timeout','rejected')
        assert record['source_freeze_identity']==identity
        assert record['allocation_verification']['job_id']==job
        assert not members(record['pid']),'preceding numerical group still live'
        records.append(dict(path=str(path),sha256=sha(path),pid=record['pid'],status=record['status']))
    assert records,'preceding actual numerical process receipts required'
    for path in root.rglob('results/current_process.json'):
        assert load(path)['status']=='idle','preceding GPU controller not idle'
    return records

def await_model_release(worker):
    from h200_process_group import members
    from publication import assert_publishers_stopped
    root=Path(worker.settings['preceding_connector_parent'])
    assert worker.root.is_relative_to(root) and root.name.endswith('_job'+worker.settings['slurm_job_id']+'_connector32K')
    # Only examine the closed preceding cohorts, never this live follow-up.
    core=Path(worker.settings['preceding_functional_root'])
    connector=root/'connector_semantic'
    assert core.parent==root
    records=stopped_records(core,worker.settings['slurm_job_id'],worker.settings['frozen_source_identity'],members)
    if connector.exists():records+=stopped_records(connector,worker.settings['slurm_job_id'],worker.settings['frozen_source_identity'],members)
    assert_publishers_stopped([core,connector] if connector.exists() else [core])
    import pynvml as nv
    nv.nvmlInit()
    try:
        for uuid in worker.settings['preceding_pair_uuids']:
            assert not nv.nvmlDeviceGetComputeRunningProcesses(nv.nvmlDeviceGetHandleByUUID(uuid))
    finally:nv.nvmlShutdown()
    write(worker.root/'results/profiler_startup_barrier.json',dict(
        status='verified_post_connector_groups_stopped',protocol='post_connector_serialized_prefill_v1',
        job_id=worker.settings['slurm_job_id'],numerical_identity=worker.settings['frozen_source_identity'],
        preceding_pair_uuids=worker.settings['preceding_pair_uuids'],processes=records,
        observed_unix_ns=time.time_ns(),qualification=False,
        scope='Fresh16Kwhole/chunk1024physical cohort after closed32Kpaired controls/capture. Not R41 history; no cross-cohort pooling or clean latency inference.'))
