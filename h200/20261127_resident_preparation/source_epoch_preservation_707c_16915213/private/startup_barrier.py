"""Disjoint devices: stop and verify this device's smoke/oracle before NCU."""
from pathlib import Path
import time
from h200_priority_campaign import load,write,sha

def await_own_reference_release(worker):
    from h200_process_group import members
    from publication import assert_publishers_stopped
    root=worker.root;job=worker.settings['slurm_job_id'];identity=worker.settings['frozen_source_identity']
    assert worker.settings['protocol']=='independent_compiler_repair_prefill4096_v1'
    assert worker.settings['monitor_spool_protocol']=='node_local_jsonl_v1'
    label='P4a_prefill_c'+str(worker.settings['prefill_context'])+'_smoke'
    expected={label,label+'_hf'};records=[]
    for path in sorted((root/'results/processes').glob('*.json')):
        record=load(path)
        assert record['status']=='complete' and record['exit_code']==0
        assert record['source_freeze_identity']==identity and record['allocation_verification']['job_id']==job
        assert not members(record['pid']),'own preceding numerical group still live'
        if record['label'] in expected:expected.remove(record['label'])
        else:assert record['label']=='inventory'
        records.append(dict(path=str(path),sha256=sha(path),pid=record['pid'],status=record['status']))
    assert not expected and load(root/'results/current_process.json')['status']=='idle'
    assert_publishers_stopped([root])
    import pynvml as nv
    nv.nvmlInit()
    try:assert not nv.nvmlDeviceGetComputeRunningProcesses(nv.nvmlDeviceGetHandleByUUID(worker.uuid))
    finally:nv.nvmlShutdown()
    write(root/'results/profiler_startup_barrier.json',dict(status='verified_own_smoke_and_oracle_groups_stopped',
        protocol='independent_compiler_repair_prefill4096_v1',job_id=job,numerical_identity=identity,
        gpu_uuid=worker.uuid,context=worker.settings['prefill_context'],processes=records,
        observed_unix_ns=time.time_ns(),qualification=False,
        scope='Disjoint GPU physical counters only. Other allocated GPU may run its independent context. No clean timing, bandwidth or cross-device pooling.'))
