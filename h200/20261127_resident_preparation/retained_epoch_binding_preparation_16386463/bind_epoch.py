"""Bind preserved epoch bytes to a fresh actual allocated idle-role session.

Run inside an owned two-H200 allocation only. No GPU measurement admission is
inferred from source copying: a separately supervised inventory must pass.
Never execute the sealed preservation tree. Numerical commands use a new
independent official freezer output, not the restored reporting/data tree.
"""
import argparse
import copy
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from materialize_epoch import materialize,sha

REPO=next(p for p in Path(__file__).resolve().parents if (p/'.git').is_dir())
EXPECTED='187a4a9b2c351d6cbbc8dc8a75409e209a603bf2dbdc4110a1cf6297134bdbe9'


def admission(session,current,state,job,hostname,uid,python,now):
    assert uid==3449576 and job.isdigit()
    assert session['slurm_job_id']==job and session['expected_hostname']==hostname
    assert session['python']==python and current['status']=='idle'
    fields=dict(item.split('=',1) for item in state.split() if '=' in item)
    assert fields['JobId']==job and fields['JobState']=='RUNNING'
    assert fields['UserId'].endswith('('+str(uid)+')')
    assert fields['NodeList']==hostname.split('.')[0]
    assert 'gres/gpu:h200=2' in fields['AllocTRES'].split(',')
    end=dt.datetime.fromisoformat(fields['EndTime']).astimezone().timestamp()
    cutoff=min(end-900,dt.datetime.fromisoformat(session['launch_cutoff']).timestamp())
    assert cutoff-now>=3900,'full smoke/pilot/cohort staged budget not available'
    return cutoff


def visibility_gate(visibility,session):
    assert visibility['slurm_job_id']==session['slurm_job_id'] and visibility['hostname']==session['expected_hostname']
    assert len(set(visibility['gpu_uuids']))==2 and session['gpu_uuid'] in visibility['gpu_uuids']


def main(args):
    base=args.source_session.resolve().parent;root=args.root.resolve()
    assert root.is_relative_to(REPO/'h200') and not root.exists()
    session=json.loads(args.source_session.read_text())
    state=subprocess.check_output(['scontrol','show','job','-o',os.environ.get('SLURM_JOB_ID','')],text=True,timeout=25)
    current=json.loads((base/'results/current_process.json').read_text())
    cutoff=admission(session,current,state,os.environ.get('SLURM_JOB_ID',''),socket.gethostname(),os.getuid(),sys.executable,time.time())
    visibility=json.loads(Path(os.environ['H200_VISIBILITY_MANIFEST']).read_text())
    visibility_gate(visibility,session)
    frozen=Path(session['frozen_source_root'])
    assert frozen.is_dir() and sha(frozen/'scripts/h200_session.py')==sha(REPO/'scripts/h200_session.py')
    import pynvml as nv
    nv.nvmlInit()
    try:
        handle=nv.nvmlDeviceGetHandleByUUID(session['gpu_uuid'])
        assert nv.nvmlDeviceGetUUID(handle)==session['gpu_uuid']
        assert not nv.nvmlDeviceGetComputeRunningProcesses(handle),'preserve existing GPU process'
        flags=int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(handle))
        assert not flags & int(nv.nvmlClocksThrottleReasonSwThermalSlowdown|nv.nvmlClocksThrottleReasonHwThermalSlowdown)
    finally:nv.nvmlShutdown()
    with (Path(session['workspace'])/'producer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ('results','analysis','environment','logs','runs'):(root/name).mkdir(parents=True,exist_ok=False)
        (root/'analysis/report.md').write_text('# Retained numerical epoch binding\n\nNo timing or source-admission claim until independent supervised smoke. Preserve current job/source/runtime/UUID and origin epoch separately.\n')
        origin=materialize(args.epoch,root/'environment/epoch_data_copy')
        assert origin['identity']==EXPECTED
        workspace=Path(tempfile.mkdtemp(prefix='h200_epoch187_'+session['slurm_job_id']+'_',dir='/tmp'))
        updated=copy.deepcopy(session)
        for field in ('frozen_source_root','frozen_source_identity'):updated.pop(field,None)
        updated.update(workspace=str(workspace),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
            numerical_epoch_origin_commit=origin['source_commit'],numerical_epoch_origin_preservation=origin['source_preservation'],
            numerical_epoch_binding_protocol='preserved_epoch_current_allocation_v1',launch_cutoff=dt.datetime.fromtimestamp(cutoff,dt.timezone.utc).isoformat())
        target=root/'session.json';target.write_text(json.dumps(updated,indent=2)+'\n')
        freezer=root/'environment/epoch_data_copy/scripts/freeze_shoreline.py'
        subprocess.run([sys.executable,freezer,'--session',target,'--activate'],check=True)
        actual=json.loads(target.read_text());assert actual['frozen_source_identity']==EXPECTED
        new=Path(actual['frozen_source_root']);assert not new.is_relative_to(args.epoch.resolve())
        for name,digest in origin['files'].items():assert sha(new/name)==digest
        record=dict(status='epoch_frozen_actual_owned_session_smoke_pending',original_actual_session=str(args.source_session.resolve()),
            original_actual_session_sha256=sha(args.source_session),original_actual_source_identity=session['frozen_source_identity'],
            job_id=session['slurm_job_id'],gpu_uuid=session['gpu_uuid'],hostname=session['expected_hostname'],python=session['python'],
            original_origin=origin,new_frozen_identity=EXPECTED,new_frozen_root=str(new),slurm=state,
            thermal_flags_at_binding=flags,source_commit_is_orchestration_HEAD=True,
            scope='Source byte relocation plus live owned idle allocation only. Fresh supervised inventory/runtime/source/idle and exact workload/HF eligibility gates still mandatory; no timing transfer or crossUUID pooling.')
        (root/'results/binding.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(dict(status=record['status'],session=str(target),gpu_uuid=session['gpu_uuid'],identity=EXPECTED)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-session',type=Path,required=True)
    parser.add_argument('--epoch',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True)
    main(parser.parse_args())
