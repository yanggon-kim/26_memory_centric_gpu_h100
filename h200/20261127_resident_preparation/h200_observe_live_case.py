"""Filesystem-only campaign observations, always written outside live roots.

Run the visible Slurm check independently at the requested cadence. Persisted
files alone never establish that a job/process is currently alive or terminal.
No CUDA, launch, publication or experiment-root mutation occurs here.
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import tempfile

PREPARATION=Path(__file__).resolve().parent
REPO=PREPARATION.parents[1]


def observe(core,job):
    assert re.fullmatch(r'[0-9]+',job), 'numeric job ID required'
    core=Path(core).resolve()
    assert core.parent==REPO/'h200'
    assert re.fullmatch(r'[0-9]{8}_job'+job+r'_native_functional(?:_c[0-9]+)?',core.name), 'exact core root/job binding required'
    paths=['STATUS.json','results/worker_outcome.json','results/runtime_check.json',
        'transport/results/native_component_CPU_review.json',
        'gpu1/results/native_counter_disposition.json','model/results/native_model_CPU_review.json',
        'model/producer/runs/model/run.json','model/consumer/runs/model/run.json']
    rows=[]
    for relative in paths:
        path=core/relative
        if not path.exists():
            rows.append({'path':relative,'observed':False});continue
        assert not path.is_symlink() and path.resolve().is_relative_to(core)
        assert path.stat().st_size<=8*1024**2, 'unexpected observation size'
        raw=path.read_bytes()
        row={'path':relative,'observed':True,'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
        try:
            data=json.loads(raw)
            row['recorded_status']=data.get('status')
            if 'errors' in data:row['recorded_errors']=data['errors']
            if 'trials' in data:
                row['recorded_trials']=len(data['trials'])
                row['recorded_trial_statuses']=[t.get('status') for t in data['trials']]
        except (ValueError,TypeError,AttributeError) as error:
            row['read_error']=type(error).__name__+': '+str(error)
        rows.append(row)
    return {'version':'H200_read_only_case_observation_v1','job_id':job,'core':str(core),
        'observed_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
        'classification':'Filesystem observations only; obtain current scheduler state separately',
        'scheduler_live_state_established':False,'GPU_execution':False,
        'experiment_root_modified':False,'files':rows,
        'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def persist(value):
    # There is deliberately no destination argument. Observers cannot select
    # an active run as an output or accidentally reuse its case_manifest path.
    job=value['job_id'];assert re.fullmatch(r'[0-9]+',job)
    directory=PREPARATION/'results'
    assert not directory.is_symlink() and directory.resolve()==directory
    destination=directory/('live_case_observation_'+job+'.json')
    assert not destination.is_symlink()
    with tempfile.NamedTemporaryFile(mode='w',prefix='.live_case_',suffix='.tmp',dir=directory,delete=False) as stream:
        tmp=Path(stream.name);json.dump(value,stream,indent=2);stream.write('\n')
    try:tmp.replace(destination)
    finally:
        if tmp.exists():tmp.unlink()
    return destination


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-id',required=True)
    parser.add_argument('--core',type=Path,required=True)
    args=parser.parse_args()
    result=observe(args.core,args.job_id)
    output=persist(result)
    print(json.dumps({'snapshot':str(output),'files_observed':sum(r['observed'] for r in result['files']),
        'scheduler_live_state_established':False,'experiment_root_modified':False}))
