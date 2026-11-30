"""Read-only external review of a sealed native finite functional capture."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback

REPO=next(path for path in Path(__file__).resolve().parents if (path/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))


class Inputs:
    def __init__(self):self.hashes={}
    def data(self,path):
        path=Path(path).resolve();value=path.read_bytes()
        digest=hashlib.sha256(value).hexdigest()
        if str(path) in self.hashes:assert self.hashes[str(path)]==digest,'input changed during review'
        self.hashes[str(path)]=digest
        return value
    def read(self,path):return json.loads(self.data(path))
    def checked(self,path,digest):
        value=self.data(path);assert hashlib.sha256(value).hexdigest()==digest,'input digest mismatch: '+str(path)
        return json.loads(value)
    def unchanged(self):
        for path,digest in self.hashes.items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,'input changed after review: '+path


def actor(root,pair,inputs,expected_sources):
    session=inputs.read(root/'session.json')
    process=inputs.read(root/'results/processes/native_distinct_finite.json')
    run=inputs.read(root/'runs/finite/run.json')
    assert process['status']=='complete' and process['exit_code']==0 and not process['monitor']['failure']
    assert process['source_freeze_identity']==run['frozen_source_identity']==session['frozen_source_identity']
    assert run['session_sha256']==inputs.hashes[str((root/'session.json').resolve())]
    assert run['gpu_uuid']==session['gpu_uuid']==pair['roles'][root.name]['gpu_uuid']
    assert run['hardware']['uuid']==session['gpu_uuid'] and 'H200' in run['hardware']['name']
    for proof in (process['allocation_verification'],run['allocation']):
        assert proof['job_id']==session['slurm_job_id']==pair['job_id']
        assert proof['hostname']==session['expected_hostname']==pair['hostname'] and proof['state']=='RUNNING'
    monitors=[json.loads(line) for line in inputs.data(process['monitor']['source']).splitlines()]
    assert monitors and any(row['pids'] for row in monitors)
    assert all(row['gpu_uuid']==session['gpu_uuid'] and not row.get('rejection')
               and all(value is True for value in row['owned_ancestry'].values()) for row in monitors)
    idle=inputs.read(root/'results/idle_checks/native_distinct_finite.json')
    assert idle['passed'] is True and idle['required_idle_s']>=10
    assert inputs.read(root/'results/current_process.json')['status']=='idle'
    cleanup=inputs.read(root/'runs/finite/cleanup.json')
    assert cleanup['status']=='complete' and not cleanup['errors']
    assert cleanup['distributed_initialized_after'] is False
    assert hashlib.sha256(inputs.data(root/'logs/native_distinct_finite.log')).hexdigest()==process['log_sha256']
    for name,digest in process['script_sha256'].items():
        assert hashlib.sha256(inputs.data(root/'environment/source_snapshots'/(digest+'.py'))).hexdigest()==digest
    for name,digest in expected_sources.items():
        if name.startswith('scripts/') and Path(name).suffix=='.py':
            assert process['script_sha256'][Path(name).name]==digest,'unexpected executed source: '+name
    assert not run['performance_qualified'] and not run['clean_timing_qualified']
    assert run['primary_J_per_token'] is None and not run['transfer_drain_qualified']
    return session,run


def reference_process(root,label,session,inputs):
    process=inputs.read(root/'results/processes'/(label+'.json'))
    assert process['status']=='complete' and process['exit_code']==0 and not process['monitor']['failure']
    assert process['source_freeze_identity']==session['frozen_source_identity']
    allocation=process['allocation_verification']
    assert allocation['job_id']==session['slurm_job_id'] and allocation['hostname']==session['expected_hostname']
    assert allocation['state']=='RUNNING'
    monitor=[json.loads(line) for line in inputs.data(process['monitor']['source']).splitlines()]
    assert monitor and any(row['pids'] for row in monitor)
    assert all(row['gpu_uuid']==session['gpu_uuid'] and not row.get('rejection')
               and all(value is True for value in row['owned_ancestry'].values()) for row in monitor)
    idle=inputs.read(root/'results/idle_checks'/(label+'.json'))
    assert idle['passed'] is True and idle['required_idle_s']>=10
    assert hashlib.sha256(inputs.data(root/'logs'/(label+'.log'))).hexdigest()==process['log_sha256']
    for name,digest in process['script_sha256'].items():
        assert hashlib.sha256(inputs.data(root/'environment/source_snapshots'/(digest+'.py'))).hexdigest()==digest


def review(core):
    from native_actor_inputs import validate
    from native_finite_review import review as review_artifacts
    from h200_review_native_transport import check_trials
    from h200_priority_campaign import valid_tokens,strict_reference_record
    core=core.resolve();inputs=Inputs()
    # Receipt existence is the closed-unit boundary; never invoke writers there.
    receipts=list((core/'results').glob('archive_transfer_*.json'));assert len(receipts)==1
    receipt=inputs.read(receipts[0]);assert receipt['status']=='archive_transfer_verified'
    assert receipt['every_archive_member_verified']
    stage=inputs.read(core/'results/finite_distinct_controller.json');assert stage['exit_code']==0
    outcome=inputs.read(core/'finite/results/outcome.json')
    assert outcome['status']=='finite_pair_artifact_checks_passed_external_gates_pending'
    pair_path=core/'finite/pair/finite_pair.json';pair=inputs.read(pair_path)
    pair_sha=inputs.hashes[str(pair_path.resolve())]
    supervision=inputs.read(core/'finite/pair/results/finite_pair_supervision.json')
    assert supervision['status']==outcome['status'] and supervision['pair_sha256']==pair_sha
    manifests=list((core/'gpu0/environment').glob('source_freeze_*.json'))
    assert len(manifests)==1
    manifest=inputs.read(manifests[0])
    assert hashlib.sha256(json.dumps(manifest['files'],sort_keys=True).encode()).hexdigest()==manifest['identity']
    plan={'source_sha256':manifest['files']}
    for role in ('producer','consumer'):
        assert inputs.read(core/'finite/pair'/role/'session.json')['frozen_source_identity']==manifest['identity']
    component=inputs.checked(pair['component_review'],pair['component_review_sha256'])
    assert component['status']=='known_data_transport_functional_review_passed' and not component['errors']
    component_runs={}
    for value in component['roles']:
        for key in ('session','process','run','monitor'):
            inputs.checked(value[key],value[key+'_sha256']) if key!='monitor' else inputs.data(value[key])
        assert inputs.hashes[str(Path(value['monitor']).resolve())]==value['monitor_sha256']
        component_runs[value['role']]=inputs.read(value['run'])
    check_trials(component_runs['producer']['trials'],component_runs['consumer']['trials'])
    for request in pair['requests']:
        reference=inputs.checked(request['reference_run'],request['reference_run_sha256'])
        hf=inputs.checked(request['HF_reference'],request['HF_reference_sha256'])
        session=inputs.checked(request['reference_session'],request['reference_session_sha256'])
        assert valid_tokens(reference) and strict_reference_record(hf,request['reference_run_sha256'])
        assert reference['hardware']['uuid']==hf['gpu_uuid']==session['gpu_uuid']
        base=Path(request['reference_session']).parent
        for label in ('finite_stock_reference','finite_HF_reference'):
            reference_process(base,label,session,inputs)
        assert inputs.read(base/'results/current_process.json')['status']=='idle'
    runs={};descriptors={}
    for role in ('producer','consumer'):
        root=core/'finite/pair'/role
        session,run=actor(root,pair,inputs,plan['source_sha256'])
        descriptors[role]=validate(pair,session,role,session['gpu_uuid'],pair['job_id'],pair['hostname'])
        bound=supervision['roles'][role]
        assert inputs.hashes[str((root/'runs/finite/run.json').resolve())]==bound['run_sha256']
        assert inputs.hashes[str((root/'results/processes/native_distinct_finite.json').resolve())]==bound['process_sha256']
        assert run['optional_dependencies']==component['optional_dependencies']
        runs[role]=run
    assert descriptors['producer']==descriptors['consumer']
    reproduced=review_artifacts(runs['producer'],runs['consumer'],descriptors['producer']['requests'],pair_sha)
    saved=inputs.read(core/'finite/pair/results/finite_pair_artifact_review.json')
    assert saved==reproduced
    inputs.unchanged()
    return dict(status='external_functional_review_passed',job_id=pair['job_id'],
                artifact_review=reproduced,input_sha256=inputs.hashes,inputs_unchanged=True,
                actual_supervised_GPU_capture_verified=True,performance_qualified=False,
                clean_decoder_GPU_step_ms=None,primary_J_per_token=None,
                scope='One intrusive distinct-request functional pair only; no acquisition/rate/capacity/drain/clock/intrusion/energy qualification.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--core',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    assert args.output.resolve().is_relative_to(REPO/'h200/20261127_resident_preparation')
    assert not args.output.resolve().is_relative_to(args.core.resolve())
    try:result=review(args.core)
    except Exception as error:
        result=dict(status='external_review_failed',error=repr(error),traceback=traceback.format_exc(),performance_qualified=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:json.dump(result,stream,indent=2)
    print({key:value for key,value in result.items() if key not in ('traceback','input_sha256','artifact_review')})
    raise SystemExit(result['status']!='external_functional_review_passed')
