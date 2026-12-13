"""Read-only closed-case launch prerequisites; no measurement qualification.

No scheduler query, GPU import, submission or original-run mutation. A future
owner must separately verify its live allocation, same source/physical pair,
budget and idle devices before using this result for a bounded clean pilot.
Final semantic/clock/isolation/archive/timing admission remains independent.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
REPO=next((p for p in HERE.parents if (p/'.git').is_dir()),None)
PREP=REPO/'h200/20261127_resident_preparation' if REPO is not None else None
SOURCE_AT_IMPORT=Path(__file__).read_bytes()

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def module(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def review(case,files,identity,job,uuids):
    assert REPO is not None, 'closed-case proof construction requires the repository coordinator'
    assert job.isdigit() and len(uuids)==len(set(uuids))==2
    assert hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()==identity
    case=Path(case).resolve();parent=case.parent
    assert parent.parent==REPO/'h200'
    assert parent.name.endswith('_job'+job+'_native_functional_c4096_eagerref_finite_eager_workers')
    assert case.name in ('eager_worker_stock','eager_worker_green132','eager_worker_green112')
    arm=case.name.removeprefix('eager_worker_')
    dependencies=('native_actor_inputs.py','native_finite_review.py','h200_actor_completion.py',
        'h200_native_pd_contract.py','h200_priority_campaign.py','h200_review_native_transport.py')
    for name in dependencies:assert sha(REPO/'scripts'/name)==files['scripts/'+name]
    library_path=PREP/'outer_forward_review_preparation_17061439/review_arm.py'
    library=module('closed_finite_launch_provenance',library_path)
    bound_paths=[library_path,PREP/'outer_forward_review_preparation_17061439/contracts.py',
        PREP/'native_finite_review_preparation_16374593/review_capture.py',*[REPO/'scripts'/name for name in dependencies]]
    bound={str(p):sha(p) for p in bound_paths}
    inputs=library.retained.Inputs()
    pair_path=case/'pair/finite_pair.json';pair=inputs.read(pair_path);digest=sha(pair_path)
    assert pair['job_id']==job and [pair['roles'][r]['gpu_uuid'] for r in ('producer','consumer')]==uuids
    assert pair['protocol']=='native_distinct_finite_functional_v1' and pair['payload_proof'] is True
    assert pair['finite_completion_protocol']=='native_eager_finite_v1'
    if arm=='stock':assert 'eager_decoder_allocation' not in pair
    else:assert pair['eager_decoder_allocation']==dict(protocol='native_eager_B1C4096_green_v1',requested_sm_count=132 if arm=='green132' else 112)
    status=inputs.read(case/'results/outcome.json');supervision=inputs.read(case/'pair/results/finite_pair_supervision.json')
    assert status['status']==supervision['status']=='finite_pair_artifact_checks_passed_external_gates_pending'
    assert supervision['pair_sha256']==digest
    slurm=inputs.read(parent/'environment/slurm.json');cutoff=slurm['cutoff_unix_s']
    fields=dict(v.split('=',1) for v in slurm['state'].split() if '=' in v)
    assert fields['JobId']==job and fields['JobState']=='RUNNING' and 'gres/gpu:h200=2' in fields['AllocTRES'].split(',')
    sys.path.insert(0,str(REPO/'scripts'))
    from h200_actor_completion import verify as verify_completion
    from native_actor_inputs import validate
    from native_finite_review import review as artifact_review
    from h200_review_native_transport import check_trials
    component=inputs.checked(pair['component_review'],pair['component_review_sha256'])
    assert Path(pair['component_review'])==parent/'transport/results/native_component_CPU_review.json'
    assert component['status']=='known_data_transport_functional_review_passed' and not component['errors']
    assert component['job_id']==job and set(component['gpu_uuids'])==set(uuids)
    component_runs={}
    for row in component['roles']:
        for key in ('session','process','run','monitor'):inputs.checked(row[key],row[key+'_sha256']) if key!='monitor' else inputs.data(row[key])
        assert sha(row['monitor'])==row['monitor_sha256']
        base=parent/'transport'/row['role'];session=inputs.read(base/'session.json')
        command=[session['python'],Path(session['frozen_source_root'])/'scripts/h200_native_transport_probe.py',
            '--pair-config',parent/'transport/pair.json','--role',row['role'],'--gpu-uuid',session['gpu_uuid'],'--output',base/'runs/component']
        library.contracts.process_contract(base,session,files,job,cutoff,'native_known_data_transport',
            'h200_native_transport_probe.py',command,base/'runs/component',verify_completion=verify_completion)
        component_runs[row['role']]=inputs.read(base/'runs/component/run.json')
    check_trials(component_runs['producer']['trials'],component_runs['consumer']['trials'])
    reference_proofs=[library.reference(request,parent,files,job,cutoff,inputs)[2] for request in pair['requests']]
    preflight=library.reference_preflight(parent,pair,files,inputs)
    sessions={};runs={};descriptors={};proofs={}
    for index,role in enumerate(('producer','consumer')):
        base=case/'pair'/role
        session,run=library.retained.actor(base,pair,inputs,{n:h for n,h in files.items() if Path(n).suffix=='.py'})
        assert session['slurm_job_id']==job and session['frozen_source_identity']==identity
        assert session['gpu_uuid']==uuids[index] and run['hardware']['sm_count']==132
        assert run['optional_dependencies']==component['optional_dependencies']
        proof=library.contracts.process_contract(base,session,files,job,cutoff,'native_distinct_finite',
            'h200_eager_native_capture.py',library.expected_profile(base,session,pair_path,role),base/'runs/finite',require_completion=True,verify_completion=verify_completion)
        assert sha(base/'runs/finite/run.json')==supervision['roles'][role]['run_sha256']
        assert sha(base/'results/processes/native_distinct_finite.json')==supervision['roles'][role]['process_sha256']
        descriptors[role]=validate(pair,session,role,session['gpu_uuid'],job,pair['hostname'])
        snapshot=base/'environment/source_snapshots'/(files['scripts/h200_eager_native_capture.py']+'.py')
        assert sha(snapshot)==files['scripts/h200_eager_native_capture.py']
        captured_scope=module('captured_eager_scope_'+role,snapshot);captured_scope.scope(pair,descriptors[role])
        sessions[role]=session;runs[role]=run;proofs[role]=proof
    assert descriptors['producer']==descriptors['consumer']
    artifact=artifact_review(runs['producer'],runs['consumer'],descriptors['producer']['requests'],digest)
    assert inputs.read(case/'pair/results/finite_pair_artifact_review.json')==artifact
    for request in descriptors['producer']['requests']:
        assert len(request['prompt_token_ids'])==4096 and len(request['expected_output_ids'])==64
    inputs.unchanged();assert all(sha(p)==h for p,h in bound.items())
    return dict(status='closed_finite_functional_launch_prerequisites_observed',job_id=job,arm=arm,
        numerical_identity=identity,numerical_files=files,allocated_GPU_UUIDs=uuids,hostname=pair['hostname'],source_pair=str(pair_path),source_pair_sha256=digest,
        engine_settings=descriptors['producer']['engine_settings'],versions=descriptors['producer']['versions'],
        requests=descriptors['producer']['requests'],references=reference_proofs,preflight=preflight,
        optional_dependencies=component['optional_dependencies'],role_proofs=proofs,
        effective_native_transport={role:runs[role]['effective_native_transport'] for role in ('producer','consumer')},
        artifact_review=artifact,validator_sha256=hashlib.sha256(SOURCE_AT_IMPORT).hexdigest(),
        dependency_sha256=bound,input_sha256=inputs.hashes,inputs_unchanged=True,
        live_allocation_verified_by_this_reader=False,actual_decoder_kernel_restriction_qualified=False,
        semantic_qualification_performed=False,clean_timing_qualified=False,serving_qualified=False,
        transfer_drain_qualified=False,primary_J_per_token=None,
        scope='Closed-case functional/source/reference/payload/positive-completion/monitor prerequisites only. Caller must verify current allocation/source/UUIDs/idle/budget before any launch. Final terminal, strict archive, semantic/placement, clock and quantitative comparison gates are not granted.')


def bind_for_actor(proof,pair,session,role,allocation,now_unix_s):
    """Match a caller-supplied live scheduler observation; no query or GPU use.

    The actor must obtain allocation using its source-bound verifier immediately
    before this call. A serialized RUNNING record alone is never authority.
    """
    import math
    assert role in ('stock','producer','consumer')
    assert proof['status']=='closed_finite_functional_launch_prerequisites_observed'
    assert proof['validator_sha256']==hashlib.sha256(SOURCE_AT_IMPORT).hexdigest(), 'functional proof validator source differs'
    assert proof['semantic_qualification_performed'] is False
    assert proof['clean_timing_qualified'] is False and proof['serving_qualified'] is False
    assert pair['protocol']=='matched_eager_worker_host_timing_v1' and pair['synthetic_payload'] is False
    assert proof['job_id']==pair['job_id']==session['slurm_job_id']==allocation['job_id']
    assert allocation['state']=='RUNNING'
    assert proof['hostname']==pair['hostname']==session['expected_hostname']==allocation['hostname']
    assert proof['numerical_identity']==session['frozen_source_identity']
    assert pair['consumer_control']==proof['arm']
    uuids=[pair['roles'][r]['gpu_uuid'] for r in ('producer','consumer')]
    assert len(uuids)==len(set(uuids))==2 and uuids==proof['allocated_GPU_UUIDs']==session['allocated_GPU_UUIDs']
    target='producer' if role=='stock' else role
    assert session['gpu_uuid']==pair['roles'][target]['gpu_uuid']
    assert pair['context']==4096 and pair['generated_tokens']==64
    assert pair['mode'] in ('pilot','comparison') and pair['warmup_trials']==3
    assert pair['timed_trials']==(3 if pair['mode']=='pilot' else 10)
    assert type(pair['acquisition']) is int and pair['acquisition'] in range(3)
    document=pair['document_index'];assert type(document) is int and document in (0,1)
    reference=proof['references'][document]
    assert pair['reference_run']==reference['source'] and pair['reference_run_sha256']==reference['source_sha256']
    assert pair['strict_HF_reference']==reference['HF_reference'] and pair['strict_HF_reference_sha256']==reference['HF_reference_sha256']
    assert all(type(v) in (int,float) and math.isfinite(v) for v in (now_unix_s,pair['deadline_unix_s'],allocation['effective_launch_cutoff_unix_s'],allocation['scheduler_end_unix_s']))
    assert now_unix_s<pair['deadline_unix_s']<=allocation['effective_launch_cutoff_unix_s']<=allocation['scheduler_end_unix_s']
    for path,digest in {**proof['input_sha256'],**proof['dependency_sha256']}.items():assert sha(path)==digest
    return dict(status='supplied_allocation_observation_matches_closed_functional_inputs',role=role,
        document_index=document,request=proof['requests'][document],engine_settings=proof['engine_settings'],
        versions=proof['versions'],optional_dependencies=proof['optional_dependencies'],
        allocation_observation=dict(allocation),live_scheduler_query_performed=False,
        clean_timing_qualified=False,serving_qualified=False,actual_decoder_kernel_restriction_qualified=False,
        scope='Binding checks only. Caller must supply a fresh source-bound live allocation verification, owned process watchdog, idle/source/UUID checks and actual transport/engine validation. Final comparison qualification remains independent.')
