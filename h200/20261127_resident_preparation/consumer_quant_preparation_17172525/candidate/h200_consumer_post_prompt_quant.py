"""Prospective fixed3acquisition/10timed eager worker host comparison.

No Slurm submission or scientific admission. Closed source-checked pilots give
runtime bounds only; fresh same-allocation proofs and source/session guards gate
all26requests per role/arm. Full controls bracket every restricted acquisition.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

SOURCE_AT_IMPORT=Path(__file__).read_bytes()
PILOT='h200_eager_worker_host_campaign.py'
READER='h200_review_eager_worker_host.py'
QUANT_READER='h200_consumer_post_prompt_quant_review.py'
SCOPE_READER='h200_consumer_post_prompt_review.py'
SCOPE_CONTROLLER='h200_consumer_post_prompt_campaign.py'
ACTOR_FILES=('h200_eager_worker_host_role.py','worker_host_clock.py','closed_finite_proof.py',
    'h200_actor_completion.py','h200_session.py','consumer_post_prompt_contract.py',
    'h200_consumer_post_prompt_campaign.py','h200_consumer_post_prompt_review.py',
    'h200_consumer_post_prompt_quant.py','h200_consumer_post_prompt_quant_review.py')


def load(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def module(path):
    spec=importlib.util.spec_from_file_location('quant_pinned_'+sha(path),path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def phases(question):
    assert question=='decoder_full_vs_restricted', 'Consumer-only protocol cannot admit producer penalty'
    return [('full_before','green132','native'),('restricted','green112','native'),('full_after','green132','native')]


def fixed_cases(question):
    return [dict(acquisition=a,phase_index=i,label=label,arm=arm,condition=condition,status='pending')
        for a in range(3) for i,(label,arm,condition) in enumerate(phases(question))]


def runtime_admission(reviewed,question,target_files,target_proof):
    """Require the new prospective component pilot; never reclassify a joint rejection."""
    assert question=='decoder_full_vs_restricted'
    assert reviewed['status']=='prospective_consumer_scope_pilot_runtime_only'
    assert reviewed['eligible_for_separately_declared_fresh3x10'] is True
    assert reviewed['original_joint_rejection_changed'] is False
    assert reviewed['consumer_original_clock_passed'] is True
    assert reviewed['all_selected_calls_after_synchronized_real_sends'] is True
    assert reviewed['fresh_prospective_pilot_required'] is False
    assert all(sha(p)==h for p,h in reviewed['input_sha256'].items()), 'pilot inputs changed'
    original=reviewed['original_joint_pilot_review']
    assert original['status']=='pilot_artifact_checks_passed_runtime_only'
    assert original['capture_complete_and_correct'] is True and original['errors']==[]
    assert original['all_runtime_bounds_within_900s'] is True
    assert original['pilot_samples_in_performance_estimator']==0
    assert all(original[k] is False for k in ('performance_qualified','clean_timing_qualified','serving_qualified','actual_decoder_kernel_restriction_qualified'))
    assert all(r['clock']['passed'] is True for r in original['rows'] if r['role']=='consumer')
    assert all(sha(p)==digest for p,digest in original['input_sha256'].items()), 'original pilot input changed'
    rows=original['rows'];expected={('green132','native','producer'),('green132','native','consumer'),('green112','native','producer'),('green112','native','consumer')} if question=='decoder_full_vs_restricted' else {('stock','stock_before','stock'),('stock','native','producer'),('stock','native','consumer'),('stock','stock_after','stock')}
    keys=[(r['arm'],r['condition'],r['role']) for r in rows]
    assert len(keys)==len(expected) and set(keys)==expected
    bounds={}
    for row in rows:
        run_path=Path(row['run']);assert sha(run_path)==row['run_sha256']
        base=run_path.parents[2];process_path=base/'results/processes/matched_eager_worker_host.json'
        assert reviewed['input_sha256'][str(process_path)]==sha(process_path)
        session=load(base/'session.json');process=load(process_path)
        pair_path=base.parent/'pair.json';assert reviewed['input_sha256'][str(pair_path)]==sha(pair_path)
        pair=load(pair_path);proof_path=Path(pair['functional_proof'])
        assert sha(proof_path)==pair['functional_proof_sha256']==reviewed['input_sha256'][str(proof_path)]
        old=load(proof_path)
        settings=lambda p:{k:v for k,v in p['engine_settings'].items() if k!='model'}
        assert settings(old)==settings(target_proof), 'pilot engine settings changed'
        assert old['versions']==target_proof['versions'] and old['effective_native_transport']==target_proof['effective_native_transport']
        assert [(r['prompt_token_ids'],r['expected_output_ids']) for r in old['requests']]==[(r['prompt_token_ids'],r['expected_output_ids']) for r in target_proof['requests']]
        for key in ('msgpack','package_file_sha256'):assert old['optional_dependencies'][key]==target_proof['optional_dependencies'][key]
        assert process['status']=='complete' and process['exit_code']==0 and process['source_freeze_identity']==session['frozen_source_identity']
        for name in (*ACTOR_FILES,READER):
            assert process['script_sha256'][name]==target_files['scripts/'+name], 'pilot numerical actor/reader changed'
            snapshot=base/'environment/source_snapshots'/(process['script_sha256'][name]+'.py')
            assert sha(snapshot)==target_files['scripts/'+name]
        assert row['runtime_budget']['pilot_samples_in_performance_estimator']==0
        limit=row['runtime_budget']['timeout_s'];assert type(limit) is int and 0<limit<=900
        key=row['arm']+'/'+row['condition'];bounds[key]=max(bounds.get(key,0),limit)
    assert bounds==original['runtime_phase_timeout_s']==reviewed['runtime_phase_timeout_s']
    assert all(sha(p)==digest for p,digest in reviewed['input_sha256'].items()), 'pilot input changed during admission'
    phase_bounds={label:bounds[arm+'/'+condition] for label,arm,condition in phases(question)}
    # Roles start fresh each phase, even full-before/full-after on the same UUID.
    acquisition=sum(phase_bounds.values())+75*len(phase_bounds)+600
    return dict(phase_timeout_s=phase_bounds,acquisition_bound_s=acquisition,
        full_comparison_required_s=3*acquisition+180,acquisitions=3,
        warmup_requests_per_role_per_arm=6,timed_requests_per_role_per_arm=20,
        total_requests_per_role_per_arm=26,pilot_samples_in_performance_estimator=0,
        scope='Lifecycle budget only:75s setup/cleanup per phase,600s checkpoint per complete acquisition,180s analysis; actual end minus20minute reserve gates every boundary.')


def setup_source(script,repository,sessions,proofs):
    repository=Path(repository).resolve();script=Path(script).resolve()
    assert script==repository/'scripts/h200_consumer_post_prompt_quant.py'
    files=next(iter(proofs.values()))['numerical_files']
    assert all('scripts/'+name in files for name in (script.name,PILOT,READER,SCOPE_READER,QUANT_READER,*ACTOR_FILES))
    assert hashlib.sha256(SOURCE_AT_IMPORT).hexdigest()==files['scripts/'+script.name]
    frozen=Path(sessions['producer']['frozen_source_root'])/'scripts'
    for name in (PILOT,READER,SCOPE_READER,QUANT_READER):assert sha(frozen/name)==files['scripts/'+name]
    pilot=module(frozen/PILOT)
    admission=pilot.source_admission(repository/'scripts'/PILOT,repository,sessions,proofs)
    assert admission['numerical_files']==files
    scope_owner=module(repository/'scripts'/SCOPE_CONTROLLER)
    scope_owner.extra_source_gate(repository,admission,sessions)
    return pilot,module(frozen/SCOPE_READER),admission


def main(args):
    import consumer_post_prompt_contract as scope_contract
    repository=args.repository.resolve();root=args.root.resolve()
    scope_owner=module(repository/'scripts'/SCOPE_CONTROLLER)
    assert root.is_relative_to(repository/'h200') and not root.exists()
    session_paths=dict(item.split('=',1) for item in args.source_session)
    assert len(session_paths)==len(args.source_session)==2 and set(session_paths)=={'producer','consumer'}
    sessions={role:dict(load(session_paths[role]),_base=str(Path(session_paths[role]).parent)) for role in ('producer','consumer')}
    proof_paths=dict(item.split('=',1) for item in args.proof)
    assert len(proof_paths)==len(args.proof) and set(proof_paths)=={arm for label,arm,condition in phases(args.question)}
    proofs={arm:load(path) for arm,path in proof_paths.items()};proof_hashes={arm:sha(path) for arm,path in proof_paths.items()}
    pilot,reader,admission=setup_source(__file__,repository,sessions,proofs)
    frozen=Path(sessions['producer']['frozen_source_root'])/'scripts';sys.path.insert(0,str(frozen))
    from h200_eager_worker_host_role import bind_documents
    from h200_native_transport_pair import choose_ports
    scope_owner.closed_publishers(args.pilot_root.resolve())
    assert load(args.pilot_root.resolve()/'results/worker_outcome.json')['status']=='prospective_consumer_pilot_runtime_passed_quantitative_pending'
    reviewed=reader.review(args.pilot_root.resolve(),repository)
    estimate=runtime_admission(reviewed,args.question,admission['numerical_files'],next(iter(proofs.values())))
    current=[load(Path(session['_base'])/'results/current_process.json') for session in sessions.values()]
    allocation=pilot.live_allocation(sessions,current);cutoff=allocation['effective_launch_cutoff_unix_s']
    assert cutoff-time.time()>=estimate['full_comparison_required_s'], 'complete fixed3acquisition comparison plus closeout does not fit'
    uuids=[s['gpu_uuid'] for s in sessions.values()];assert len(set(uuids))==2
    first=next(iter(proofs.values()))
    normalize=lambda p:[(r['prompt_token_ids'],r['expected_output_ids']) for r in p['requests']]
    for arm,proof in proofs.items():
        assert proof['arm']==arm and proof['allocated_GPU_UUIDs']==uuids
        assert normalize(proof)==normalize(first) and proof['references']==first['references']
        assert proof['engine_settings']==first['engine_settings'] and proof['effective_native_transport']==first['effective_native_transport']
    for signum in (signal.SIGTERM,signal.SIGINT):signal.signal(signum,lambda n,f:(_ for _ in ()).throw(SystemExit(128+n)))
    with contextlib.ExitStack() as locks:
        import fcntl
        for session in sessions.values():
            handle=locks.enter_context((Path(session['workspace'])/'producer.lock').open('a'));fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pilot.idle_pair(sessions)
        root.mkdir()
        for name in ('results','environment','logs','analysis'):(root/name).mkdir()
        write(root/'environment/admission.json',dict(source=admission,allocation=allocation,estimate=estimate,
            proof_sha256=proof_hashes,source_sessions=session_paths,pilot_root=str(args.pilot_root.resolve()),
            pilot_review=reviewed,pilot_samples_in_performance_estimator=0,
            consumer_scope=dict(protocol=scope_contract.PROTOCOL,status='declared_before_model_launch',
                created_unix_ns=time.time_ns(),job_id=allocation['job_id'],numerical_identity=admission['numerical_identity'],
                declaration=scope_contract.DECLARATION,extra_source_sha256={name:admission['numerical_files']['scripts/'+name] for name in scope_owner.EXTRA})))
        (root/'environment/controller_source.py').write_bytes(SOURCE_AT_IMPORT)
        (root/'analysis/report.md').write_text('# Fixed3acquisition/10timed consumer-only post-prompt host-call comparison\n\nTwo documents;3warmup/10timed per document in every fresh role process. Full decoder or stock producer controls bracket each acquisition. All partial arms retained. Only consumer post-prompt host calls are targeted; producer clock failures stay recorded and no joint producer/TTFT admission is made. Pilot samples supply runtime bounds only. Raw host call, first handoff and62later consumer calls stay separate; no GPU-event, goodput, physical-traffic or primary energy admission. Independent source/clock/isolation/drift/placement/terminal/archive review remains required.\n')
        manifest=dict(protocol=pilot.PROTOCOL,mode='comparison',cases=fixed_cases(args.question));write(root/'case_manifest.json',manifest)
        outcome=dict(status='running_fixed3x10',question=args.question,mode='comparison',captures=[],
            clean_timing_qualified=False,performance_qualified=False,serving_qualified=False,primary_J_per_token=None,
            pilot_samples_in_performance_estimator=0,active_phase=None,
            next_required='Independent fixed3acquisition reader: no ratio until every source/output/clock/isolation/drift/placement/terminal/archive gate passes. Separate loaded serving and energy remain pending.')
        write(root/'results/worker_outcome.json',outcome)
        publishing=False
        try:
            for acquisition in range(3):
                required=(3-acquisition)*estimate['acquisition_bound_s']+180
                allocation=pilot.live_allocation(sessions,current);cutoff=allocation['effective_launch_cutoff_unix_s']
                assert cutoff-time.time()>=required,'remaining complete fixed cohort no longer fits'
                acquisition_root=root/f'a{acquisition}';acquisition_root.mkdir()
                for index,(label,arm,condition) in enumerate(phases(args.question)):
                    case=manifest['cases'][3*acquisition+index];phase_name=f'p{index}_{label}_{arm}'
                    case.update(status='running',phase=str(acquisition_root/phase_name));write(root/'case_manifest.json',manifest)
                    outcome['active_phase']=dict(acquisition=acquisition,label=label,arm=arm);write(root/'results/worker_outcome.json',outcome)
                    assert sha(proof_paths[arm])==proof_hashes[arm],'functional proof changed after admission'
                    allocation=pilot.live_allocation(sessions,current);cutoff=allocation['effective_launch_cutoff_unix_s'];pilot.idle_pair(sessions)
                    still=sum(estimate['phase_timeout_s'][l]+75 for l,a,c in phases(args.question)[index:])+600+(2-acquisition)*estimate['acquisition_bound_s']+180
                    assert cutoff-time.time()>=still,'remaining complete comparison no longer fits at phase boundary'
                    proof=proofs[arm];timeout=estimate['phase_timeout_s'][label]
                    documents=[dict(document_index=i,reference_run=r['source'],reference_run_sha256=r['source_sha256'],strict_HF_reference=r['HF_reference'],strict_HF_reference_sha256=r['HF_reference_sha256']) for i,r in enumerate(proof['references'])]
                    pair=dict(protocol=pilot.PROTOCOL,synthetic_payload=False,job_id=allocation['job_id'],hostname=allocation['hostname'],host='127.0.0.1',
                        consumer_control=arm,context=4096,generated_tokens=64,mode='comparison',acquisition=acquisition,warmup_trials=3,timed_trials=10,
                        documents=documents,request_prefix='h200_quant_'+allocation['job_id']+'_a'+str(acquisition)+'_'+label+'_'+str(time.time_ns()),
                        functional_proof=str(Path(proof_paths[arm]).resolve()),functional_proof_sha256=proof_hashes[arm],
                        roles={role:dict(gpu_uuid=sessions[role]['gpu_uuid'],port=port) for role,port in zip(('producer','consumer'),choose_ports())},
                        deadline_unix_s=min(cutoff,time.time()+timeout))
                    for role,session in sessions.items():bind_documents(proof,pair,dict(session,allocated_GPU_UUIDs=uuids),role,allocation,time.time())
                    phase_root=acquisition_root/phase_name;phase_root.mkdir()
                    records=pilot.capture_phase(repository,phase_root,pair,sessions,proof,condition,timeout,cutoff)
                    assert sha(proof_paths[arm])==proof_hashes[arm],'functional proof changed during acquisition'
                    outcome['captures'].append(dict(acquisition=acquisition,label=label,arm=arm,condition=condition,phase=str(phase_root),records=records))
                    outcome['active_phase']=None;case['status']='closed_lifecycles_pending_independent_review'
                    write(root/'case_manifest.json',manifest);write(root/'results/worker_outcome.json',outcome)
                if acquisition==2:outcome['status']='fixed3x10_captured_pending_independent_review'
                write(root/'results/worker_outcome.json',outcome)
                with (root/'analysis/report.md').open('a') as stream:stream.write('\nAcquisition'+str(acquisition)+' complete; independent quantitative review pending.\n')
                publishing=True;pilot.checkpoint(repository,root,'acquisition'+str(acquisition));publishing=False
        except BaseException as error:
            outcome.update(status='partial_or_failed_fixed3x10',error=repr(error),traceback=traceback.format_exc())
            for case in manifest['cases']:
                if case['status']=='running':case.update(status='partial_or_failed',error=repr(error))
            write(root/'case_manifest.json',manifest);write(root/'results/worker_outcome.json',outcome)
            pilot.limitation(repository,root,error)
            if not publishing:pilot.checkpoint(repository,root,'failure')
            raise
    return outcome

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository',type=Path,required=True);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--pilot-root',type=Path,required=True)
    parser.add_argument('--question',choices=('decoder_full_vs_restricted',),required=True)
    parser.add_argument('--proof',action='append',required=True);parser.add_argument('--source-session',action='append',required=True)
    main(parser.parse_args())
