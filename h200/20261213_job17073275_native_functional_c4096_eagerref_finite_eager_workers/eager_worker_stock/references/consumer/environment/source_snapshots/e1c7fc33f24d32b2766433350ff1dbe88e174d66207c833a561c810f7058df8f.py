"""Explicit bounded dispatch for the concurrent, distinct-request native pilot."""
from pathlib import Path


"""Inactive direct dispatch of frozen eager worker controls; no job submission."""


def eager_scope(args):
    eager=getattr(args,'finite_eager_workers',False)
    assert type(eager) is bool
    if eager:
        assert not getattr(args,'finite_distinct_first',False)
        assert args.context==4096 and args.reference_engine=='eager'
        assert not getattr(args,'spare_native_counter',False)
    return eager


def frozen_eager_entry(repository,bases,component):
    import contextlib
    import hashlib
    import importlib.util
    import json
    import sys

    @contextlib.contextmanager
    def loaded():
        sessions=[json.loads((Path(base)/'session.json').read_text()) for base in bases]
        assert len(sessions)==2 and len({s['gpu_uuid'] for s in sessions})==2
        assert len({s['frozen_source_identity'] for s in sessions})==1
        assert [json.loads((component/role/'session.json').read_text()) for role in ('producer','consumer')]==sessions
        names=('h200_nsight_toolchain','h200_native_semantic_ranges','h200_finite_eager_semantics','native_finite_actor','native_finite_references','native_finite_pair','native_finite_campaign')
        scripts=Path(sessions[0]['frozen_source_root'])/'scripts'
        for name in names:
            source=(repository/'scripts'/(name+'.py')).read_bytes()
            for session in sessions:
                assert (Path(session['frozen_source_root'])/'scripts'/(name+'.py')).read_bytes()==source
        previous={name:sys.modules.get(name) for name in names}
        path_before=list(sys.path)
        try:
            sys.path.insert(0,str(scripts))
            for name in names:
                spec=importlib.util.spec_from_file_location(name,scripts/(name+'.py'))
                module=importlib.util.module_from_spec(spec);sys.modules[name]=module
                spec.loader.exec_module(module)
            yield sys.modules['native_finite_campaign'].main
        finally:
            sys.path[:]=path_before
            for name,value in previous.items():
                if value is None:sys.modules.pop(name,None)
                else:sys.modules[name]=value
    return loaded()


def execute_eager(root,bases,component,cutoff,entry,*,now=None,semantic_protocol=None):
    assert semantic_protocol in (None, 'native_finite_eager_module_NVTX_v2_outer_forward')
    import time
    from types import SimpleNamespace
    from h200_priority_campaign import PACKAGE,load,write,sha,limitation
    now=now or time.time
    root=Path(root)
    state=dict(status='dispatching_eager_worker_functional_controls',
        arms=[dict(arm=arm,status='pending') for arm in ('stock','green132','green112')],
        quantitative_qualified=False,serving_qualified=False,actual_decoder_kernel_restriction_qualified=False,
        clean_decoder_GPU_step_ms=None,primary_J_per_token=None,
        scope='One intrusive functional pilot per arm; stock/full-Green/restricted-Green are not independent clean timing acquisitions or loaded serving.')
    path=root/'results/eager_worker_dispatch.json'
    def save():write(path,state)
    save()
    active=None
    try:
        for index,row in enumerate(state['arms']):
            required=2700 if index==0 else 1590
            if cutoff-now()<=required:
                row.update(status='deferred_budget',required_s=required,remaining_s=cutoff-now())
                state['status']='partial_eager_worker_controls_budget_deferred';save()
                limitation(root,'eager_worker_'+row['arm'],'complete arm and publication bounds do not fit',
                    'results/eager_worker_dispatch.json','Finish and publish each completed arm; do not truncate inputs, outputs or supervision bounds',
                    'Fresh allocation/reference cohort for incomplete contrast; retain existing arms under their original allocation and scope')
                break
            case=root/('eager_worker_'+row['arm'])
            active=row;row.update(status='running',root=str(case));save()
            args=SimpleNamespace(root=case,repository=PACKAGE,
                source_session=[component/role/'session.json' for role in ('producer','consumer')],
                component_review=component/'results/native_component_CPU_review.json',
                reference_template=PACKAGE/'h200/20261125_priority_preparation/qwen32b_smoke.json',
                contexts=[4096,4096],generated_tokens=64,eager_control_arm=row['arm'],
                reuse_eager_reference_root=None if index==0 else root/'eager_worker_stock/references')
            if semantic_protocol is not None:
                args.finite_semantic_protocol = semantic_protocol
            # No extra launcher to kill: the frozen entrypoint owns its bounded
            # reference threads, paired supervisors, exports and publisher.
            entry(args)
            outcome_path=case/'results/outcome.json';outcome=load(outcome_path)
            assert outcome['status']=='finite_pair_artifact_checks_passed_external_gates_pending'
            assert outcome['eager_control']['arm']==row['arm'] and outcome['performance_qualified'] is False
            assert outcome['clean_decoder_GPU_step_ms'] is None and outcome['primary_J_per_token'] is None
            publication=case.parent/(case.name+'_publication_receipts')/'publication.json'
            published=load(publication)
            assert published['status']=='remote_verified_after_closed_publisher' and published['returncode']==0
            assert published['cleanup']['cleanup_complete'] is True and not published['cleanup']['remaining_live_pids']
            assert len(published['remote_commit'])==40
            row.update(status='functional_artifacts_published_external_review_pending',outcome=str(outcome_path),
                outcome_sha256=sha(outcome_path),publication=str(publication),publication_sha256=sha(publication),
                remote_commit=published['remote_commit'])
            active=None;save()
        else:state['status']='all_eager_worker_functional_arms_published_external_review_pending'
        save()
        return dict(status=state['status'],eager_worker_dispatch=str(path),eager_worker_dispatch_sha256=sha(path),
            quantitative_qualified=False,serving_qualified=False)
    except BaseException as error:
        if active is not None:active.update(status='partial_or_failed',error=repr(error))
        state.update(status='partial_or_failed_eager_worker_controls',error=repr(error));save()
        raise
    finally:save()


def run_eager(root,bases,component,cutoff,semantic_protocol=None):
    from h200_priority_campaign import PACKAGE
    with frozen_eager_entry(PACKAGE,bases,component) as entry:
        return execute_eager(root,bases,component,cutoff,entry,semantic_protocol=semantic_protocol)


def scope(args):
    if eager_scope(args):return True
    finite = getattr(args, 'finite_distinct_first', False)
    if finite:
        assert args.context == 16384 and args.reference_engine == 'eager'
        assert not getattr(args, 'spare_native_counter', False)
    return finite


def admission(args):
    if eager_scope(args):return 3780
    return 2640 if scope(args) else 2400


def command(repository, root, bases, component):
    import json
    sessions = [json.loads((Path(base)/'session.json').read_text()) for base in bases]
    assert len(sessions) == 2 and len({s['gpu_uuid'] for s in sessions}) == 2
    assert len({s['frozen_source_identity'] for s in sessions}) == 1
    # The component roles actually ran the supervisors and own the terminal
    # current_process records. The original freeze-only bases have no such
    # records and cannot establish an idle case boundary.
    role_sessions = [component/role/'session.json' for role in ('producer','consumer')]
    assert [json.loads(path.read_text()) for path in role_sessions] == sessions
    frozen = Path(sessions[0]['frozen_source_root'])/'scripts'
    return [sessions[0]['python'], frozen/'native_finite_campaign.py',
            '--root', root/'finite', '--repository', repository,
            '--source-session', role_sessions[0],
            '--source-session', role_sessions[1],
            '--component-review', component/'results/native_component_CPU_review.json',
            '--reference-template', repository/'h200/20261125_priority_preparation/qwen32b_smoke.json',
            '--contexts', '16368', '16384', '--generated-tokens', '64']


def run(root, bases, component, cutoff):
    from h200_native_functional_campaign import stage, remaining
    from h200_priority_campaign import PACKAGE, load, sha
    assert remaining(cutoff) >= 1920, 'complete distinct-reference/pair pilot no longer fits'
    stage(root, 'finite_distinct_controller', command(PACKAGE, root, bases, component), 1860, cutoff)
    path = root/'finite/results/outcome.json'
    value = load(path)
    assert value['status'] == 'finite_pair_artifact_checks_passed_external_gates_pending'
    return dict(status='finite_functional_captured_pending_independent_review',
                finite_outcome=str(path), finite_outcome_sha256=sha(path),
                quantitative_qualified=False, serving_qualified=False)
