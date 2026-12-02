"""Explicit bounded dispatch for the concurrent, distinct-request native pilot."""
from pathlib import Path


def scope(args):
    finite = getattr(args, 'finite_distinct_first', False)
    if finite:
        assert args.context == 16384 and args.reference_engine == 'eager'
        assert not getattr(args, 'spare_native_counter', False)
    return finite


def admission(args):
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
