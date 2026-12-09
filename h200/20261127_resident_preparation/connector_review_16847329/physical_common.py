"""R42 terminal physical review adapter; no active-run writes."""
import datetime as dt
from pathlib import Path
import sys
import contracts as C
HERE=C.HERE
NUM=C.NUM
JOB=C.JOB
load=C.load
sha=C.sha
legacy=C.module('R42_retained_process_contracts',HERE.parent/'pipeline_review_16807382/read_common.py')
legacy.NUM=NUM
legacy.JOB=JOB
_original_process=legacy.process

def process(ctx,label,entry,expected_command=None,gpu=True):
    row,proof=_original_process(ctx,label,entry,expected_command,gpu)
    if gpu:
        proof['closed_monitor_publication']=C.spool_contract(row,ctx['session'],ctx['root'])
    return row,proof
legacy.process=process
reference=legacy.reference

def disposition(outcome,physical,partial=False,closure=None):
    if partial:
        assert outcome['safe_to_archive'] is False and outcome['status']=='failed_or_partial'
        assert outcome['error']=='SystemExit(143)'
        assert physical['exit_code']==-15 and physical.get('finished_utc')
        assert closure and closure['status']=='terminal_preempted_partial_closed_for_preservation'
        assert closure['completed_physical_arms']==5 and closure['planned_physical_arms']==6
        assert closure['physical_comparison_qualified'] is False
    else:
        assert outcome['safe_to_archive'] is True
        assert physical['status']=='controller_returned' and physical['exit_code']==0
    return True

def begin(root,kind,partial=False):
    root=root.resolve()
    # C.begin performs live all-step terminal accounting before run/source reads.
    ctx=C.begin(root.parent.parent)
    assert kind=='prefill_budget' and root==ctx['parent']/'post_connector_prefill/c16384_chunk1024'
    session=load(root/'session.json')
    assert session['slurm_job_id']==JOB and session['frozen_source_identity']==NUM
    assert session['monitor_spool_protocol']=='node_local_jsonl_v1'
    assert session['protocol']=='post_connector_serialized_prefill_v1'
    assert session['gpu_uuid']==ctx['admission']['uuid_roles']['consumer']
    assert Path(session['preceding_connector_parent'])==ctx['parent']
    core=ctx['parent']/(ctx['parent'].name.removesuffix('_connector32K')+'_native_functional_c32704')
    assert Path(session['preceding_functional_root'])==core
    assert session['preceding_pair_uuids']==[ctx['admission']['uuid_roles'][v] for v in ('producer','consumer')]
    outcome=load(ctx['parent']/'results/worker_outcome.json')
    physical=load(ctx['parent']/'results/physical_controller.json')
    closure=load(ctx['parent']/'results/terminal_closeout.json') if partial else None
    assert disposition(outcome,physical,partial,closure)
    matches=[v for v in outcome['thermal_qualification'] if v['gpu_uuid']==session['gpu_uuid']]
    assert len(matches)==1 and matches[0]['passed'] is True and matches[0]['blocked'] is None
    guard=ctx['parent']/'environment/thermal_gpu1'
    assert not load(guard/'initial.json')['thermal_active'] and not (guard/'blocked.json').exists()
    samples=[C.json.loads(v) for v in (guard/'samples.jsonl').read_text().splitlines()]
    assert samples and all(v['gpu_uuid']==session['gpu_uuid'] and not v['thermal_active'] for v in samples)
    sys.path.insert(0,str(C.REPO/'scripts'))
    ctx.update(root=root,session=session,pipeline=root.parent,archives=[ctx['archive']],thermal=matches[0])
    return ctx

def finish(ctx,result):
    assert all(sha(p)==digest for p,digest in ctx['input_sha256'].items()),'sealed inputs changed'
    assert sha(C.DECLARATION)==ctx['declaration_sha256']
    result.update(job_id=JOB,numerical_identity=NUM,gpu_uuid=ctx['session']['gpu_uuid'],
        reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),terminal_Slurm_verified=True,
        source_process_and_archives_verified=True,archives=ctx['archives'],accounting=ctx['accounting'],
        input_sha256=ctx['input_sha256'],declaration_sha256=ctx['declaration_sha256'],
        producer_timing_qualified=False,serving_qualified=False,physical_HBM_bandwidth_GB_s=None,
        primary_J_per_token=None,reviewer_sha256={str(p):sha(p) for p in [
            HERE/'contracts.py',HERE/'physical_common.py',HERE/'read_physical.py',HERE/'post_pair_barrier.py',
            HERE.parent/'pipeline_review_16807382/read_common.py']})
    return result
