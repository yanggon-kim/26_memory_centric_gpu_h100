"""CPU structural reader candidate; terminal/source/archive admission is external.

Launch API correlations and same-thread NVTX containment establish observed
engine-call context membership. Kernel names never assign decoder semantics.
"""
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys

REPO=next(p for p in Path(__file__).resolve().parents if (p/'.git').is_dir())
DEPENDENCIES={'h200_connector_timeline.py':'51ac734769cea0a7c75342723df19909b40b909663f36147fd1a5a875f049cb9',
              'h200_scope_index.py':'02b92d37c8ef5c7a41884b8ac744deaa95bc98e584d8a2cfcc6919d053fc2b90'}


def runtime_reader():
    for name,digest in DEPENDENCIES.items():
        assert hashlib.sha256((REPO/'scripts'/name).read_bytes()).hexdigest()==digest
    sys.path.insert(0,str(REPO/'scripts'))
    import h200_connector_timeline as timeline
    import h200_scope_index as scope_index
    assert Path(timeline.__file__).resolve()==REPO/'scripts/h200_connector_timeline.py'
    assert Path(scope_index.__file__).resolve()==REPO/'scripts/h200_scope_index.py'
    return timeline.read,scope_index.ScopeIndex


def client_steps(run, green):
    assert run['role']=='consumer' and run['status']=='functional_capture_complete_pair_review_pending'
    assert run['payload_proof'] is True and not run['metadata_only'] and not run.get('cleanup_errors')
    requests=run['client']['requests']
    assert len(requests)==2 and all(r['status']=='complete' and len(r['output_ids'])==64 for r in requests.values())
    steps=run['client']['steps'];assert 0<len(steps)<=25984
    rows=[row for step in steps for row in step['scheduler_observation']]
    assert rows==run['scheduler_rows'] and [r['index'] for r in rows]==list(range(len(rows)))
    assert all(not r['any_preempted_request'] for r in rows)
    queries=[q for row in rows for q in row['requests']]
    assert all(q['request_id'] in requests and q['scheduled_input_queries']==1 and
        q['original_prompt_tokens']==4097 and q['num_preemptions']==0 for q in queries)
    for rid in requests:
        assert [q['computed_tokens_before_step'] for q in queries if q['request_id']==rid]==list(range(4096,4159))
    assert green['status']=='closed_pending_external_review' and green['wrapper_removed'] is True
    assert green['actor_status']==run['status'] and not green.get('failure')
    assert green['total_step_calls']==len(steps)
    saved=green['steps']
    assert [row['call'] for row in saved]==[i for i,step in enumerate(steps,1) if step['output_request_ids']]
    by_request={rid:[] for rid in requests}
    for row in saved:
        assert row['nvtx_range']=='eager_consumer_step:'+str(row['call'])
        for endpoint in ('stream_before','stream_after'):
            assert row[endpoint]['actual_sm_count']==green['requested_sm_count']
            assert row[endpoint]['green_context_id']==green['allocation']['green_context_id']
        assert [o['request_id'] for o in row['outputs']]==steps[row['call']-1]['output_request_ids']
        for output in row['outputs']:
            rid=output['request_id'];assert rid in requests and len(output['output_ids'])==1
            ids=output['output_ids'][0]
            assert 1<=len(ids)<=63 and ids==requests[rid]['output_ids'][1:len(ids)+1]
            by_request[rid].append(len(ids))
    assert all(lengths==list(range(1,64)) for lengths in by_request.values())
    return steps


def read(database, actor_pid, run, green):
    read_timeline,ScopeIndex=runtime_reader()
    steps=client_steps(run,green)
    proof=green['allocation'];count=green['requested_sm_count'];context=proof['green_context_id']
    assert count in (112,132) and proof['actual_sm_count']==count and proof['device_sm_count']==132
    assert type(context) is int and context>0
    database=Path(database).resolve();before=hashlib.sha256(database.read_bytes()).hexdigest()
    timeline=read_timeline(database,actor_pid,'eager_worker_client_and_drain:consumer')
    actor=timeline['exported_actor_globalPid']
    db=sqlite3.connect(database.as_uri()+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    ranges=[]
    try:
        strings={row['id']:row['value'] for row in db.execute('SELECT id,value FROM StringIds')}
        for raw in db.execute('SELECT * FROM NVTX_EVENTS WHERE end IS NOT NULL'):
            row=dict(raw)
            if (row['globalTid'] & ~0xffffff) != actor:continue
            text=row.get('text')
            if text is None:text=strings.get(row.get('textId'))
            match=re.fullmatch(r'eager_consumer_step:(\d+)',text or '')
            if not match:continue
            assert row.get('endGlobalTid') in (None,row['globalTid'])
            assert row['start']<=row['end']
            selected=timeline['selected_range']
            assert selected['start']<=row['start']<=row['end']<=selected['end']
            row['call']=int(match.group(1));ranges.append(row)
    finally:db.close()
    assert sorted(r['call'] for r in ranges)==list(range(1,len(steps)+1)), 'missing/duplicate worker step ranges'
    index=ScopeIndex(ranges)
    per_step={i:[] for i in range(1,len(steps)+1)};outside=[];ambiguous=[]
    for kernel in timeline['selected_kernels']:
        matches=index.containing(kernel['launch_API'])
        if len(matches)==1:per_step[matches[0]['call']].append(kernel)
        elif not matches:outside.append(kernel['event_rowid'])
        else:ambiguous.append(kernel['event_rowid'])
    wrong=[];graphs=[];empty=[]
    for call,kernels in per_step.items():
        if any(row['requests'] for row in steps[call-1]['scheduler_observation']) and not kernels:empty.append(call)
        for kernel in kernels:
            if (kernel.get('greenContextId') or 0)!=context:wrong.append(dict(call=call,rowid=kernel['event_rowid'],
                context_id=kernel.get('greenContextId') or 0,symbol=kernel['kernel_name']))
            if kernel.get('graphNodeId'):graphs.append(kernel['event_rowid'])
    assert hashlib.sha256(database.read_bytes()).hexdigest()==before, 'database changed during structural review'
    agreed=not (wrong or graphs or empty or ambiguous or timeline['missing_or_ambiguous_API_kernel_records'] or
        timeline['outside_selected_launch_window_kernel_rowids'] or timeline['foreign_kernel_globalPids'])
    return dict(status='structural_worker_step_context_agreement' if agreed else 'structural_worker_step_context_unresolved',
        database=str(database),database_sha256=before,actor_pid=actor_pid,requested_sm_count=count,
        granted_sm_count=proof['actual_sm_count'],expected_green_context_id=context,
        engine_calls=len(steps),worker_step_launches=sum(map(len,per_step.values())),
        all_observed_worker_step_launches_expected_context=agreed,
        unexpected_context_launches=wrong,graph_kernel_rowids=graphs,scheduled_calls_without_correlated_kernels=empty,
        ambiguous_step_kernel_rowids=ambiguous,outside_step_kernel_rowids=outside,
        unresolved_API_kernel_records=timeline['missing_or_ambiguous_API_kernel_records'],
        outside_capture_launch_rowids=timeline['outside_selected_launch_window_kernel_rowids'],
        foreign_kernel_globalPids=timeline['foreign_kernel_globalPids'],
        kernel_context_counts={str(value):sum((k.get('greenContextId') or 0)==value for k in timeline['selected_kernels'])
            for value in sorted({k.get('greenContextId') or 0 for k in timeline['selected_kernels']})},
        actual_decoder_kernel_restriction_qualified=False,scientific_qualified=False,clean_timing_qualified=False,
        primary_J_per_token=None,
        scope='Structural read only. Includes all launch-correlated work inside native engine calls, including possible connector/helper work. Outside-step work remains separately counted and semantically unresolved. A mismatch does not identify decoder escape or its cause. Terminal allocation/source/reference/payload/strict monitor/archive admission and trace completeness/semantic review remain external. No clean decoder time or goodput.')
