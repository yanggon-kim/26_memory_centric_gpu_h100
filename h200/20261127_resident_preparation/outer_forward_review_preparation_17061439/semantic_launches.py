"""Source-bound module observations; trace completeness remains an explicit gate."""
from collections import Counter
import hashlib
import importlib.util
from pathlib import Path
import sqlite3


def module(path):
    spec=importlib.util.spec_from_file_location('r49_frozen_semantic_adapter',path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


def correlate(events,ranges,kernels):
    """Unique labels and host launch containment, never GPU-time containment."""
    from h200_scope_index import ScopeIndex
    event_map={e['label']:e for e in events}
    assert len(event_map)==len(events) and len({e['index'] for e in events})==len(events)
    by_label={}
    for row in ranges:
        label=row['resolved_text']
        assert label in event_map and label not in by_label
        assert row['end']>=row['start'] and row.get('endGlobalTid') in (None,row['globalTid'])
        by_label[label]=row
    assert set(by_label)==set(event_map),'Missing/extra module NVTX callbacks'
    by_index={e['index']:e for e in events}
    for e in events:
        assert e['status']=='closed' and e['pushed'] is True
        if e['parent'] is not None:
            parent=by_label[by_index[e['parent']]['label']];child=by_label[e['label']]
            assert parent['globalTid']==child['globalTid']
            assert parent['start']<=child['start']<=child['end']<=parent['end']
    index=ScopeIndex(ranges);hits=Counter();categories=Counter();unmatched=[];ambiguous=[]
    for kernel in kernels:
        scopes=index.containing(kernel['launch_API'])
        for scope in scopes:hits[scope['resolved_text']]+=1
        if not scopes:
            unmatched.append(kernel['event_rowid']);continue
        duration=min(r['end']-r['start'] for r in scopes)
        smallest=[r for r in scopes if r['end']-r['start']==duration]
        if len(smallest)!=1:ambiguous.append(kernel['event_rowid']);continue
        categories[event_map[smallest[0]['resolved_text']]['category']]+=1
    required=[e for e in events if e['layer'] is not None or e['category']=='model_outer']
    empty=[e['label'] for e in required if not hits[e['label']]]
    return dict(callbacks=len(events),matched_NVTX_ranges=len(ranges),
        required_callbacks_without_kernel_launch=empty,launch_count_by_innermost_category=dict(categories),
        launch_unmatched_kernel_rowids=unmatched,launch_ambiguous_kernel_rowids=ambiguous,
        all_core_callbacks_have_launch_correlated_kernels=not empty and not ambiguous,
        scope='Module callback/launch observations only; outside-model sampler/transport work stays unmatched. No callback GPU-time containment inference.')


def read(base,session,pair,role,files,inputs,timeline,*,normalized_requests):
    helper_path=base/'environment/source_snapshots'/(files['scripts/h200_finite_eager_semantics.py']+'.py')
    assert hashlib.sha256(inputs.data(helper_path)).hexdigest()==files['scripts/h200_finite_eager_semantics.py']
    helper=module(helper_path)
    gate=inputs.read(base/'runs/finite/eager_worker_capture_gate.json')
    path=base/'runs/finite/finite_semantic_modules.json';data=inputs.read(path)
    assert gate['semantic_collector_closed'] is True and gate['finite_semantic_protocol']==helper.PROTOCOL
    assert gate['semantic_receipt_sha256']==hashlib.sha256(inputs.data(path)).hexdigest()
    assert data['protocol']==pair['finite_semantic_protocol']==helper.PROTOCOL
    assert data['actor_pid']==timeline['actor_pid']==gate['actor_pid']
    assert data['role']==role and data['status']=='closed_callbacks_external_trace_review_pending'
    assert [r['id'] for r in normalized_requests]==[r['id'] for r in pair['requests']]
    assert data['capture_descriptor']==helper.descriptor(role,normalized_requests)
    collector=data['collector'];installation=data['installation']
    assert installation['actor_pid']==data['actor_pid'] and installation['bindings']==collector['bindings']
    assert collector['finite_protocol']==helper.PROTOCOL and collector['hooks_removed'] is True
    assert collector['open_range_count']==0 and collector['active_request'] is None
    assert helper.PROTOCOL=='native_finite_eager_module_NVTX_v2_outer_forward'
    assert collector['outer_forward_restored'] is True
    assert collector['outer_dispatch']['mode']=='instance_forward_wrapper'
    assert collector['outer_dispatch']['do_not_compile'] is True
    assert collector['finite_adaptor_sha256']==files['scripts/h200_finite_eager_semantics.py']
    assert collector['actual_loaded_collector_sha256']==files['scripts/h200_native_semantic_ranges.py']
    from h200_native_semantic_ranges import CATEGORIES
    bindings=collector['bindings']
    core=[(b['layer'],b['category']) for b in bindings if b['layer'] is not None]
    assert len(core)==384 and set(core)=={(layer,category) for layer in range(64) for category in CATEGORIES.values()}
    snapshots=data['class_source_snapshots']
    for b in bindings:
        target=Path(snapshots[b['class_source_sha256']])
        assert target==base/'runs/finite/finite_semantic_class_sources'/(b['class_source_sha256']+'.py')
        assert hashlib.sha256(inputs.data(target)).hexdigest()==b['class_source_sha256']
    reproduced=helper.coverage(collector,role)
    assert data['coverage']==reproduced and reproduced['all_expected_callbacks_observed'] is True
    database=Path(timeline['database']);before=hashlib.sha256(database.read_bytes()).hexdigest()
    connection=sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True);connection.row_factory=sqlite3.Row
    try:
        connection.execute('PRAGMA query_only=ON')
        processes={row['globalPid']:row['pid'] for row in connection.execute('SELECT globalPid,pid FROM PROCESSES')}
        strings={row['id']:row['value'] for row in connection.execute('SELECT id,value FROM StringIds')}
        ranges=[]
        for raw in connection.execute('SELECT * FROM NVTX_EVENTS'):
            r=dict(raw);owner=r['globalTid'] & ~0xffffff
            assert owner in processes
            if processes[owner]!=data['actor_pid']:continue
            label=r.get('text') or strings.get(r.get('textId'))
            if label and label.startswith('h200_model/'):
                assert r['end'] is not None
                r['resolved_text']=label;ranges.append(r)
        result=correlate(collector['events'],ranges,timeline['selected_kernels'])
    finally:connection.close()
    diagnostics=helper.profile_diagnostics(database,data['actor_pid'])
    assert hashlib.sha256(database.read_bytes()).hexdigest()==before
    result.update(protocol=helper.PROTOCOL,actor_pid=data['actor_pid'],role=role,
        source_adapter_sha256=files['scripts/h200_finite_eager_semantics.py'],
        coverage=reproduced,profiler_diagnostics=diagnostics,
        database_sha256=before,actual_decoder_kernel_restriction_qualified=False,
        trace_completeness_qualified=False,clean_timing_qualified=False,serving_qualified=False,
        scope='Source-bound callback/NVTX/launch observations. Reverse launch coverage, context/engine scope, functional/closed-monitor/archive gates and profiler diagnostics must be reviewed jointly before semantic completeness admission. No clean latency, goodput, bytes, transfer drain or energy claim.')
    return result
