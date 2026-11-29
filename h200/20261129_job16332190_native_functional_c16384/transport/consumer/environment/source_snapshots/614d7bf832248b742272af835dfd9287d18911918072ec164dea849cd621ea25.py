"""Correlate real module scopes with CUDA launch APIs; retain unmatched activity."""
import json
from pathlib import Path
import sqlite3

from h200_priority_campaign import load,sha
from h200_connector_timeline import read,union_ns
from h200_native_semantic_ranges import PROTOCOL,CATEGORIES,EXTRA_MODULES


def associate(timeline, document, ranges, role, request):
    assert document['protocol']==PROTOCOL and document['hooks_removed'] and not document['open_range_count']
    assert document['active_request'] is None
    events=document['events'];assert [e['index'] for e in events]==list(range(len(events)))
    bindings={b['module']:b for b in document['bindings']}
    core=[b for b in bindings.values() if b['layer'] is not None]
    assert len(core)==64*len(CATEGORIES)
    assert {(b['layer'],b['category']) for b in core}=={(l,c) for l in range(64) for c in CATEGORIES.values()}
    assert all(EXTRA_MODULES.get(b['module'])==b['category'] for b in bindings.values() if b['layer'] is None)
    by_label={e['label']:e for e in events};assert len(by_label)==len(events)
    assert len({r['label'] for r in ranges})==len(ranges), 'ambiguous duplicate module NVTX'
    assert {r['label'] for r in ranges}==set(by_label), 'module NVTX/sidecar mismatch'
    for e in events:
        assert e['status']=='closed' and e['pushed'] and e['host_end_unix_ns']>=e['host_start_unix_ns']
        assert (e['role'],e['request_id'],e['mode'],e['trial'])==(role,request,'metadata_control',3)
        assert e['label']==f'h200_model/{e["index"]}/{e["category"]}/{e["module"]}'
        assert all(e[k]==v for k,v in bindings[e['module']].items())
    groups={};unmatched=[];ambiguous=[];assignments=[]
    for k in timeline['selected_kernels']:
        api=k['launch_API']
        scopes=[r for r in ranges if r['globalTid']==api['globalTid'] and r['start']<=api['start']<=api['end']<=r['end']]
        closest=[]
        if scopes:
            length=min(r['end']-r['start'] for r in scopes)
            closest=[r for r in scopes if r['end']-r['start']==length]
        event=by_label[closest[0]['label']] if len(closest)==1 else None
        if len(closest)>1:ambiguous.append(k['event_rowid'])
        connector=k['innermost_connector_NVTX']
        category='connector_scope' if connector else event['category'] if event else 'unattributed'
        if category=='unattributed':unmatched.append(k['event_rowid'])
        groups.setdefault(category,[]).append((k['start'],k['end']))
        assignments.append({'kernel_rowid':k['event_rowid'],'category':category,
            'module_event_index':event['index'] if event else None,'module':event['module'] if event else None,
            'connector_scope':connector,'module_and_connector_overlap':bool(event and connector)})
    categories={name:{'kernel_records':len(intervals),'kernel_duration_sum_ns':sum(b-a for a,b in intervals),
        'kernel_active_union_ns':union_ns(intervals)} for name,intervals in groups.items()}
    assert sum(c['kernel_records'] for c in categories.values())==len(timeline['selected_kernels'])
    return {'role':role,'selected_request_id':request,'module_callback_events':len(events),
        'observed_module_paths':sorted({e['module'] for e in events}),
        'unobserved_module_paths':sorted(set(bindings)-{e['module'] for e in events}),
        'categories':categories,'assignments':assignments,'unattributed_kernel_rowids':unmatched,
        'ambiguous_module_kernel_rowids':ambiguous,'semantic_launch_coverage_present':any(a['module_event_index'] is not None for a in assignments),
        'all_selected_launches_scope_classified':bool(assignments) and not unmatched and not ambiguous,
        'complete_semantic_launch_coverage':bool(assignments) and not unmatched and not ambiguous
            and set(bindings)=={e['module'] for e in events}
            and any(a['module_event_index'] is not None for a in assignments),
        'instrumented_only':True,'clean_producer_penalty':None,'physical_bytes':None,
        'scope':'Exclusive launch-scope partition: a connector scope takes precedence, while overlapping module association is retained. Kernel unions across categories can overlap and are not additive wall fractions. Attention backend includes inseparable KV work. Missing/graph-bypassed callbacks remain unattributed; callbacks may alter compilation. No original optimized clean compute, wire time, serving or energy inference.'}


def review(root):
    root=Path(root).resolve();pair=load(root/'pair.json');assert pair['semantic_module_protocol']==PROTOCOL
    structural=load(root/'results/connector_capture_CPU_review.json');assert structural['structure_passed']
    from h200_review_connector_capture import review as structural_review
    assert structural_review(root)==structural, 'independently reproduced structural/source/functional gates required'
    rows=[];inputs={}
    for role in ('producer','consumer'):
        base=root/role;run=load(base/'runs/model/run.json');gate=load(base/'runs/model/profiler_capture_gate.json')
        path=base/'runs/model/semantic_module_spans.json';document=load(path)
        process=load(base/'results/processes/native_model_KV_functional.json')
        assert document['actual_loaded_collector_sha256']==process['script_sha256']['h200_native_semantic_ranges.py']
        checked_classes={}
        for binding in document['bindings']:
            assert binding['class_source'] and binding['class_source_sha256']
            digest=binding['class_source_sha256']
            if digest not in checked_classes:
                snapshot=base/'runs/model/semantic_class_sources'/(digest+'.py')
                assert sha(snapshot)==digest, 'preserved module class source changed'
                checked_classes[digest]=str(snapshot);inputs[str(snapshot)]=digest
        dbpath=base/'profiles/connector.sqlite'
        selected=run['trials'][3];assert selected['status']=='functional_phase_passed'
        timeline=read(dbpath,gate['actor_pid'],'h200_connector_metadata_request/'+selected['request_id'])
        db=sqlite3.connect(dbpath.as_uri()+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
        try:
            db.execute('PRAGMA query_only=ON');strings={r['id']:r['value'] for r in db.execute('select id,value from StringIds')};ranges=[]
            for raw in db.execute('select * from NVTX_EVENTS'):
                r=dict(raw);label=r.get('text') or strings.get(r.get('textId'))
                if not label or not label.startswith('h200_model/'):continue
                assert r['globalTid'] & ~0xffffff==timeline['exported_actor_globalPid'] and r['end'] is not None
                assert r.get('endGlobalTid') in (None,r['globalTid'])
                ranges.append({'label':label,'globalTid':r['globalTid'],'start':r['start'],'end':r['end']})
        finally:db.close()
        rows.append(associate(timeline,document,ranges,role,selected['request_id']))
        for p in (root/'pair.json',root/'results/connector_capture_CPU_review.json',path,dbpath,base/'runs/model/run.json',base/'runs/model/profiler_capture_gate.json'):inputs[str(p)]=sha(p)
    return {'protocol':PROTOCOL,'classification':'CPU attribution of instrumented actual GPU activity',
        'rows':rows,'input_sha256':inputs,'clean_timing_qualified':False,
        'serving_qualified':False,'primary_J_per_token':None,
        'scope':'Structural/functional/source/isolation gates precede module attribution. Partial coverage is a diagnostic result, never complete optimized semantic timing.'}
