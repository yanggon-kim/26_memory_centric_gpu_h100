"""Read-only bidirectional CUDA launch/kernel closure inside an explicit capture.

This proves closure of the exported records, not absence of simultaneous loss
of both records. Actor diagnostics and callback/source/context gates stay separate.
"""
from collections import Counter,defaultdict
import hashlib,json,re,sqlite3
from pathlib import Path

# Observed installed API names have version suffixes. Accept only declared
# single-device kernel-launch families; unknown launch APIs remain blocking.
KERNEL=re.compile(r'(?:cuLaunchKernel(?:Ex)?|cudaLaunchKernel(?:ExC)?)(?:_v[0-9]+)?\Z')
HOST=re.compile(r'(?:cuLaunchHostFunc|cudaLaunchHostFunc)(?:_v[0-9]+)?\Z')
GRAPH=re.compile(r'(?:cuGraphLaunch|cudaGraphLaunch)(?:_v[0-9]+)?\Z')


def closure(apis,kernels,selected):
    assert selected['end']>=selected['start']
    api_by_correlation=defaultdict(list)
    for api in apis:
        assert api['end']>=api['start']
        api_by_correlation[api['correlationId']].append(api)
    selected_apis=[a for a in apis if selected['start']<=a['start']<=a['end']<=selected['end']]
    launch_apis=[a for a in selected_apis if KERNEL.fullmatch(a['name'] or '')]
    graph=[a for a in selected_apis if GRAPH.fullmatch(a['name'] or '')]
    unknown=[a for a in selected_apis if a['name'] and ('Launch' in a['name'] or 'launch' in a['name'])
        and not KERNEL.fullmatch(a['name']) and not HOST.fullmatch(a['name']) and not GRAPH.fullmatch(a['name'])]
    kernel_by_correlation=defaultdict(list)
    for kernel in kernels:
        assert kernel['end']>=kernel['start']
        kernel_by_correlation[kernel['correlationId']].append(kernel)
    absent=[];multiple=[];api_ambiguity=[]
    for a in launch_apis:
        matches=kernel_by_correlation[a['correlationId']]
        identity={k:a[k] for k in ('table','event_rowid','name','correlationId','start','end','globalTid')}
        if not matches:absent.append(identity)
        if len(matches)>1:multiple.append(dict(API=identity,kernel_rowids=[k['event_rowid'] for k in matches]))
        if len(api_by_correlation[a['correlationId']])!=1:api_ambiguity.append(identity)
    unresolved=[];outside=[];inside=[];nonkernel=[];graphs=[]
    for k in kernels:
        candidates=api_by_correlation[k['correlationId']]
        if len(candidates)!=1:
            unresolved.append(dict(kernel_rowid=k['event_rowid'],correlationId=k['correlationId'],API_count=len(candidates)));continue
        a=candidates[0]
        if not selected['start']<=a['start']<=a['end']<=selected['end']:
            outside.append(k['event_rowid']);continue
        inside.append(k['event_rowid'])
        if not KERNEL.fullmatch(a['name'] or ''):nonkernel.append(dict(kernel_rowid=k['event_rowid'],API_name=a['name']))
        if k.get('graphNodeId') not in (None,0):graphs.append(k['event_rowid'])
    passed=bool(launch_apis) and not any((absent,multiple,api_ambiguity,unresolved,outside,nonkernel,graphs,graph,unknown))
    return dict(status='exported_eager_launch_kernel_bijection_observed' if passed else 'exported_eager_launch_kernel_closure_unresolved',
        passed=passed,selected_kernel_launch_APIs=len(launch_apis),selected_API_name_counts=dict(Counter(a['name'] for a in launch_apis)),
        actor_kernel_records=len(kernels),inside_selected_launch_kernel_records=len(inside),
        launch_APIs_without_kernel=absent,launch_APIs_with_multiple_kernels=multiple,ambiguous_API_correlations=api_ambiguity,
        kernels_with_missing_or_ambiguous_API=unresolved,kernel_rowids_outside_capture_launch=outside,
        kernels_linked_to_non_kernel_API=nonkernel,graph_node_kernel_rowids=graphs,selected_graph_launch_APIs=graph,
        unknown_selected_launch_APIs=unknown,trace_completeness_qualified=False,
        scope='Exported actor-scoped record closure only. Simultaneous dropped API+kernel records are not detectable by this check. Profiler diagnostics, exact callback/module coverage, scheduler/context, source/functional/process/monitor and archive gates remain mandatory. No clean latency or physical bytes qualification.')


def read(database,actor_pid,range_name):
    assert type(actor_pid) is int and actor_pid>1
    database=Path(database).resolve();before=hashlib.sha256(database.read_bytes()).hexdigest()
    db=sqlite3.connect(database.as_uri()+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    try:
        db.execute('PRAGMA query_only=ON')
        process_rows=list(db.execute('SELECT globalPid,pid FROM PROCESSES'))
        processes={r['globalPid']:r['pid'] for r in process_rows};assert len(processes)==len(process_rows)
        actors=[p for p,pid in processes.items() if pid==actor_pid];assert len(actors)==1
        actor=actors[0]
        strings={r['id']:r['value'] for r in db.execute('SELECT id,value FROM StringIds')}
        def owner(tid):
            assert type(tid) is int
            base=tid & ~0xffffff;assert base in processes
            return base
        selected=[]
        for raw in db.execute('SELECT * FROM NVTX_EVENTS'):
            r=dict(raw);text=r.get('text') or strings.get(r.get('textId'))
            if owner(r['globalTid'])==actor and text==range_name:
                assert r['end'] is not None and r.get('endGlobalTid') in (None,r['globalTid'])
                selected.append(r)
        assert len(selected)==1
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        apis=[]
        for table in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'):
            if table not in tables:continue
            for raw in db.execute('SELECT rowid AS event_rowid,* FROM '+table):
                a=dict(raw)
                if owner(a['globalTid'])==actor:
                    a['name']=strings.get(a['nameId']);a['table']=table;apis.append(a)
        assert apis
        kernels=[];foreign=[]
        for raw in db.execute('SELECT rowid AS event_rowid,* FROM CUPTI_ACTIVITY_KIND_KERNEL'):
            k=dict(raw);assert k['globalPid'] in processes
            if k['globalPid']==actor:kernels.append(k)
            else:foreign.append(dict(rowid=k['event_rowid'],globalPid=k['globalPid'],pid=processes[k['globalPid']]))
        result=closure(apis,kernels,selected[0]);result.update(database=str(database),database_sha256=before,
            actor_pid=actor_pid,exported_actor_globalPid=actor,selected_range=range_name,foreign_kernel_records=foreign)
        if foreign:result.update(passed=False,status='exported_eager_launch_kernel_closure_unresolved')
    finally:db.close()
    assert hashlib.sha256(database.read_bytes()).hexdigest()==before
    result['input_unchanged']=True
    return result
