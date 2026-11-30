"""Read-only structural CUDA-event/launch coverage of three marked windows.

Caller must separately verify actual capture source, full outputs, GPU ownership,
allocation and report hashes. This reader never creates a GPU certificate alone.
"""
from collections import defaultdict
from pathlib import Path
import sqlite3

NAMES=('4_6','31_33','60_62')
SPAN='exact_window_span/'
RECORD='exact_window_record/'


def read(database,actor_pid,gpu_uuid,events_expected=True):
    path=Path(database).resolve();assert path.is_file(),'existing SQLite required'
    assert type(actor_pid) is int and actor_pid>0 and type(events_expected) is bool
    db=sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    try:
        db.execute('PRAGMA query_only=ON')
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        required={'PROCESSES','StringIds','NVTX_EVENTS','TARGET_INFO_GPU','CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_CUDA_EVENT'}
        assert required<=tables,'required export tables absent'
        processes={r['globalPid']:r['pid'] for r in db.execute('SELECT globalPid,pid FROM PROCESSES')}
        actors=[g for g,p in processes.items() if p==actor_pid];assert len(actors)==1,'actor PID absent or ambiguous'
        actor=actors[0]
        def owner(tid):
            value=tid & ~0xffffff;assert value in processes,'thread process map missing';return value
        strings={r['id']:r['value'] for r in db.execute('SELECT id,value FROM StringIds')}
        target=[dict(r) for r in db.execute('SELECT * FROM TARGET_INFO_GPU') if str(r['uuid']).removeprefix('GPU-').lower()==gpu_uuid.removeprefix('GPU-').lower()]
        assert len(target)==1,'physical UUID absent or ambiguous'
        target=target[0];assert 'H200' in target['name'] and target['smCount']==132 and target['l2CacheSize']==62914560
        marks=defaultdict(list);ranges=defaultdict(list)
        for raw in db.execute('SELECT * FROM NVTX_EVENTS'):
            row=dict(raw);text=row.get('text') or strings.get(row.get('textId'))
            if not text or not(text.startswith(SPAN) or text.startswith(RECORD)):continue
            if owner(row['globalTid'])!=actor:continue
            row['label']=text
            if text.startswith(SPAN):
                assert row['end'] in (None,row['start']),'span boundary must be a point mark'
                marks[text].append(row)
            else:
                assert row['end'] is not None and row['end']>=row['start']
                assert row.get('endGlobalTid') in (None,row['globalTid'])
                ranges[text].append(row)
        apis=defaultdict(list)
        for table in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'):
            if table not in tables:continue
            for raw in db.execute('SELECT rowid AS api_rowid,* FROM '+table):
                row=dict(raw)
                if owner(row['globalTid'])!=actor:continue
                row['table']=table;row['name']=strings.get(row.get('nameId'),'')
                apis[row['correlationId']].append(row)
        activities=[];unresolved=[]
        for table,fragment in (('CUPTI_ACTIVITY_KIND_KERNEL','Launch'),('CUPTI_ACTIVITY_KIND_MEMCPY','Memcpy'),('CUPTI_ACTIVITY_KIND_MEMSET','Memset')):
            if table not in tables:continue
            for raw in db.execute('SELECT rowid AS activity_rowid,* FROM '+table):
                row=dict(raw)
                if row['globalPid']!=actor:continue
                candidates=[r for r in apis[row['correlationId']] if fragment.lower() in r['name'].lower()]
                if len(candidates)!=1:
                    unresolved.append(dict(table=table,rowid=row['activity_rowid'],correlationId=row['correlationId'],candidate_APIs=len(candidates)))
                    continue
                api=candidates[0]
                assert api['end']>=api['start'] and row['end']>row['start']
                assert api.get('returnValue',0)==0,'failed launch API'
                row.update(table=table,API=api);activities.append(row)
        event_records=[]
        for raw in db.execute('SELECT rowid AS event_rowid,* FROM CUPTI_ACTIVITY_KIND_CUDA_EVENT'):
            row=dict(raw)
            if row['globalPid']!=actor:continue
            candidates=[r for r in apis[row['correlationId']] if 'eventrecord' in r['name'].lower()]
            if len(candidates)!=1:
                unresolved.append(dict(table='CUDA_EVENT',rowid=row['event_rowid'],correlationId=row['correlationId'],candidate_APIs=len(candidates)))
                continue
            row['API']=candidates[0];event_records.append(row)
        results=[]
        for name in NAMES:
            start=marks[SPAN+name+'/begin'];end=marks[SPAN+name+'/end']
            assert len(start)==len(end)==1,'window span absent or repeated: '+name
            start,end=start[0],end[0]
            assert start['globalTid']==end['globalTid'] and end['start']>start['start']
            selected=[r for r in activities if start['start']<=r['API']['start']<=r['API']['end']<=end['start']]
            kernels=[r for r in selected if r['table']=='CUPTI_ACTIVITY_KIND_KERNEL']
            problems=[]
            if not kernels:problems.append('no actual selected kernels')
            if not any(r.get('graphNodeId') for r in kernels):problems.append('no graph kernels on optimized route')
            devices={r['deviceId'] for r in selected}
            if devices!={target['id']}:problems.append('activity physical device mismatch')
            if any((r.get('greenContextId') or 0)!=0 for r in selected):problems.append('unexpected restricted context')
            if any(r['end']>end['start'] for r in selected):problems.append('GPU activity outlasts selected host return boundary')
            streams={(r['contextId'],r.get('greenContextId') or 0,r['streamId']) for r in selected}
            if len(streams)!=1:problems.append('multiple or missing activity streams; dependencies unproven')
            pair=[]
            for endpoint in ('begin','end'):
                label=RECORD+name+'/'+endpoint
                if not events_expected:
                    if ranges[label]:problems.append('selected CUDA event markers in wall-only control')
                    continue
                marker=ranges[label];assert len(marker)==1,'event record range absent/repeated: '+label
                marker=marker[0]
                found=[r for r in event_records if r['API']['globalTid']==marker['globalTid'] and marker['start']<=r['API']['start']<=r['API']['end']<=marker['end']]
                assert len(found)==1,'event record API correlation missing/ambiguous: '+label
                pair.append(found[0])
            if pair:
                identities={(r['deviceId'],r['contextId'],r.get('greenContextId') or 0,r['streamId']) for r in pair}
                if len(identities)!=1 or next(iter(identities))[0]!=target['id']:problems.append('event pair stream/device mismatch')
                if any((r['contextId'],r.get('greenContextId') or 0,r['streamId']) not in streams for r in pair):problems.append('events do not share the selected kernel/copy stream')
                if not start['start']<=pair[0]['API']['start']<=pair[0]['API']['end']<=pair[1]['API']['start']<=pair[1]['API']['end']<=end['start']:problems.append('event pair order/window mismatch')
                if any(not(pair[0]['API']['end']<=r['API']['start']<=r['API']['end']<=pair[1]['API']['start']) for r in selected):problems.append('selected launch outside event record pair')
            unmarked=[r['event_rowid'] for r in event_records if start['start']<=r['API']['start']<=r['API']['end']<=end['start'] and r not in pair]
            results.append(dict(name=name,host_start_ns=start['start'],host_end_ns=end['start'],kernel_records=len(kernels),
                graph_kernel_records=sum(bool(r.get('graphNodeId')) for r in kernels),copy_or_memset_records=len(selected)-len(kernels),
                streams=[list(x) for x in sorted(streams)],event_record_rows=[r['event_rowid'] for r in pair],
                other_in_scope_CUDA_event_rows=unmarked,
                selected_activity_rows=[dict(table=r['table'],rowid=r['activity_rowid']) for r in selected],problems=problems,passed=not problems))
        passed=not unresolved and all(r['passed'] for r in results)
        return dict(status='structural_window_coverage_passed' if passed else 'structural_window_coverage_rejected',
            database=str(path),actor_pid=actor_pid,exported_actor_globalPid=actor,gpu_uuid=gpu_uuid,
            events_expected=events_expected,windows=results,unresolved_actor_activity=unresolved,
            kernel_event_structure_verified=passed,actual_supervised_GPU_capture_verified=False,
            clean_timing_qualified=False,physical_bandwidth_GB_s=None,primary_J_per_token=None,
            scope='Read-only process/UUID-scoped launch and event-stream structure. Same-stream ordering and completed host boundary required; multi-stream dependencies remain unresolved. Actual source/output/allocation/ownership and immutable report verification remain external; no certificate or timing/bandwidth acceptance from this reader alone.')
    finally:db.close()
