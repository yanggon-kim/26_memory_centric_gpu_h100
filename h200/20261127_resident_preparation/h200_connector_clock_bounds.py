"""CPU-only conditional clock bounds from existing connector start markers.

The source observer records perf_counter_ns before NVTX push and before pop.
A completed NVTX START is therefore bracketed by that host call's monotonic
start/end. The NVTX END is not bracketed: pop occurs after the end timestamp.
Never use end markers to tighten these bounds. No midpoint or cross-role exact
clock alignment is claimed. All usable anchors participate, including long
ones; an empty intersection rejects the constant-offset hypothesis.
"""
import hashlib
import json
from pathlib import Path
import sqlite3


def bounds(ranges,events):
    assert [e['index'] for e in events]==list(range(len(events)))
    by_label={};errors=[];anchors=[]
    for row in ranges:by_label.setdefault(row['label'],[]).append(row)
    for label,rows in by_label.items():
        parts=label.split('/')
        if len(parts)!=3 or parts[0]!='h200_connector' or not parts[2].isdigit():
            errors.append({'label':label,'reason':'invalid_marker'});continue
        i=int(parts[2])
        if len(rows)!=1 or i>=len(events):
            errors.append({'label':label,'reason':'ambiguous_marker_or_missing_sidecar'});continue
        event=events[i];row=rows[0]
        if parts[1]!=event['owner']+'.'+event['method'] or event['status']=='running':
            errors.append({'label':label,'reason':'sidecar_mismatch_or_incomplete'});continue
        start=event['host_start_monotonic_ns'];end=event['host_end_monotonic_ns']
        nstart=row['start'];nend=row['end']
        if not all(type(t) is int for t in (start,end,nstart,nend)) or end<start or nend<nstart:
            errors.append({'label':label,'reason':'invalid_interval'});continue
        anchors.append({'label':label,'event_index':i,'host_start_monotonic_ns':start,
            'host_end_monotonic_ns':end,'NVTX_start_ns':nstart,
            'offset_lower_ns':start-nstart,'offset_upper_ns':end-nstart,
            'scope':'NVTX start bracket only; post-host-end NVTX pop supplies no upper bound'})
    lower=max((a['offset_lower_ns'] for a in anchors),default=None)
    upper=min((a['offset_upper_ns'] for a in anchors),default=None)
    consistent=bool(anchors) and not errors and lower<=upper
    return {'classification':'Conditional CPU monotonic minus Nsight timestamp offset interval',
        'status':'constant_offset_interval_feasible' if consistent else 'no_qualified_clock_bridge',
        'constant_offset_feasible':consistent,'all_observed_markers_used':not errors,
        'anchor_count':len(anchors),'anchors':anchors,'errors':errors,
        'intersection_lower_ns':lower,'intersection_upper_ns':upper,
        'conditional_offset_interval_ns':[lower,upper] if consistent else None,
        'conditional_interval_width_ns':upper-lower if consistent else None,
        'clock_model_assumption':'A constant offset and equal nanosecond rate over this capture; feasibility is not clock calibration or proof between anchors. Reject inconsistent anchors without dropping outliers.',
        'exact_cross_role_alignment_established':False,'GPU_execution':False,
        'scientific_performance_qualified':False,'physical_link_bytes':None,
        'scope':'Existing host API observation only. Future common-host role comparisons require complete source/PID/UUID/functional/NSYS provenance and both role intervals; retain offset uncertainty, unmatched ranges and overlaps. No clean latency, wire time, layer compute or goodput.'}


def read(database,actor_pid,sidecar):
    database=Path(database).resolve();sidecar=Path(sidecar).resolve()
    assert type(actor_pid) is int and actor_pid>0
    raw=sidecar.read_bytes();spans=json.loads(raw)
    assert spans['actor_pid']==actor_pid
    db=sqlite3.connect(database.as_uri()+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    try:
        db.execute('PRAGMA query_only=ON')
        processes=list(db.execute('SELECT globalPid,pid FROM PROCESSES'))
        mapping={r['globalPid']:r['pid'] for r in processes};assert len(mapping)==len(processes)
        actors=[k for k,v in mapping.items() if v==actor_pid];assert len(actors)==1
        strings={r['id']:r['value'] for r in db.execute('SELECT id,value FROM StringIds')}
        rows=[];incomplete=[]
        for entry in db.execute('SELECT * FROM NVTX_EVENTS'):
            row=dict(entry);base=row['globalTid']&~0xffffff
            assert base in mapping, 'unsupported NVTX thread/process mapping'
            if base!=actors[0]:continue
            label=row.get('text')
            if label is None:label=strings.get(row.get('textId'))
            if not isinstance(label,str) or not label.startswith('h200_connector/'):continue
            if row['end'] is None or row.get('endGlobalTid') not in (None,row['globalTid']):
                incomplete.append(label);continue
            rows.append({'label':label,'start':row['start'],'end':row['end']})
        result=bounds(rows,spans['events'])
        if incomplete:
            result.update(status='no_qualified_clock_bridge',constant_offset_feasible=False,
                conditional_offset_interval_ns=None,conditional_interval_width_ns=None,
                all_observed_markers_used=False)
        result.update(database=str(database),actor_pid=actor_pid,sidecar=str(sidecar),
            sidecar_sha256=hashlib.sha256(raw).hexdigest(),incomplete_or_cross_thread_markers=incomplete,
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        assert hashlib.sha256(sidecar.read_bytes()).hexdigest()==result['sidecar_sha256']
        return result
    finally:db.close()
