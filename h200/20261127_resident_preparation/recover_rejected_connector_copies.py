"""CPU-only copy-record reconciliation; original isolation rejection retained."""
import hashlib
import json
from pathlib import Path
import sys

PREP=Path(__file__).resolve().parent
sys.path.insert(0,str(PREP.parents[1]/'scripts'))
from h200_connector_copy_timeline import read_copies


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(source,output):
    source=Path(source).resolve();output=Path(output).resolve()
    assert source.is_relative_to(PREP) and output.is_relative_to(PREP) and not output.exists()
    recovered=json.loads((source/'recovery.json').read_text())
    assert recovered['status']=='rejected_isolation_CPU_diagnostics_recovered'
    assert recovered['isolation_qualified'] is False
    original=Path(recovered['source_root']);pair=json.loads((original/'pair.json').read_text())
    output.mkdir();(output/'results').mkdir();(output/'analysis').mkdir()
    rows=[]
    for role in recovered['rows']:
        database=Path(role['database']);assert sha(database)==role['database_sha256']
        copies=read_copies(database,role['actor_pid'],role['timeline']['selected_range']['resolved_text'])
        run_path=original/role['role']/'runs/model/run.json';run=json.loads(run_path.read_text())
        assert any(p['path']==str(run_path) and p['sha256']==sha(run_path) for p in recovered['archived_inputs'])
        selected=run['trials'][3];assert selected['request_id']==role['selected_request_id']
        pool=selected['host_pool_events']
        host={op:sum(e.get('requested_tensor_bytes',0) for e in pool if e['operation']==op)
            for op in ('store_tensor','load_tensor')}
        methods={}
        for copy in copies['selected_copies']:
            label=copy['innermost_connector_NVTX']
            name=label.split('/')[1] if label is not None else 'unmatched'
            key=name+' / '+copy['copy_kind']['name']
            row=methods.setdefault(key,{'copy_records':0,'literal_bytes_field_sum':0,'event_rowids':[]})
            row['copy_records']+=1;row['literal_bytes_field_sum']+=copy['bytes'];row['event_rowids'].append(copy['event_rowid'])
        record={'role':role['role'],'isolation_qualified':False,'scientific_performance_qualified':False,
            'source_database_sha256':sha(database),'source_run_sha256':sha(run_path),
            'selected_request_id':selected['request_id'],'recorded_host_pool_requested_bytes':host,
            'literal_copy_diagnostics':copies,'by_innermost_NVTX_scope_and_copy_kind':methods,
            'physical_HBM_bytes':None,'physical_link_bytes':None}
        path=output/'results'/(role['role']+'_copies.json');path.write_text(json.dumps(record,indent=2)+'\n')
        rows.append({'role':role['role'],'output':str(path),'sha256':sha(path),'host_pool':host,
            'by_copy_kind':copies['by_copy_kind'],'by_scope':methods,
            'unresolved':len(copies['unresolved_launch_copy_records']),
            'outside':len(copies['outside_selected_launch_window_copy_rowids']),
            'copyCount_not_single':len(copies.get('copy_count_not_single_record_rowids',[]))})
    summary={'classification':'Literal CUDA activity bytes and host-API payload reconciliation, diagnostic only',
        'source_recovery':str(source/'recovery.json'),'source_recovery_sha256':sha(source/'recovery.json'),
        'original_archive_sha256':recovered['source_archive_sha256'],
        'copy_reader_sha256':sha(PREP/'h200_connector_copy_timeline.py'),
        'kernel_reader_sha256':sha(PREP.parents[1]/'scripts/h200_connector_timeline.py'),
        'implementation_sha256':sha(__file__),'rows':rows,'isolation_qualified':False,
        'scientific_performance_qualified':False,'GPU_execution':False,'physical_HBM_bytes':None,
        'physical_link_bytes':None,'scope':'Original consumer rejection remains binding. bytes is summed literally per exported copy record; never multiplied by copyCount. NVTX scopes do not establish request ownership or semantic layer compute. Host pool counts are API payload bytes, not physical HBM/NVLink traffic. One instrumented request, no clean latency/BW/goodput/energy claim.'}
    (output/'results/summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# Rejected-isolation CUDA copy diagnostics','',
        'The original consumer remains rejected for its final unavailable ancestry sample. All numbers below are diagnostic observations from one instrumented metadata request, not a qualified traffic or performance comparison. No new GPU work ran.','',
        '## Literal exported copy records','',
        '| Role | Exported kind | Copy records | Sum of literal bytes fields | Duration sum (ms) | Active union (ms) |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for role in rows:
        for name,kind in role['by_copy_kind'].items():
            lines.append('| '+role['role']+' | '+name+' | '+str(kind['copy_records'])+' | '+str(kind['bytes_field_sum'])+' | '+format(kind['duration_sum_ns']/1e6,'.6f')+' | '+format(kind['active_union_ns']/1e6,'.6f')+' |')
    lines+=['','These are the exported CUDA activity bytes fields. They are not physical DRAM/HBM/link bytes or calibrated bandwidth. copyCount is retained without multiplying bytes; its semantics are not qualified. A missing copy table is unavailable rather than measured zero.','',
        '## Host-pool API payloads and launch scopes','',
        '| Role | Selected-request store payload (bytes) | Selected-request load payload (bytes) | Unresolved launches | Outside-window launches | Non-single copyCount records |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for role in rows:
        lines.append('| '+role['role']+' | '+str(role['host_pool']['store_tensor'])+' | '+str(role['host_pool']['load_tensor'])+' | '+str(role['unresolved'])+' | '+str(role['outside'])+' | '+str(role['copyCount_not_single'])+' |')
    lines+=['','| Role | Innermost observed API scope / exported copy kind | Records | Literal bytes fields |',
        '| --- | --- | ---: | ---: |']
    for role in rows:
        for name,entry in role['by_scope'].items():
            lines.append('| '+role['role']+' | '+name+' | '+str(entry['copy_records'])+' | '+str(entry['literal_bytes_field_sum'])+' |')
    lines+=['','Numeric agreement of scoped copy totals with recorded host payload counts is a reconciliation only. Per-event request ownership can remain unassigned in the NVTX sidecar. NCCL device kernels, unmatched copies, metadata/bookkeeping, overlapping intervals and missing event kinds must remain separate; no wire-time or producer-penalty attribution follows from summing API names.','',
        '## Evidence and reproduction','',
        '- Original capture archive SHA256: '+recovered['source_archive_sha256'],
        '- Source SQLite exports and request ledgers are pinned by the already archived rejected-isolation recovery. Current bytes are rehashed before parsing.',
        '- Source/reproducer hashes, complete copy rows, unresolved records and exact request IDs are in results/summary.json and per-role JSON files.',
        '- Reproducer: /usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -B h200/20261127_resident_preparation/recover_rejected_connector_copies.py '+str(source)+' '+str(output)+'_fresh',
        '- Resume: obtain a fresh complete current-pair capture that passes the original strict source/functional/isolation/coverage gates, calibrate instrumentation, and acquire physical counters before bandwidth/traffic or clean timing conclusions.']
    (output/'analysis/report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'output':str(output),'rows':rows,'isolation_qualified':False}))


if __name__=='__main__':main(sys.argv[1],sys.argv[2])
