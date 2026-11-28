"""CPU copy/payload reconciliation of R14's archived instrumented capture.

No GPU execution or alteration of archived inputs. The bytes field stays a
literal CUDA activity field, distinct from physical traffic and bandwidth.
"""
import hashlib
import json
from pathlib import Path
import sys
import tarfile

PREP=Path(__file__).resolve().parent
REPO=PREP.parents[1]
sys.path.insert(0,str(REPO/'scripts'))
from h200_connector_copy_timeline import read_copies
from h200_priority_campaign import load,sha,write,limitation


def main():
    source=PREP/'connector_export_recovery_16295410'
    recovery_path=source/'results/recovery.json';recovered=load(recovery_path)
    assert recovered['status']=='CPU_recovered_instrumented_structure_passed'
    assert recovered['structure_passed'] and recovered['original_inputs_rehashed_after_export']
    original=REPO/'h200/20261128_job16295410_native_functional_c16384_connector_capture'
    output=PREP/'connector_copy_reconciliation_16295410';assert not output.exists()
    receipt=next(source.glob('results/archive_transfer_*.json'));archive=load(receipt)
    assert archive['status']=='archive_transfer_verified' and archive['every_archive_member_verified']
    assert sha(Path(archive['archive']))==archive['archive_sha256']==archive['destination_sha256']
    assert sha(Path(archive['source_manifest']))==archive['manifest_sha256']
    members={r['path']:r for r in load(archive['source_manifest'])['files']}
    inputs=['results/recovery.json','results/functional_CPU_review.json','results/actor_completion_verification.json']
    inputs+=['results/'+r+'.sqlite' for r in ('producer','consumer')]
    with tarfile.open(archive['archive'],'r:gz') as bundle:
        for name in inputs:
            expected=members[name]['sha256'];assert sha(source/name)==expected
            assert hashlib.sha256(bundle.extractfile(source.name+'/'+name).read()).hexdigest()==expected
    functional=load(source/'results/functional_CPU_review.json')
    assert functional['status']=='native_model_functional_review_passed' and not functional['errors'] and len(functional['requests'])==12
    output.mkdir();(output/'results').mkdir();(output/'analysis').mkdir()
    rows=[]
    for role in recovered['rows']:
        database=Path(role['database']);assert sha(database)==role['database_sha256']
        copies=read_copies(database,role['actor_pid'],role['timeline']['selected_range']['resolved_text'])
        run_path=original/role['role']/'runs/model/run.json';run=load(run_path)
        assert any(p['path']==str(run_path) and p['sha256']==sha(run_path) for p in recovered['archived_inputs'])
        selected=run['trials'][3];assert selected['request_id']==role['selected_request_id']
        host={op:sum(e.get('requested_tensor_bytes',0) for e in selected['host_pool_events'] if e['operation']==op)
            for op in ('store_tensor','load_tensor')}
        methods={}
        for copy in copies['selected_copies']:
            label=copy['innermost_connector_NVTX'];name=label.split('/')[1] if label is not None else 'unmatched'
            key=name+' / '+copy['copy_kind']['name']
            row=methods.setdefault(key,{'copy_records':0,'literal_bytes_field_sum':0,'event_rowids':[]})
            row['copy_records']+=1;row['literal_bytes_field_sum']+=copy['bytes'];row['event_rowids'].append(copy['event_rowid'])
        record={'role':role['role'],'selected_request_id':selected['request_id'],'source_database_sha256':sha(database),
            'source_run_sha256':sha(run_path),'recorded_host_pool_requested_bytes':host,
            'literal_copy_diagnostics':copies,'by_innermost_NVTX_scope_and_copy_kind':methods,
            'sampled_original_GPU_monitor_and_completion_gate_passed':True,'scientific_performance_qualified':False,
            'physical_HBM_bytes':None,'physical_link_bytes':None}
        path=output/'results'/(role['role']+'_copies.json');write(path,record)
        rows.append({'role':role['role'],'output':str(path),'sha256':sha(path),'host_pool':host,
            'copy_table_available':copies['copy_table_available'],'by_copy_kind':copies['by_copy_kind'],'by_scope':methods,
            'unresolved':len(copies['unresolved_launch_copy_records']),
            'outside':len(copies['outside_selected_launch_window_copy_rowids']),
            'foreign_owners':copies['foreign_copy_globalPids'],
            'copyCount_not_single':len(copies.get('copy_count_not_single_record_rowids',[]))})
        assert sha(database)==role['database_sha256']
    assert all(sha(source/name)==members[name]['sha256'] for name in inputs)
    summary={'classification':'Literal exported CUDA copy records reconciled with host-API payloads; instrumented functional scope',
        'job_id':'16295410','source_recovery':str(recovery_path),'source_recovery_sha256':sha(recovery_path),
        'source_CPU_recovery_archive_sha256':archive['archive_sha256'],'source_archived_members_reverified':inputs,
        'copy_reader_sha256':sha(PREP/'h200_connector_copy_timeline.py'),
        'kernel_reader_sha256':sha(REPO/'scripts/h200_connector_timeline.py'),'implementation_sha256':sha(Path(__file__)),
        'rows':rows,'GPU_execution':False,'scientific_performance_qualified':False,
        'physical_HBM_bytes':None,'physical_link_bytes':None,'primary_J_per_token':None,
        'scope':'One instrumented metadata request on each role. bytes summed literally once per CUDA activity record, never multiplied by copyCount. Host API payloads, exported activity bytes and physical DRAM/link traffic are different quantities. API names do not establish request ownership or semantic compute; unmatched copies and overlapping intervals remain explicit. No clean latency, calibrated bandwidth, deployment goodput or energy claim.'}
    write(output/'results/summary.json',summary)
    lines=['# R14 CUDA copy and host-payload reconciliation','',
        'Both original GPU actors passed the full functional, source, sampled monitor and synchronized-completion gates. This CPU analysis uses only archived reports and ledgers; no new GPU work ran. All counts below describe one instrumented metadata request per role.','',
        '| Role | Exported copy kind | Records | Literal bytes fields | Duration sum ms | Active union ms |',
        '|---|---|---:|---:|---:|---:|']
    for role in rows:
        for name,kind in role['by_copy_kind'].items():
            lines.append(f"| {role['role']} | {name} | {kind['copy_records']} | {kind['bytes_field_sum']} | {kind['duration_sum_ns']/1e6:.6f} | {kind['active_union_ns']/1e6:.6f} |")
    lines+=['','A missing copy table means unavailable, not measured zero. `bytes` is the literal exported activity field and is never multiplied by `copyCount`. These are not physical HBM/NVLink counters or calibrated bandwidth.','',
        '| Role | Recorded store payload bytes | Recorded load payload bytes | Unresolved launches | Outside launches | Non-single copyCount |',
        '|---|---:|---:|---:|---:|---:|']
    for role in rows:lines.append(f"| {role['role']} | {role['host_pool']['store_tensor']} | {role['host_pool']['load_tensor']} | {role['unresolved']} | {role['outside']} | {role['copyCount_not_single']} |")
    lines+=['','| Role | Observed API scope / exported kind | Records | Literal bytes fields |','|---|---|---:|---:|']
    for role in rows:
        for name,entry in role['by_scope'].items():lines.append(f"| {role['role']} | {name} | {entry['copy_records']} | {entry['literal_bytes_field_sum']} |")
    lines+=['','Numeric agreement between scoped copy totals and recorded host payloads is a reconciliation. Unassigned event ownership remains unassigned. The functional route serializes handoff and is instrumented; this is not a loaded serving or clean producer-penalty measurement. Durations overlap and cannot be summed as an end-to-end breakdown.','',
        'Source archive, SQLite, ledger, helper and reproducer hashes are in `results/summary.json`. Complete copy rows and unresolved events are retained in the per-role JSON files.','',
        'Reproduction command: `/usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -B h200/20261127_resident_preparation/reconcile_connector_copies_16295410.py`. Immutable output means another run needs a newly versioned output root.']
    (output/'analysis/report.md').write_text('\n'.join(lines)+'\n')
    limitation(output,'R14_copy_payload_scope','Literal CUDA activity bytes and host-spill payloads can be reconciled, but do not measure physical HBM/link traffic or clean transfer bandwidth',
        'results/summary.json and complete per-role copy records; archived source members reverified before/after CPU analysis',
        'Process-scoped CUDA API correlation and same-thread NVTX association; all unmatched/unresolved/outside records and copyCount retained; no byte multiplier or GPU execution',
        'Acquire matched physical counters and independent instrumentation calibration in a separately admitted case before bandwidth, wire-time or deployment claims. Keep current queued job and its frozen numerical sources unchanged.')
    print(json.dumps({'rows':len(rows),'output':str(output),'GPU_execution':False,'scientific_performance_qualified':False}))


if __name__=='__main__':main()
