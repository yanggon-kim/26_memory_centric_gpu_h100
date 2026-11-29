"""Reuse closed connector captures for explicit kernel-name activity, never clean time."""
from collections import Counter,defaultdict
import datetime as dt
import hashlib
import itertools
import json
from pathlib import Path
import sqlite3
import sys

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'scripts'))
from h200_connector_timeline import read,union_ns


def family(name):
    if name is None:return 'unresolved_kernel_name'
    if name.startswith('nvjet_sm90_'):return 'name_prefix_nvjet_sm90'
    if 'FlashAttnFwdSm90' in name:return 'name_contains_FlashAttnFwdSm90'
    if name.startswith('ncclDevKernel_SendRecv('):return 'name_prefix_ncclDevKernel_SendRecv'
    return 'other_recorded_names'


def main():
    prep=Path(__file__).parent
    output=prep/'connector_kernel_name_breakdown_16295410'
    for folder in ('results','analysis'):(output/folder).mkdir(parents=True,exist_ok=False)
    inputs={}
    def pin(path):
        path=Path(path).resolve();inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest();return path
    def load(path):return json.loads(pin(path).read_text())
    source=load(prep/'connector_export_recovery_16295410/results/recovery.json')
    assert source['status']=='CPU_recovered_instrumented_structure_passed' and source['structure_passed']
    cert=pin(source['functional_certificate']);assert inputs[str(cert)]==source['functional_certificate_sha256']
    result={'observed_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'job_id':'16295410',
        'classification':'CPU reprocessing of original instrumented connector kernel records',
        'GPU_execution':False,'scientific_performance_qualified':False,'clean_producer_penalty_ratio':None,
        'physical_HBM_or_link_bytes':None,'semantic_per_layer_compute_attributed':False,
        'mapper':'Literal name-prefix/substr partition only; names and unmatched records retained. NVJET is not relabeled as semantic linears; no per-layer or clean timing inference.',
        'rows':[],'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    for saved in source['rows']:
        role=saved['role'];database=pin(saved['database']);assert inputs[str(database)]==saved['database_sha256']
        timeline=read(database,saved['actor_pid'],saved['timeline']['selected_range']['resolved_text'])
        assert not timeline['missing_or_ambiguous_API_kernel_records'] and not timeline['outside_selected_launch_window_kernel_rowids']
        assert not timeline['foreign_kernel_globalPids'] and timeline['nonempty_selected_launch_coverage']
        assert all(timeline[k]==v for k,v in saved['timeline'].items())
        records=timeline['selected_kernels'];groups=defaultdict(list)
        for record in records:groups[family(record['kernel_name'])].append(record)
        summaries=[]
        for category,rows in sorted(groups.items()):
            names=defaultdict(list)
            for row in rows:names[row['kernel_name']].append(row)
            summaries.append({'literal_name_group':category,'records':len(rows),
                'kernel_duration_sum_ns':sum(r['end']-r['start'] for r in rows),
                'GPU_active_union_ns':union_ns([(r['start'],r['end']) for r in rows]),
                'rowids':[r['event_rowid'] for r in rows],
                'names':[{'name':name,'records':len(values),'kernel_duration_sum_ns':sum(r['end']-r['start'] for r in values)}
                         for name,values in sorted(names.items(),key=lambda x:sum(r['end']-r['start'] for r in x[1]),reverse=True)]})
        total=timeline['selected_kernel_duration_sum_ns'];active=timeline['selected_kernel_active_union_ns']
        assert sum(x['records'] for x in summaries)==len(records)
        assert sum(x['kernel_duration_sum_ns'] for x in summaries)==total
        ids=[i for x in summaries for i in x['rowids']];assert len(ids)==len(set(ids))==len(records)
        for group in summaries:
            group['fraction_of_kernel_duration_sum']=group['kernel_duration_sum_ns']/total
            group['fraction_of_GPU_active_union']=group['GPU_active_union_ns']/active
        overlaps=[]
        for a,b in itertools.combinations(sorted(groups),2):
            left=[(r['start'],r['end']) for r in groups[a]];right=[(r['start'],r['end']) for r in groups[b]]
            overlap=union_ns(left)+union_ns(right)-union_ns(left+right);assert overlap>=0
            overlaps.append({'groups':[a,b],'overlap_ns':overlap})
        start=timeline['selected_range']['start'];end=timeline['selected_range']['end']
        clipped=[(max(start,r['start']),min(end,r['end'])) for r in records if max(start,r['start'])<min(end,r['end'])]
        inside=union_ns(clipped);assert 0<=inside<=end-start
        with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as connection:
            connection.execute('PRAGMA query_only=ON')
            nvtx=connection.execute('SELECT COALESCE(n.text,s.value),count(*) FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId GROUP BY COALESCE(n.text,s.value)').fetchall()
        result['rows'].append({'role':role,'gpu_uuid':saved['gpu_uuid'],'actor_pid':saved['actor_pid'],
            'database':str(database),'database_sha256':inputs[str(database)],'selected_request_id':saved['selected_request_id'],
            'selected_range':timeline['selected_range'],'kernel_records':len(records),
            'kernel_duration_sum_ns':total,'GPU_active_union_ns':active,'groups':summaries,'group_overlaps':overlaps,
            'host_NVTX_span_ns':end-start,'recorded_kernel_active_inside_host_NVTX_span_ns':inside,
            'host_NVTX_span_not_covered_by_recorded_kernel_intervals_ns':end-start-inside,
            'uncovered_scope':'May include CPU, copies, blocking, synchronization or idle; not a measured CPU-time, wire-time or per-layer category. Launch-associated GPU activity outside the host span remains separately explicit.',
            'GPU_active_union_outside_host_NVTX_span_ns':active-inside,
            'all_exported_NVTX_resolved_label_counts':nvtx,
            'scope':'One instrumented serialized functional request per role. Counts/sums/unions remain distinct; family unions may overlap and are not additive. No semantic layer attribution or clean deployment/energy/traffic qualification.'})
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in inputs.items())
    result['input_sha256']=inputs;result['original_inputs_unchanged']=True
    (output/'results/breakdown.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Saved connector kernel-name activity','',result['mapper'],'',
        'One instrumented serialized functional request per role from closed job16295410. These data cannot qualify a producer penalty ratio, per-layer compute, deployed latency/goodput, energy or physical HBM/link traffic. Original captures and their rejection/limitations are preserved.','',
        '| Role | Literal name group | Kernel records | Duration sum (ms) | Active union (ms) |',
        '|---|---|---:|---:|---:|']
    for row in result['rows']:
        for group in row['groups']:lines.append(f"| {row['role']} | {group['literal_name_group']} | {group['records']} | {group['kernel_duration_sum_ns']/1e6:.6f} | {group['GPU_active_union_ns']/1e6:.6f} |")
    lines+=['','All kernel records are partitioned exactly once by name; complete names and rowIDs are retained in `../results/breakdown.json`. Pairwise activity overlap is reported explicitly. Duration sums and GPU-active unions have distinct denominators. The host NVTX span not covered by recorded kernel intervals is an unassigned interval, not CPU time or wire time.','',
        'The exported NVTX label inventory contains connector/NCCL/request ranges; it does not establish a semantic transformer-layer compute partition. Full source/functional certificates and database hashes were checked. No GPU was executed and no original archived file was modified.','',
        'Resume: use matching per-layer/submodule launch annotations and copy/sync scope in a future controlled capture, retaining overlapping/unmatched intervals and a separate clean producer comparison.']
    (output/'analysis/report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps([{k:v for k,v in row.items() if k in ('role','kernel_records','kernel_duration_sum_ns','GPU_active_union_ns','host_NVTX_span_ns','host_NVTX_span_not_covered_by_recorded_kernel_intervals_ns')} for row in result['rows']]))


if __name__=='__main__':main()
