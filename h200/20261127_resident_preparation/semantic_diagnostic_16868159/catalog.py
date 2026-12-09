"""CPU-only catalog of R42 unmatched kernel names; no semantic reclassification."""
import collections
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    source=PREP/'connector_review_16847329/results/terminal_functional_review.json'
    spec=importlib.util.spec_from_file_location('catalog_strict_archive',PREP/'allocation_closeout_16473859/review.py')
    archive=importlib.util.module_from_spec(spec);spec.loader.exec_module(archive)
    proof=archive.verify_archive(source.parent.parent)
    data=load(source);assert data['status']=='terminal_functional_and_instrumented_reviews_reproduced'
    semantic={r['role']:r for r in data['reviews']['semantic']['rows']};rows=[]
    for capture in data['reviews']['capture']['rows']:
        role=capture['role'];annotation=semantic[role]
        kernels=capture['timeline']['selected_kernels']
        assignments={a['kernel_rowid']:a for a in annotation['assignments']}
        assert len(assignments)==len(kernels) and set(assignments)=={k['event_rowid'] for k in kernels}
        unmatched=set(annotation['unattributed_kernel_rowids'])
        groups={};api=collections.Counter();graph_nodes=0
        for k in kernels:
            if k['event_rowid'] not in unmatched:continue
            assert assignments[k['event_rowid']]['category']=='unattributed'
            name=k['kernel_name'];g=groups.setdefault(name,dict(kernel_records=0,instrumented_duration_sum_ns=0,
                launch_API_counts=collections.Counter(),nonnull_graph_node_ids=0))
            g['kernel_records']+=1;g['instrumented_duration_sum_ns']+=k['end']-k['start']
            g['launch_API_counts'][k['launch_API']['name']]+=1;api[k['launch_API']['name']]+=1
            if k.get('graphNodeId') is not None:g['nonnull_graph_node_ids']+=1;graph_nodes+=1
        assert sum(g['kernel_records'] for g in groups.values())==len(unmatched)
        rows.append(dict(role=role,selected_kernel_records=len(kernels),unattributed_kernel_records=len(unmatched),
            observed_module_paths=annotation['observed_module_paths'],unobserved_module_paths=annotation['unobserved_module_paths'],
            missing_module_path_count=len(annotation['unobserved_module_paths']),module_callback_events=annotation['module_callback_events'],
            launch_API_counts=api,nonnull_graph_node_ids=graph_nodes,
            kernel_catalog=[dict(kernel_name=n,**v) for n,v in sorted(groups.items(),key=lambda item:-item[1]['instrumented_duration_sum_ns'])]))
    result=dict(status='retained_unattributed_kernel_catalog',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        source_job='16847329',GPU_execution=False,new_scientific_qualification=False,
        source_review=str(source),source_review_sha256=sha(source),source_archive=proof,rows=rows,
        implementation_sha256=sha(Path(__file__)),
        scope='Derived only from the sealed, independently reproduced R42 instrumented capture. Kernel names and launch APIs are not proof of semantic module/category, layer identity or clean performance. Duration sums include overlap and profiler intrusion; no wall fractions, producer penalty, goodput, bandwidth or energy claim.')
    with (HERE/'results/catalog.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    report=['# R42 unmatched launch diagnostic','',result['scope'],'']
    for row in rows:
        report += [f"{row['role']}: {row['unattributed_kernel_records']} of {row['selected_kernel_records']} selected kernels remain unattributed; {row['missing_module_path_count']} module paths unobserved. Observed module paths: {', '.join(row['observed_module_paths'])}.",
            f"Unmatched launch APIs: {dict(row['launch_API_counts'])}; nonnull graph node IDs: {row['nonnull_graph_node_ids']}.",'']
    report += ['A successor attribution repair must observe the actual execution path for the missing modules. Repeating Python forward hooks unchanged is unsupported by these results. Preserve the verified eager curve under its own label. Any compiled-operation or graph-node mapping needs pinned source, an explicit fused/other/unmatched category, exact request/tick association and independent instrumentation calibration before a clean producer-cost comparison. Kernel-name matching alone will not close that gate.','',
        'Current allocation work remains the separate physical-first16K/32K traffic job16868159. This CPU catalog changes neither its source nor its measurement protocol.']
    (HERE/'analysis/report.md').write_text('\n'.join(report)+'\n')
    print(json.dumps({r['role']:dict(unattributed=r['unattributed_kernel_records'],launch_APIs=r['launch_API_counts'],nonnull_graph_node_ids=r['nonnull_graph_node_ids']) for r in rows}))

if __name__=='__main__':main()
