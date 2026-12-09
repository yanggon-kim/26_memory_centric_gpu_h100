"""Read-only R42 consumer graph-pattern audit; no semantic/tick inference."""
import collections
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def identity(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

def main():
    source=PREP/'connector_review_16847329/results/terminal_functional_review.json'
    spec=importlib.util.spec_from_file_location('graph_pattern_archive',PREP/'allocation_closeout_16473859/review.py')
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    archive=reader.verify_archive(source.parent.parent)
    catalog=load(HERE/'results/catalog.json');assert sha(source)==catalog['source_review_sha256']
    data=load(source);assert data['status']=='terminal_functional_and_instrumented_reviews_reproduced'
    capture=next(r for r in data['reviews']['capture']['rows'] if r['role']=='consumer')
    semantic=next(r for r in data['reviews']['semantic']['rows'] if r['role']=='consumer')
    unmatched=set(semantic['unattributed_kernel_rowids']);groups=collections.defaultdict(list)
    for kernel in capture['timeline']['selected_kernels']:
        api=kernel['launch_API']
        if api['name']=='cudaGraphLaunch_v10000':
            assert kernel['event_rowid'] in unmatched and kernel['graphNodeId'] is not None
            groups[(api['globalTid'],api['start'],api['end'])].append(kernel)
    assert groups
    fields=('kernel_name','gridX','gridY','gridZ','blockX','blockY','blockZ')
    rows=[]
    for index,(api,kernels) in enumerate(sorted(groups.items(),key=lambda item:item[0][1])):
        ordered=sorted(kernels,key=lambda k:(k['graphNodeId'],k['event_rowid']))
        rows.append(dict(observed_launch_ordinal=index,launch_API=dict(globalTid=api[0],start=api[1],end=api[2]),
            kernel_records=len(kernels),unique_graph_node_ids=len({k['graphNodeId'] for k in kernels}),
            graph_node_set_sha256=identity(sorted({k['graphNodeId'] for k in kernels})),
            node_name_geometry_sha256=identity([[k['graphNodeId'],*[k[f] for f in fields]] for k in ordered])))
    model_certificate=data['reviews']['profiled_functional']
    role=next(r for r in model_certificate['roles'] if r['role']=='consumer')
    run=Path(role['run']);assert sha(run)==role['run_sha256']
    selected=load(run)['trials'][3]
    assert selected['status']=='functional_phase_passed' and selected['mode']=='metadata_control' and selected['trial']==3
    outputs=len(selected['outputs'])
    summary=dict(graph_launch_API_groups=len(rows),graph_kernel_records=sum(r['kernel_records'] for r in rows),
        kernel_count_histogram=dict(collections.Counter(r['kernel_records'] for r in rows)),
        distinct_observed_graph_node_sets=len({r['graph_node_set_sha256'] for r in rows}),
        distinct_node_name_geometry_signatures=len({r['node_name_geometry_sha256'] for r in rows}),
        canonical_consumer_output_records=outputs,per_tick_launch_bijection_verified=False)
    result=dict(status='retained_consumer_graph_pattern_audited',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        source_review=str(source),source_review_sha256=sha(source),archive=archive,
        selected_run=str(run),selected_run_sha256=sha(run),source_job='16847329',summary=summary,launches=rows,
        implementation_sha256=sha(Path(__file__)),GPU_execution=False,new_scientific_qualification=False,
        scope='Exact observed API grouping and within-capture node/name/geometry patterns only. Equal launch and output counts do not prove a per-tick bijection. Stable node sets do not prove a unique graph-executable object or semantic categories. No clean time, producer penalty, physical bytes, goodput or energy inference.')
    with (HERE/'results/graph_pattern.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    report=['# Retained R42 consumer graph pattern','',result['scope'],'',
        f"Observed {summary['graph_launch_API_groups']} graph launch API groups containing {summary['graph_kernel_records']} unmatched kernel records. Per-launch kernel-count histogram: {summary['kernel_count_histogram']}.",
        f"Distinct observed node sets: {summary['distinct_observed_graph_node_sets']}; distinct node/name/launch-geometry signatures: {summary['distinct_node_name_geometry_signatures']}. Selected consumer output records: {outputs}.",'',
        'This supports bounding an initial compiler-provenance pilot to one observed graph-node structure, then checking repeated-launch consistency. It does not establish semantic origins or per-step association. The producer has a separate direct-launch gap; the proposed repair must still cover that path. All original unmatched counts remain unchanged.']
    (HERE/'analysis/graph_pattern.md').write_text('\n'.join(report)+'\n')
    print(json.dumps(summary))

if __name__=='__main__':main()
