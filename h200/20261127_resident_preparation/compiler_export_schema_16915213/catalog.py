"""Static schema catalog of sealed failed R44 exports; no graph execution."""
import ast
import collections
import datetime as dt
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p/'.git').is_dir())
ROOT = REPO/'h200/20261210_job16891958_compiler4096_compilerOrigin'
AUDIT = HERE.parent/'compiler_partial_review_16891958/results/compiler_failure_review.json'
CLOSEOUT = HERE.parent/'allocation_closeout_16891958/results/closeout.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relation(value):
    assert isinstance(value, dict)
    assert all(isinstance(k,str) and isinstance(v,list)
        and all(isinstance(x,str) for x in v) for k,v in value.items())
    return {(key,item) for key,items in value.items() for item in items}


def calls(path, prefixes):
    # Parse generated code but never import, compile or execute it.
    tree = ast.parse(path.read_text(),filename=str(path))
    return [dict(symbol=ast.unparse(node.func),line=node.lineno)
        for node in ast.walk(tree) if isinstance(node,ast.Call)
        and ast.unparse(node.func).startswith(prefixes)]


def main():
    audit = json.loads(AUDIT.read_text())
    closeout = json.loads(CLOSEOUT.read_text())
    assert sha(AUDIT)==closeout['independent_review_sha256'][str(AUDIT.relative_to(REPO))]
    assert audit['job_id']=='16891958' and audit['completed_trials']==0
    assert audit['origin_capture_qualified'] is False
    inputs = {str(AUDIT.relative_to(REPO)):sha(AUDIT),
        str(CLOSEOUT.relative_to(REPO)):sha(CLOSEOUT)}
    exported = {}
    mentions = dict(unified_attention=[],unified_kv_cache_update=[])
    for row in audit['partial_exports']:
        path = ROOT/row['path']
        assert path.is_relative_to(ROOT) and not path.is_symlink()
        assert sha(path)==row['sha256']
        exported[row['path']]=row
        if path.suffix=='.py':
            text=path.read_text()
            for token,paths in mentions.items():
                if token in text:paths.append(row['path'])
    groups = []
    suffix = 'inductor_provenance_tracking_node_mappings.json'
    for relative,row in sorted(exported.items()):
        if not relative.endswith(suffix):
            continue
        path = ROOT/relative
        value = json.loads(path.read_text())
        expected = {'preToPost','postToPre','cppCodeToPost','postToCppCode'}
        assert set(value)==expected
        edges = {key:relation(value[key]) for key in expected}
        folder=path.parent
        runnable=folder/'fx_graph_runnable.py'
        code=folder/'output_code.py'
        for source in (path,runnable,code):
            inputs[str(source.relative_to(REPO))]=sha(source)
        fx_calls=calls(runnable,('torch.ops.',))
        wrapper_calls=calls(code,('extern_kernels.','torch.ops.'))
        emissions=[]
        for site,post in value['cppCodeToPost'].items():
            symbol,index=site.rsplit(':',1)
            assert index.isdigit()
            origins=sorted({source for node in post for source in value['postToPre'].get(node,[])})
            emissions.append(dict(callsite_key=site,symbol=symbol,ordinal=int(index),
                kind='external_wrapper_callsite' if symbol.startswith('extern_kernels.') else 'generated_symbol',
                post_nodes=post,pre_origins=origins,
                post_nodes_without_pre_origin=[node for node in post if node not in value['postToPre']]))
        pre_reverse={(b,a) for a,b in edges['postToPre']}
        code_reverse={(b,a) for a,b in edges['postToCppCode']}
        groups.append(dict(graph=folder.name,provenance_map=relative,
            mapping_sha256=row['sha256'],mapping_key_counts={k:len(v) for k,v in value.items()},
            relation_edge_counts={k:len(v) for k,v in edges.items()},
            pre_post_inverse_edge_difference=sorted(edges['preToPost']^pre_reverse),
            emission_post_inverse_edge_difference=sorted(edges['cppCodeToPost']^code_reverse),
            emissions=emissions,FX_operator_counts=dict(collections.Counter(r['symbol'] for r in fx_calls)),
            wrapper_source_calls=wrapper_calls))
    assert len(groups)==3
    emissions=[row for group in groups for row in group['emissions']]
    result=dict(status='preparatory_failed_export_schema_catalog_only',
        created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),source_job='16891958',
        source_numerical_identity=audit['numerical_identity'],
        GPU_execution=False,generated_graph_execution=False,
        source_completed_trials=0,source_export_files_verified=len(exported),
        mapping_groups=groups,emission_entries=len(emissions),
        emission_kinds=dict(collections.Counter(r['kind'] for r in emissions)),
        source_files_mentioning_external_attention_or_KV=mentions,
        input_sha256=inputs,source_export_sha256={k:v['sha256'] for k,v in exported.items()},
        launch_associations_verified=False,semantic_associations_verified=False,
        timing_qualified=False,serving_qualified=False,primary_J_per_token=None,
        limitations=['The source GPU pilot failed before trials and its actual-configuration ledger certificate.',
            'Emission entries describe source callsites and symbols, not runtime kernel counts or durations.',
            'Repeated external wrapper names require graph and callsite context; do not collapse ordinals.',
            'Source mentions of attention/KV are not verified launch associations or semantic timing coverage.',
            'Fresh source707 native/NSYS output, full64 references, exact graph/launch/tick links and intrusion calibration remain required.'],
        scope='Static parser preparation from checksum-verified sealed partial R44 exports. No numerical pooling or source/runtime association with queued R45.')
    assert all(sha(REPO/path)==digest for path,digest in inputs.items())
    with (HERE/'results/catalog.json').open('x') as stream:
        json.dump(result,stream,indent=2)
        stream.write('\n')
    lines=['# Compiler export schema preparation', '',
        'The failed R44 pilot has zero completed trials. This catalog statically parses '
        'checksum-verified partial exports without importing or executing generated code.', '',
        '| Compiled region | Pre nodes | Post nodes | Emission entries | External wrapper entries |',
        '|---|---:|---:|---:|---:|']
    for group in groups:
        lines.append('| '+group['graph']+' | '+str(group['mapping_key_counts']['preToPost'])+' | '+
            str(group['mapping_key_counts']['postToPre'])+' | '+str(len(group['emissions']))+' | '+
            str(sum(r['kind']=='external_wrapper_callsite' for r in group['emissions']))+' |')
    lines += ['', 'The provenance format links pre/post graph nodes to emitted source symbols '
        'and indexed external wrapper callsites. These entries are not an observed runtime kernel list. '
        'Keep compiled-region identity and the callsite ordinal when names repeat; retain inverse-edge '
        'differences and nodes lacking origins rather than forcing coverage.', '',
        'The readable FX export contains pseudo-Python and failed direct AST parsing; that first probe '
        'is retained in results/first_probe.json and first_probe.py. Runnable FX and generated wrappers '
        'are parsed as text/AST only. No CUDA, generated graph or model execution occurred.', '',
        'Resume with the queued source707 compiler pilot. Require its own native and profiled exports, '
        'full64 references and exact selected launch/tick associations before any semantic attribution. '
        'External library dispatch, graph reuse and fused/unmatched work remain explicit unresolved '
        'categories. Intrusion calibration is required for quantitative timing. R44 partial symbols '
        'cannot be joined to R45 runtime as accepted evidence.', '',
        'Evidence: results/catalog.json, the sealed failed-case audit and the original export hashes.', '']
    with (HERE/'analysis/report.md').open('x') as stream:
        stream.write('\n'.join(lines))
    print(json.dumps({k:result[k] for k in ['status','source_export_files_verified','emission_entries','emission_kinds']}))


if __name__=='__main__':
    main()
