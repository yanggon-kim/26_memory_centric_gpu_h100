"""Read-only terminal replay of R42 functional and instrumented CPU gates."""
import ast
import datetime as dt
import json
from pathlib import Path
import sys
import contracts as C
import physical_common as P


def component_readonly(module):
    # Keep the canonical validator verbatim through result construction. Remove
    # only its documented persistence tail; never invoke its writing entrypoint.
    tree=ast.parse(Path(module.__file__).read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='review')
    cut=next(i for i,n in enumerate(function.body) if isinstance(n,ast.Expr)
        and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name)
        and n.value.func.id=='write')
    tail=function.body[cut:]
    assert len(tail)==4 and isinstance(tail[1],ast.With) and isinstance(tail[2],ast.If)
    assert isinstance(tail[3],ast.Return) and isinstance(tail[3].value,ast.Name) and tail[3].value.id=='result'
    assert isinstance(function.body[cut-1],ast.Assign)
    assert function.body[cut-1].targets[0].id=='result'
    function.body=function.body[:cut]+[tail[3]]
    compiled=ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
    scope=dict(vars(module));exec(compile(compiled,module.__file__,'exec'),scope)
    return scope['review']


def review(parent):
    ctx=C.begin(parent)  # Live accounting, strict sealed-member and source gates.
    sys.path.insert(0,str(C.REPO/'scripts'))
    import h200_review_native_transport as transport
    import h200_review_native_model as model
    import h200_review_connector_capture as capture
    import h200_native_semantic_analysis as semantic
    core=parent/(parent.name.removesuffix('_connector32K')+'_native_functional_c32704')
    component=core/'transport';real=core/'model';profile=parent/'connector_semantic'
    results={}
    results['component']=component_readonly(transport)(component)
    assert results['component']==C.load(component/'results/native_component_CPU_review.json')
    assert results['component']['status']=='known_data_transport_functional_review_passed'
    results['functional']=model.review(real,persist=False)
    assert results['functional']==C.load(real/'results/native_model_CPU_review.json')
    assert results['functional']['status']=='native_model_functional_review_passed'
    results['profiled_functional']=model.review(profile,persist=False)
    assert results['profiled_functional']==C.load(profile/'results/native_model_CPU_review.json')
    assert results['profiled_functional']['status']=='native_model_functional_review_passed'
    results['capture']=capture.review(profile)
    assert results['capture']==C.load(profile/'results/connector_capture_CPU_review.json')
    assert results['capture']['status']=='instrumented_capture_structure_passed'
    results['semantic']=semantic.review(profile)
    assert results['semantic']==C.load(profile/'results/semantic_module_CPU_review.json')
    processes=[]
    # Strengthen each accepted raw process with the complete declared supervisor
    # source/snapshot map and closed node-local monitor publication receipt.
    for name,root,label,entry in (
        ('component',component,'native_known_data_transport','h200_native_transport_probe.py'),
        ('functional',real,'native_model_KV_functional','h200_native_model_pilot.py'),
        ('profiled_functional',profile,'native_model_KV_functional','h200_native_model_pilot.py')):
        for role in ('producer','consumer'):
            base=root/role;session=C.load(base/'session.json')
            record=C.load(base/'results/processes'/(label+'.json'))
            assert session['slurm_job_id']==C.JOB and session['frozen_source_identity']==C.NUM
            assert session['gpu_uuid']==ctx['admission']['uuid_roles'][role]
            assert record['actual_loaded_supervisor_source_sha256']==ctx['files']['scripts/h200_session.py']
            scripts={Path(p).name:d for p,d in ctx['files'].items() if Path(p).parent==Path('scripts') and Path(p).suffix=='.py'}
            assert record['script_sha256']==scripts
            for script,digest in scripts.items():assert C.sha(base/'environment/source_snapshots'/(digest+'.py'))==digest
            processes.append(dict(stage=name,role=role,proof=model.verified_process(base,label,entry,session),
                monitor=C.spool_contract(record,session,base)))
    refctx=dict(ctx,root=core/'gpu0',session=C.load(core/'gpu0/session.json'))
    reference,reference_proof=P.reference(refctx,'P0_native_model_reference','controlled_vllm_experiments.py')
    assert reference['cases'][0]['context_length']==32704
    assert all(C.sha(p)==digest for p,digest in ctx['input_sha256'].items()),'sealed inputs changed'
    assert C.sha(C.DECLARATION)==ctx['declaration_sha256']
    return dict(status='terminal_functional_and_instrumented_reviews_reproduced',job_id=C.JOB,
        reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),accounting=ctx['accounting'],
        archive=ctx['archive'],input_sha256=ctx['input_sha256'],numerical_identity=C.NUM,
        reviews=results,processes=processes,reference_proof=reference_proof,
        optimized_semantic_timing_complete=False,clean_producer_penalty_qualified=False,
        serving_qualified=False,primary_J_per_token=None,
        reviewer_sha256={str(p):C.sha(p) for p in [Path(__file__),C.HERE/'contracts.py',C.HERE/'physical_common.py',
            Path(transport.__file__),Path(model.__file__),Path(capture.__file__),Path(semantic.__file__)]})


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=review(a.root.resolve())
    with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k in ('status','job_id','optimized_semantic_timing_complete','serving_qualified')}))
