"""CPU-only future-tree interface probe. Never calls a measurement main."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


def main(args):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'torch' not in sys.modules
    repository=args.repository.resolve();private=args.private.resolve()
    proposal=json.loads(args.proposal.read_text())
    sys.path.insert(0,str(repository/'scripts'))
    spec=importlib.util.spec_from_file_location('preview_private_entry',private/'allocation_entrypoint.py')
    entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
    fixture=dict(proposal,status='activated_for_future_submission')
    identity=entry.source_gate(repository,private,fixture)
    assert not (private/'results/activation.json').exists(), 'preview must not activate a source'
    from h200_finite_dispatch import scope,admission,frozen_eager_entry
    from types import SimpleNamespace
    owner_args=SimpleNamespace(finite_eager_workers=True,finite_distinct_first=False,context=4096,
        reference_engine='eager',spare_native_counter=False)
    assert scope(owner_args) is True and admission(owner_args)==3780
    fixtures=args.fixtures.resolve();bases=[];component=fixtures/'component'
    for index,role in enumerate(('producer','consumer')):
        base=fixtures/('gpu'+str(index));base.mkdir(parents=True,exist_ok=False);bases.append(base)
        session=dict(python=sys.executable,gpu_uuid='GPU-CPU-preview-'+str(index),
            frozen_source_identity=identity,frozen_source_root=str(repository),cuda_home='/CPU-preview-cuda')
        (base/'session.json').write_text(json.dumps(session))
        role_root=component/role;role_root.mkdir(parents=True)
        (role_root/'session.json').write_text(json.dumps(session))
    tokenizer_check=json.loads(args.tokenizer_check.read_text())
    assert tokenizer_check['status']=='CPU_pinned_tokenizer_complete_distinct_C4096_inputs_verified'
    assert tokenizer_check['CUDA_initialized'] is False and tokenizer_check['model_evaluation'] is False
    template=json.loads(args.template.read_text())
    source_tree=ast.parse((repository/'scripts/controlled_vllm_experiments.py').read_text())
    function=next(node for node in source_tree.body if isinstance(node,ast.FunctionDef) and node.name=='main')
    setting_index=next(i for i,node in enumerate(function.body) if isinstance(node,ast.Assign) and
        any(isinstance(target,ast.Name) and target.id=='settings' for target in node.targets))
    settings_fragment=function.body[setting_index:setting_index+4]
    assert isinstance(settings_fragment[-1],ast.Expr) and ast.unparse(settings_fragment[-1].value).startswith('settings.update(')
    with frozen_eager_entry(repository,bases,component) as campaign_main:
        from native_finite_references import eager_control_configs
        import native_finite_actor as actor
        import native_finite_campaign as campaign
        import native_finite_pair as pair_module
        import h200_eager_native_capture as capture
        for loaded in (actor,campaign,pair_module,capture):
            assert Path(loaded.__file__).resolve().parent==repository/'scripts'
        paths=campaign.eager_workload_paths(campaign.__file__)
        configs=eager_control_configs(template,[4096,4096],64,paths)
        for path,row in zip(paths,tokenizer_check['rows']):
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row['input_sha256']
        namespace=dict(config=configs[0],path=Path(configs[0]['model_path']))
        fragment=ast.fix_missing_locations(ast.Module(body=settings_fragment,type_ignores=[]))
        exec(compile(fragment,'actual_controlled_engine_settings','exec'),namespace)
        settings=namespace['settings']
        assert settings['dtype']=='bfloat16' and settings['enforce_eager'] is True
        assert settings['max_num_seqs']==1 and settings['async_scheduling'] is False
        assert settings['tensor_parallel_size']==1 and settings['enable_prefix_caching'] is False
        # Output IDs below are synthetic admission placeholders, never an oracle.
        inputs=dict(engine_settings=settings,requests=[dict(prompt_token_ids=row['prompt_ids'][0],
            expected_output_ids=[0]*64) for row in tokenizer_check['rows']])
        plans=[]
        for arm,count in [('stock',None),('green132',132),('green112',112)]:
            plan=campaign.eager_arm(SimpleNamespace(eager_control_arm=arm,contexts=[4096,4096],generated_tokens=64))
            pair=campaign.apply_eager_arm(dict(protocol='native_distinct_finite_functional_v1',payload_proof=True),plan)
            capture.scope(pair,inputs)
            assert actor.eager_decoder_plan(pair,inputs,'producer') is None
            consumer=actor.eager_decoder_plan(pair,inputs,'consumer')
            assert (consumer['requested_sm_count'] if consumer else None)==count
            plans.append(dict(arm=arm,requested_consumer_sm_count=count))
    assert 'torch' not in sys.modules and not (private/'results/activation.json').exists()
    print(json.dumps(dict(status='CPU_future_source_interfaces_agree_no_activation',numerical_identity=identity,
        numerical_files=342,private_files=3,control_plans=plans,actual_stock_engine_settings_fragment_used=True,
        output_ids_are_synthetic_admission_placeholders=True,torch_imported=False,GPU_execution=False,
        model_evaluation=False,activation_file_created=False)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('repository','private','proposal','fixtures','tokenizer-check','template'):
        parser.add_argument('--'+name,type=Path,required=True)
    main(parser.parse_args())
