"""Unsubmitted distinct-input reference acquisition for a finite native pilot.

Runs independent correctness references on the two explicitly owned devices.
No Slurm submission, source promotion, performance admission or seed change.
"""
import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def reference_config(template, context, generated_tokens=64):
    from native_actor_inputs import MODEL, REVISION, CONFIG
    assert template['model_id']==MODEL and template['model_revision']==REVISION
    assert template['config_sha256']==CONFIG and template['precision']=='BF16' and template['seed']==20261013
    assert type(context) is int and context>0
    assert type(generated_tokens) is int and 2<=generated_tokens<=4096
    assert context+generated_tokens<=32768
    assert not template.get('decode_conditioning') and not template.get('workload_file')
    value=copy.deepcopy(template)
    value.update(batch_sizes=[1],context_lengths=[context],generated_tokens=generated_tokens,
        warmup_trials=3,trials=3,compile=False,maximum_cache_length=32768,
        stage='native_distinct_finite_correctness_reference')
    value['engine'].update(max_model_len=32768,max_num_seqs=8,max_num_batched_tokens=32768,
        enforce_eager=True,gpu_memory_utilization=.85,compilation_config={'mode':0})
    return value


def acquire(root, bases, template, contexts, generated_tokens, cutoff):
    from native_finite_actor import pair_frozen_guard
    from h200_native_functional_campaign import copy_role, run_one
    from h200_priority_campaign import load, write, sha, valid_tokens, strict_reference_record
    import time
    root=Path(root);roles=('producer','consumer')
    assert set(bases)==set(roles) and len(contexts)==2 and len(set(contexts))==2
    assert cutoff-time.time()>1020, 'complete parallel stock/HF reference budget does not fit'
    sessions={role:load(Path(bases[role])/'session.json') for role in roles}
    assert len({value['gpu_uuid'] for value in sessions.values()})==2
    assert len({value['frozen_source_identity'] for value in sessions.values()})==1
    source_admission=pair_frozen_guard(__file__,sessions)
    configs=[reference_config(template,context,generated_tokens) for context in contexts]
    assert configs[0]['engine']==configs[1]['engine']
    root.mkdir(parents=True,exist_ok=False)
    write(root/'source_admission.json',source_admission)
    def one(role,config):
        subroot=root/role;copy_role(Path(bases[role]),subroot)
        (subroot/'configs').mkdir()
        config_path=subroot/'configs/reference.json';write(config_path,config)
        source=subroot/'runs/reference/run.json';hf=subroot/'results/reference_HF.json'
        run_one(subroot,'finite_stock_reference','controlled_vllm_experiments.py',[
            '--config',config_path,'--gpu-uuid',sessions[role]['gpu_uuid'],'--mode','timing',
            '--generated-tokens',str(generated_tokens),'--output',source.parent],600,cutoff)
        reference=load(source);assert valid_tokens(reference)
        assert len(reference['cases'][0]['prompt_ids'][0])==config['context_lengths'][0]
        assert reference['cases'][0]['generated_tokens']==generated_tokens
        run_one(subroot,'finite_HF_reference','hf_full_reference.py',[
            '--source-run',source,'--gpu-uuid',sessions[role]['gpu_uuid'],'--output',hf],360,cutoff)
        assert strict_reference_record(load(hf),sha(source))
        result=dict(reference_run=str(source),reference_run_sha256=sha(source),
            HF_reference=str(hf),HF_reference_sha256=sha(hf),
            reference_session=str(subroot/'session.json'),reference_session_sha256=sha(subroot/'session.json'))
        write(subroot/'results/reference_certificate.json',dict(result,performance_qualified=False))
        return result
    # Independent references may finish even when the other device rejects its
    # outputs. Retain both outcomes; only the complete pair is returned.
    outcomes={};errors={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending={role:pool.submit(one,role,config) for role,config in zip(roles,configs)}
        for role,future in pending.items():
            try:outcomes[role]=future.result()
            except BaseException as error:errors[role]=repr(error)
    write(root/'reference_disposition.json',dict(status='passed' if not errors else 'partial_or_failed',
        outcomes=outcomes,errors=errors,performance_qualified=False))
    assert not errors, 'one or more independent references failed; preserve both outcomes'
    references=[load(outcomes[role]['reference_run']) for role in roles]
    assert references[0]['engine_settings']==references[1]['engine_settings']
    assert references[0]['cases'][0]['prompt_ids']!=references[1]['cases'][0]['prompt_ids']
    return [outcomes[role] for role in roles]
