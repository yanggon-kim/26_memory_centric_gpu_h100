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


"""Candidate exact-context eager reference input contracts; inline at promotion."""


def eager_control_configs(template, contexts, generated_tokens, workload_files):
    import hashlib
    import json
    assert list(contexts) == [4096, 4096] and generated_tokens == 64
    assert template.get('diagnostic_logprobs') is None
    assert template.get('diagnostic_selected_token_logits') is None
    assert workload_files is not None and len(workload_files) == 2
    paths = [Path(p).resolve() for p in workload_files]
    assert len(set(paths)) == 2
    configs, hashes = [], []
    for path in paths:
        raw = path.read_bytes()
        value = json.loads(raw)
        assert set(value) == {'version', 'texts'}
        assert value['version'] == 'native_eager_two_C4096_documents_v1'
        assert isinstance(value['texts'], list) and len(value['texts']) == 1
        assert isinstance(value['texts'][0], str) and value['texts'][0]
        digest = hashlib.sha256(raw).hexdigest()
        hashes.append(digest)
        config = reference_config(template, 4096, 64)
        config['engine']['max_num_seqs'] = 1
        config['workload_file'] = str(path)
        config['eager_worker_input'] = dict(workload_sha256=digest,
            protocol=value['version'], scope='predeclared synthetic-text functional control')
        configs.append(config)
    assert len(set(hashes)) == 2, 'distinct published input documents required'
    return configs


def preflight_eager_workloads(configs, tokenizer):
    import hashlib
    import json
    from software_decode_experiments import digest
    assert len(configs) == 2
    rows = []
    for config in configs:
        assert config['context_lengths'] == [4096] and config['generated_tokens'] == 64
        path = Path(config['workload_file'])
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == config['eager_worker_input']['workload_sha256']
        workload = json.loads(raw)
        ids = tokenizer.encode(workload['texts'][0], add_special_tokens=False)
        assert len(ids) >= 4096, 'complete declared input must fit before model startup'
        prefix = [list(ids[:4096])]
        rows.append(dict(workload_file=str(path), workload_sha256=hashlib.sha256(raw).hexdigest(),
            encoded_tokens=len(ids), prompt_ids=prefix, prompt_sha256=digest(prefix)))
    assert rows[0]['prompt_ids'] != rows[1]['prompt_ids'], 'tokenized prefixes must be distinct'
    return rows


def eager_preflight_cli(config_path, output):
    import hashlib
    import json
    import os
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    from native_finite_actor import frozen_guard
    session = json.loads(Path(os.environ['H200_SESSION_CONFIG']).read_text())
    frozen_guard(__file__, session)
    raw = Path(config_path).read_bytes()
    configs = json.loads(raw)
    from native_actor_inputs import REVISION
    assert all(Path(c['model_path']).name == REVISION for c in configs)
    import torch
    assert not torch.cuda.is_initialized()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(configs[0]['model_path'], local_files_only=True)
    rows = preflight_eager_workloads(configs, tokenizer)
    assert not torch.cuda.is_initialized()
    result = dict(status='CPU_tokenized_distinct_complete_inputs', GPU_execution=False,
        CUDA_initialized=False, tokenizer_revision=REVISION,
        config_sha256=hashlib.sha256(raw).hexdigest(), rows=rows)
    with Path(output).open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')


def run_eager_preflight(root, configs, python):
    import hashlib
    import json
    import os
    import subprocess
    import time
    from h200_priority_campaign import write, load, sha
    config_path = root / 'eager_preflight_configs.json'
    output = root / 'eager_workload_preflight.json'
    write(config_path, configs)
    command = [python, '-B', str(Path(__file__).resolve()),
        '--eager-preflight-configs', str(config_path), '--output', str(output)]
    log = root / 'eager_preflight.log'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    started = time.time()
    record = dict(command=command, CUDA_VISIBLE_DEVICES='', GPU_execution=False)
    try:
        with log.open('x') as stream:
            result = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=90)
        record['returncode'] = result.returncode
        assert result.returncode == 0
        value = load(output)
        assert value['status'] == 'CPU_tokenized_distinct_complete_inputs'
        assert value['CUDA_initialized'] is False and value['GPU_execution'] is False
        assert value['config_sha256'] == sha(config_path)
        return value['rows']
    except BaseException as error:
        record['error'] = repr(error)
        raise
    finally:
        record.update(elapsed_s=time.time()-started, log_sha256=sha(log) if log.exists() else None)
        write(root / 'eager_preflight_process.json', record)


def acquire(root, bases, template, contexts, generated_tokens, cutoff, *, eager_worker_control=False, workload_files=None):
    from native_finite_actor import pair_frozen_guard
    from h200_native_functional_campaign import copy_role, run_one
    from h200_priority_campaign import load, write, sha, valid_tokens, strict_reference_record
    import time
    root=Path(root);roles=('producer','consumer')
    assert set(bases)==set(roles) and len(contexts)==2
    assert type(eager_worker_control) is bool
    if not eager_worker_control:
        assert len(set(contexts))==2 and workload_files is None
    assert cutoff-time.time()>(1110 if eager_worker_control else 1020), 'complete parallel stock/HF reference budget does not fit'
    sessions={role:load(Path(bases[role])/'session.json') for role in roles}
    assert len({value['gpu_uuid'] for value in sessions.values()})==2
    assert len({value['frozen_source_identity'] for value in sessions.values()})==1
    source_admission=pair_frozen_guard(__file__,sessions)
    configs=(eager_control_configs(template,contexts,generated_tokens,workload_files) if eager_worker_control
        else [reference_config(template,context,generated_tokens) for context in contexts])
    assert configs[0]['engine']==configs[1]['engine']
    root.mkdir(parents=True,exist_ok=False)
    write(root/'source_admission.json',source_admission)
    preflight=(run_eager_preflight(root,configs,sessions['producer']['python']) if eager_worker_control else None)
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
        if preflight is not None:
            expected=preflight[roles.index(role)]
            assert reference['cases'][0]['prompt_ids']==expected['prompt_ids']
            assert reference['cases'][0]['prompt_sha256']==expected['prompt_sha256']
            assert reference['workload']['file_sha256']==expected['workload_sha256']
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


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Owned frozen CPU input preflight only')
    parser.add_argument('--eager-preflight-configs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    eager_preflight_cli(args.eager_preflight_configs,args.output)
