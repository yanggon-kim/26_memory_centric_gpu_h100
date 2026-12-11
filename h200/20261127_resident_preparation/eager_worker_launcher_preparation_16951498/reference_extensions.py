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
