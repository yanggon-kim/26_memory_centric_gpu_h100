def functional_inputs(base, proof, pair, inputs):
    files = proof['numerical_files']
    assert proof['status'] == 'closed_finite_functional_launch_prerequisites_observed'
    assert hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() == proof['numerical_identity']
    assert proof['validator_sha256'] == files['scripts/closed_finite_proof.py']
    assert proof['job_id'] == pair['job_id'] and proof['hostname'] == pair['hostname']
    assert proof['allocated_GPU_UUIDs'] == [pair['roles'][r]['gpu_uuid'] for r in ('producer', 'consumer')]
    assert proof['arm'] == pair['consumer_control']
    for (path, digest) in proof['input_sha256'].items():
        inputs.checked(path, digest)
    for (path, digest) in proof['dependency_sha256'].items():
        if Path(path).parent.name == 'scripts' and 'scripts/' + Path(path).name in files:
            assert digest == files['scripts/' + Path(path).name]
            snapshot(base, Path(path).name, files, inputs)
        else:
            inputs.checked(path, digest)
    original = inputs.read(proof['source_pair'], proof['source_pair_sha256'])
    assert original['protocol'] == 'native_distinct_finite_functional_v1' and original['payload_proof'] is True
    assert original['job_id'] == pair['job_id'] and original['hostname'] == pair['hostname']
    assert original['finite_completion_protocol'] == 'native_eager_finite_v1'
    assert [original['roles'][r]['gpu_uuid'] for r in ('producer', 'consumer')] == proof['allocated_GPU_UUIDs']
    native_review = module(snapshot(base, 'native_finite_review.py', files, inputs))
    pd = module(snapshot(base, 'h200_native_pd_contract.py', files, inputs))
    old = sys.modules.get('h200_native_pd_contract')
    sys.modules['h200_native_pd_contract'] = pd
    try:
        raw = {}
        completion = module(snapshot(base, 'h200_actor_completion.py', files, inputs))
        expected_scripts = {Path(n).name: h for (n, h) in files.items() if Path(n).parent == Path('scripts') and Path(n).suffix == '.py'}
        for role in ('producer', 'consumer'):
            provenance = proof['role_proofs'][role]
            for (field, digest) in (('process', 'process_sha256'), ('log', 'log_sha256'), ('monitor', 'monitor_sha256'), ('idle_check', 'idle_sha256')):
                inputs.checked(provenance[field], provenance[digest])
            functional_base = Path(provenance['process']).parents[2]
            run_path = functional_base / 'runs/finite/run.json'
            assert str(run_path) in proof['input_sha256'], 'functional run absent from proof input map'
            raw[role] = inputs.read(run_path, proof['input_sha256'][str(run_path)])
            process = inputs.read(provenance['process'])
            session = inputs.read(functional_base / 'session.json')
            assert process['status'] == 'complete' and process['exit_code'] == 0 and (process['monitor']['failure'] is None)
            assert process['script_sha256'] == expected_scripts
            assert process['source_freeze_identity'] == session['frozen_source_identity'] == proof['numerical_identity']
            assert raw[role]['gpu_uuid'] == session['gpu_uuid'] == pair['roles'][role]['gpu_uuid']
            assert raw[role]['frozen_source_identity'] == proof['numerical_identity'] and raw[role]['versions'] == proof['versions']
            command = process['command']
            for (flag, value) in (('--role', role), ('--gpu-uuid', session['gpu_uuid']), ('--pair-config', proof['source_pair']), ('--output', str(functional_base / 'runs/finite'))):
                assert command.count(flag) == 1 and command[command.index(flag) + 1] == value
            assert command.count(str(Path(session['frozen_source_root']) / 'scripts/h200_eager_native_capture.py')) == 1
            samples = [json.loads(line) for line in inputs.checked(provenance['monitor']).read_text().splitlines() if line.strip()]
            completion.verify(process, samples, session)
        assert native_review.review(raw['producer'], raw['consumer'], proof['requests'], proof['source_pair_sha256']) == proof['artifact_review']
    finally:
        if old is None:
            sys.modules.pop('h200_native_pd_contract', None)
        else:
            sys.modules['h200_native_pd_contract'] = old
    reference_module = module(snapshot(base, 'h200_priority_campaign.py', files, inputs))
    for (i, reference) in enumerate(proof['references']):
        source = inputs.read(reference['source'], reference['source_sha256'])
        hf = inputs.read(reference['HF_reference'], reference['HF_reference_sha256'])
        assert reference_module.valid_tokens(source) and reference_module.strict_reference_record(hf, reference['source_sha256'])
        assert _reference_device(source, hf, pair, inputs, original['requests'][i], reference, proof)
        assert 'H200' in source['hardware']['name'] and source['hardware']['sm_count'] == 132
        cfg = source['config']
        assert cfg['seed'] == 20261013 and cfg['precision'] == 'BF16'
        assert cfg['model_id'] == 'Qwen/Qwen2.5-32B-Instruct' and cfg['model_revision'] == '5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
        assert not cfg.get('decode_conditioning')
        case = source['cases'][0]
        assert (case['batch_size'], case['context_length'], case['generated_tokens']) == (1, 4096, 64)
        expected = proof['requests'][i]['expected_output_ids']
        assert case['prompt_ids'] == [proof['requests'][i]['prompt_token_ids']]
        assert source['engine_settings'] == proof['engine_settings'] and source['versions'] == proof['versions']
        assert all((v == [expected] for v in case['warmup_output_ids'] + [t['output_ids'] for t in case['trials']]))
        for gate in (hf, hf['static_cache_gate']):
            assert all((len(gate[k]) == 3 and all((t['output_ids'] == [expected] for t in gate[k])) for k in ('warmups', 'trials')))
        assert hf['static_cache_gate']['adapter_sha256'] == files['scripts/software_decode_experiments.py']
    return (pd.request_id, native_review.validate_queries)
