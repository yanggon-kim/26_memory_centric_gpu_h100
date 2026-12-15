"""Terminal-only independent1Kphysical-counter review for the exact7f25epoch."""
import argparse
import ast
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
JOB = json.loads((HERE/'results/protocol_pin.json').read_text())['job_id']
assert JOB.isdigit()
NUM = '7f25c1bd412a3797312db9b7035281a1c1963086cb05e0fbbede160c25969750'
PRIVATE = PREP / 'isolated_cache_recovery_17141110/candidate'
DECLARATION = PRIVATE / 'results/activation.json'
SOURCE_AT_IMPORT = Path(__file__).read_bytes()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


contracts = module('physical_preserved_process_contracts', PREP / 'outer_forward_review_preparation_17061439/contracts.py')
retained = module('physical_preserved_inputs', PREP / 'native_finite_review_preparation_16374593/review_capture.py')
shared = module('physical_preserved_counter_checks', PREP / 'prefill1K_review_preparation_17073275/read_physical.py')


def dependencies():
    pins = json.loads((HERE / 'results/dependency_pin.json').read_text())
    assert all(sha(REPO / path) == digest for path, digest in pins.items()), 'review dependency changed'
    return pins


def conditions(budget):
    assert type(budget) is int and budget == 4096
    return ('whole', 'chunk' + str(budget))


def complete_pairs(rows, budget):
    expected = conditions(budget)
    assert all(type(r['acquisition']) is int and r['acquisition'] in range(3)
               and r['condition'] in expected for r in rows)
    keys = [(r['acquisition'], r['condition']) for r in rows]
    assert len(keys) == len(set(keys))
    return set(keys) == {(a, c) for a in range(3) for c in expected}


def source_contract(declaration, actual, private):
    expected = json.loads((HERE / 'results/protocol_pin.json').read_text())
    assert declaration['status'] == 'activated_for_future_submission' and declaration['preceding_job'] == '17141110'
    assert len(actual) == 353 and actual == declaration['numerical_files']
    assert hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest() == declaration['numerical_identity'] == NUM
    assert len(private) == 6 and private == declaration['orchestration_files'] == expected['orchestration_files']
    return NUM


def counter_command(session, root, label, cfg, acquisition, condition, budget):
    assert type(acquisition) is int and acquisition in range(3) and condition in conditions(budget)
    stem = 'budget' if budget == 1024 else 'budget4096'
    return list(map(str, [Path(session['cuda_home']) / 'bin/ncu', '--replay-mode', 'app-range',
        '--clock-control', 'none', '--cache-control', 'none', '--nvtx', '--nvtx-include', 'prefill_selected/',
        '--metrics', 'dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,lts__t_bytes.sum',
        '--export', root / 'profiles' / (label + '.ncu-rep'), session['python'], '-X', 'faulthandler',
        Path(session['frozen_source_root']) / 'scripts' / ('h200_prefill_' + stem + '_replay.py'),
        '--config', cfg, '--gpu-uuid', session['gpu_uuid'], '--output', root / 'runs' / label,
        '--acquisition', str(acquisition), '--profile-condition', condition, '--external-profiler', '--selected-condition-only']))


def reference_outputs(source, hf, files):
    from h200_priority_campaign import valid_tokens, strict_reference_record
    assert valid_tokens(source) and strict_reference_record(hf, hf['source_sha256'])
    assert source['hardware']['uuid'] == hf['gpu_uuid'] and source['hardware']['sm_count'] == 132
    assert 'H200' in source['hardware']['name']
    assert source['versions'] == dict(torch='2.11.0+cu130', vllm='0.22.1', cuda_runtime='13.0')
    config = source['config']
    assert config['precision'] == hf['precision'] == 'BF16' and config['seed'] == 20261013
    assert config['model_id'] == hf['model_id'] == 'Qwen/Qwen2.5-32B-Instruct'
    assert config['model_revision'] == hf['revision'] == '5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
    assert config['config_sha256'] == '9c6772f138ef9e5b3d1c18f2c87e451bbc01f5f1a4eabb36f9bf4f53829b903e'
    assert config['layout']['num_hidden_layers'] == 64 and not config.get('decode_conditioning')
    assert config['warmup_trials'] == config['trials'] == 3 and config['generated_tokens'] == 64
    assert len(source['cases']) == 1
    case = source['cases'][0]
    assert (case['batch_size'], case['context_length'], case['generated_tokens']) == (1, 1024, 64)
    assert (hf['batch'], hf['context'], hf['generated_tokens']) == (1, 1024, 64)
    assert len(case['prompt_ids']) == 1 and len(case['prompt_ids'][0]) == 1024 and hf['prompt_ids'] == case['prompt_ids']
    assert source['engine_settings']['enforce_eager'] is False and not source['engine_settings']['enable_prefix_caching']
    expected = case['trials'][0]['output_ids']
    assert len(expected) == 1 and len(expected[0]) == 64
    assert len(case['trials']) == len(case['warmup_output_ids']) == 3
    assert all(ids == expected for ids in case['warmup_output_ids'])
    assert all(t['output_ids'] == expected and t['decode_iterations'] == 63 and t['prefill_barrier']['passed'] for t in case['trials'])
    static = hf['static_cache_gate']
    assert static['adapter_sha256'] == files['scripts/software_decode_experiments.py']
    assert static['maximum_cache_length'] == 1088
    for group in (hf['warmups'], hf['trials'], static['warmups'], static['trials']):
        assert len(group) == 3 and all(t['output_ids'] == expected for t in group)
    assert all(t['cache_length'] == 1087 and t['matches_dynamic_reference'] and t['matches_source']
               for t in static['warmups'] + static['trials'])
    return True


def publication_closure(coordinator, outcome, inputs, seal, bundle_key, records_key):
    journal = inputs.read(coordinator / 'results/publication_journal.json')
    records = journal['records']
    snapshot = inputs.read(Path(outcome[bundle_key]) / 'results/evidence.json')
    assert Path(outcome[bundle_key]) == coordinator.with_name(coordinator.name + '_publication_evidence')
    seal(Path(outcome[bundle_key]))
    closed = snapshot['records']
    if records_key:
        assert closed == outcome[records_key]
    assert records[:len(closed)] == closed and len(records) in (len(closed), len(closed) + 1)
    for i, record in enumerate(records, 1):
        root = coordinator.with_name(coordinator.name + '_publisher_' + str(i).zfill(3))
        assert Path(record['root']) == root and Path(record['checkpoint_root']) == coordinator
        assert Path(record['receipt']) == root / 'results/publication.json'
        seal(root)
        receipt = inputs.read(root / 'results/publication.json')
        assert receipt['status'] == 'remote_verified_after_closed_publisher' and receipt['returncode'] == 0
        assert receipt['cleanup']['cleanup_complete'] and not receipt['cleanup']['remaining_live_pids']
        assert sha(root / 'logs/publication.log') == receipt['log_sha256']
    for row in snapshot['files']:
        assert sha(Path(outcome[bundle_key]) / row['copy']) == sha(row['original']) == row['sha256']
    return dict(publishers=len(records), closed_snapshot_publishers=len(closed), later_final_publisher=len(records) > len(closed))


def compile_contract(root, session, inputs, driver_digest):
    """Review closed CPU compilation provenance without depending on expired /tmp files."""
    assert session['flashinfer_cache_protocol']=='per_worker_node_local_flashinfer_v1'
    workspace=Path(session['workspace'])
    assert workspace.parent==Path('/tmp') and workspace.name.startswith('h200_prefill_cache_recovery_')
    base=workspace/'cache/flashinfer_base'
    assert session['flashinfer_workspace_base']==str(base)
    target=root/'results/flashinfer_compile_preflight.json'
    result=inputs.read(target)
    assert result==inputs.read(root/'environment/flashinfer_cache_namespace.json')
    assert result['status']=='isolated_sampling_extension_CPU_compile_passed'
    assert result['base']==str(base) and result['CUDA_visible_devices']=='' and result['GPU_execution'] is False
    assert result['compiler_arch_list']=='9.0a'
    for key in ('JIT_directory','library','ninja'):
        path=Path(result[key])
        assert path.is_absolute() and '..' not in path.parts and path.is_relative_to(base)
    assert type(result['library_bytes']) is int and result['library_bytes']>0
    for key in ('library_sha256','ninja_sha256'):
        digest=result[key]
        assert len(digest)==64 and all(c in '0123456789abcdef' for c in digest)
    assert result['host_compiler']==str(Path(session['frozen_source_root'])/'scripts/h200_host_cc.sh')
    # Recover the literal command payload from the pinned private source; never execute it.
    source=PRIVATE/'prefill4096.py'
    assert sha(source)==driver_digest
    tree=ast.parse(inputs.data(source).decode())
    function,=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='compiler_preflight']
    assignment,=[n for n in function.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='code' for t in n.targets)]
    code=ast.literal_eval(assignment.value)
    assert 'spec.build(verbose=True)' in code and 'build_and_load' not in code
    command=[session['python'],'-c',code,str(target)]
    process=inputs.read(root/'results/processes/flashinfer_compile_preflight.json')
    log=root/'logs/flashinfer_compile_preflight.log'
    assert shared.private_import(process,command,log,driver_digest)
    logged=[]
    for line in inputs.data(log).decode().splitlines():
        try:value=json.loads(line)
        except ValueError:continue
        if isinstance(value,dict) and value.get('status')=='isolated_sampling_extension_CPU_compile_passed':logged.append(value)
    assert logged==[result], 'Compilation result must be present exactly once in the closed CPU log'
    return dict(status='closed_private_CPU_compile_provenance_verified',base=str(base),
        result_sha256=sha(target),process_sha256=sha(root/'results/processes/flashinfer_compile_preflight.json'),
        log_sha256=sha(log),library_sha256=result['library_sha256'],ninja_sha256=result['ninja_sha256'],
        GPU_execution=False,GPU_repair_qualified=False,
        scope='Pinned live controller verified extension bytes before model startup. Expired node-local binaries are not re-read; actual GPU correctness, replay, counters and archives are separate mandatory gates.')


def review_terminal(parent, budget, accounting):
    conditions(budget)
    pins = dependencies()
    parent = Path(parent).resolve()
    assert parent.parent == REPO / 'h200' and parent.name.endswith('_job' + JOB + '_prefill1K_controls')
    root = parent.with_name(parent.name + '_budget' + str(budget))
    inputs = retained.Inputs()
    declaration = inputs.read(DECLARATION)
    files = {str(p.relative_to(REPO)): sha(p) for folder in ('scripts', 'configs', 'patches')
             for p in (REPO / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
             and p.suffix in ('.py', '.sh', '.cu', '.json', '.txt', '.patch')}
    private = {str(p.relative_to(PRIVATE)): sha(p) for p in PRIVATE.rglob('*') if p.is_file()
               and '__pycache__' not in p.parts and p.suffix in ('.py', '.sh')}
    source_contract(declaration, files, private)
    sealer = module('independent1K_sealer', PREP / 'pipeline_review_16726763/read_phase_provenance.py')
    checker = module('independent1K_archive_reader', PREP / 'allocation_closeout_16473859/review.py')
    archives = []
    sealed = {}

    def seal(path):
        proof, hashes = sealer.seal(Path(path).resolve(), checker)
        archives.append(proof)
        sealed.update(hashes)

    seal(parent)
    seal(root)
    admission = inputs.read(parent / 'environment/admission.json')
    assert admission['numerical_identity'] == NUM and admission['declaration_sha256'] == sha(DECLARATION)
    visibility = admission['visibility']
    assert visibility['slurm_job_id'] == JOB and len(visibility['gpu_uuids']) == len(set(visibility['gpu_uuids'])) == 1
    fields = dict(v.split('=', 1) for v in admission['slurm'].split() if '=' in v)
    assert fields['JobId'] == JOB and fields['JobState'] == 'RUNNING' and fields['UserId'].endswith('(3449576)')
    assert fields['NodeList'] == visibility['hostname'].split('.')[0]
    tres = dict(v.split('=', 1) for v in fields['AllocTRES'].split(',') if '=' in v)
    assert int(tres['gres/gpu']) == int(tres['gres/gpu:h200']) == 1
    expected_plan = [dict(budget=b, gpu_uuid=u, context=1024, conditions=list(conditions(b)), acquisitions=3)
                     for b, u in zip((4096,), visibility['gpu_uuids'])]
    assert admission['plan'] == expected_plan
    parent_outcome = inputs.read(parent / 'results/outcome.json')
    assert parent_outcome['job_id'] == JOB and parent_outcome['numerical_identity'] == NUM
    assert parent_outcome['plan'] == expected_plan and parent_outcome['status'] in (
        'children_returned_terminal_review_pending', 'partial_cases_terminal_review_pending')
    child, = [row for row in parent_outcome['children'] if row['budget'] == budget]
    assert child['exit_code'] == 0 and Path(child['root']) == root
    cleanup, = [row for row in parent_outcome['children_cleanup'] if Path(row['root']) == root]
    assert cleanup['exit_code'] == 0 and cleanup['cleanup']['cleanup_complete'] and not cleanup['cleanup']['remaining_live_pids']
    publication_closure(parent, parent_outcome, inputs, seal, 'publication_evidence', 'closed_publisher_roots')
    session = inputs.read(root / 'session.json')
    index = 0
    assert session['slurm_job_id'] == JOB and session['expected_hostname'] == visibility['hostname']
    assert session['frozen_source_identity'] == NUM and session['gpu_uuid'] == visibility['gpu_uuids'][index]
    assert session['allocated_uuids'] == visibility['gpu_uuids'] and session['prefill_context'] == 1024 and session['prefill_budget'] == budget
    assert session['protocol'] == 'isolated_cache_physical_prefill1K4096_v1' and session['monitor_spool_protocol'] == 'node_local_jsonl_v1'
    assert session['closeout_buffer_s'] == 1200 and session['seed'] == 20261013
    cutoff = admission['launch_cutoff_unix_s']
    assert dt.datetime.fromisoformat(session['launch_cutoff']).timestamp() == cutoff
    driver_digest = private['prefill' + str(budget) + '.py']
    assert session['private_driver_sha256'] == driver_digest
    outcome = inputs.read(root / 'results/worker_outcome.json')
    assert outcome['status'] == 'prefill_physical_complete_pending_external_review' and outcome['thermal_block'] is None
    assert outcome['numerical_cleanup']['cleanup_complete']
    assert inputs.read(root / 'results/current_process.json')['status'] == 'idle'
    thermal = root / 'environment/thermal'
    assert not inputs.read(thermal / 'initial.json')['thermal_active'] and not (thermal / 'blocked.json').exists()
    samples = [json.loads(line) for line in inputs.data(thermal / 'samples.jsonl').splitlines()]
    assert samples and all(v['gpu_uuid'] == session['gpu_uuid'] and not v['thermal_active'] for v in samples)
    publication_closure(root, outcome, inputs, seal, 'closed_publication_evidence', None)
    compile_proof = compile_contract(root,session,inputs,driver_digest)
    from h200_priority_campaign import strict_reference_record, valid_tokens
    from h200_review_functional_pilots import prefix_coverage
    from h200_ncu_read import parse_csv, resolve_report
    stem = 'budget' if budget == 1024 else 'budget4096'
    protocol = 'resident_prefill_' + stem + '_selected_v1'
    qualifier = module('pinned1K_qualifier_' + str(budget), REPO / 'scripts' / ('h200_prefill_' + stem + '_replay_review.py')).qualify
    prefix = 'P4a_prefill_c1024'
    cfg = root / 'configs/qwen32b_graph_b1_c1024_t3.json'
    source = root / 'runs' / (prefix + '_smoke') / 'run.json'
    anchor = inputs.read(source)
    hf = root / 'results' / (prefix + '_smoke_hf.json')
    oracle = inputs.read(hf)
    assert strict_reference_record(oracle, sha(source)) and reference_outputs(anchor, oracle, files)
    assert anchor['hardware']['uuid'] == session['gpu_uuid'] and anchor['config'] == inputs.read(cfg)
    scripts = Path(session['frozen_source_root']) / 'scripts'
    py = session['python']

    def process(label, entry, command, output):
        proof = contracts.process_contract(root, session, files, JOB, cutoff, label, entry, command, output)
        record = inputs.read(root / 'results/processes' / (label + '.json'))
        assert record['actual_loaded_driver_source_sha256'] == driver_digest
        assert sha(root / 'environment/source_snapshots' / (driver_digest + '.py')) == driver_digest
        return record, proof

    process(prefix + '_smoke', 'h200_prefill_' + stem + '_resident.py',
        [py, scripts / ('h200_prefill_' + stem + '_resident.py'), '--config', cfg, '--gpu-uuid', session['gpu_uuid'],
         '--output', source.parent, '--acquisition', '0', '--pilot'], source.parent)
    process(prefix + '_smoke_hf', 'hf_full_reference.py',
        [py, scripts / 'hf_full_reference.py', '--source-run', source, '--gpu-uuid', session['gpu_uuid'], '--output', hf], hf)
    smoke = inputs.read(source.parent / 'prefill_resident.json')
    assert smoke['status'] == 'complete' and smoke['protocol'] == 'resident_prefill_' + stem + '_v1'
    assert smoke['selected_condition_only'] is False and smoke['condition_order'] == list(conditions(budget))
    assert set(smoke['conditions']) == set(conditions(budget))
    for condition, arm in smoke['conditions'].items():
        assert arm['status'] == 'complete' and len(arm['warmups']) == len(arm['trials']) == 3
        assert arm['budget'] == (1024 if condition == 'whole' else budget) and arm['whole'] == (condition == 'whole')
        for trial in arm['warmups'] + arm['trials']:
            assert trial['output_ids'] == anchor['cases'][0]['trials'][0]['output_ids'] and trial['decode_iterations'] == 63
            assert trial['prefill_barrier']['passed'] and prefix_coverage(trial['prefill_and_first_token'], 1024)
            assert trial['prefill_and_first_token']['actual_prefill_steps'] == 1
    recorded = inputs.read(root / 'results/prefill_traffic.json')
    rows = recorded['records']
    assert complete_pairs(rows, budget) and recorded['physical_comparison_complete'] is True
    results = []
    pids = []
    for row in rows:
        a, c = row['acquisition'], row['condition']
        assert row['status'] == 'physical_capture_passed_pending_external_review' and row['gpu_uuid'] == session['gpu_uuid']
        assert row['source_identity'] == NUM and row['context'] == 1024
        assert row['capture_history_protocol'] == protocol and row['selected_condition_only'] is True
        assert row['selected_interval'] == 'complete prefill plus first selected token'
        assert row['selected_input_prompt_tokens'] == 1024 and row['selected_first_tokens'] == 1
        assert row['ordinary_latency'] is None and row['bandwidth_GB_s'] is None and row['primary_J_per_token'] is None
        label = prefix + '_a' + str(a) + '_' + c
        output = root / 'runs' / label
        proc, proof = process(label, 'h200_prefill_' + stem + '_replay.py',
                             counter_command(session, root, label, cfg, a, c, budget), output)
        assert row['producer'] == proc
        report = resolve_report(root / 'profiles' / (label + '.ncu-rep'))
        assert Path(row['report']) == report and row['report_sha256'] == sha(report)
        command = [Path(session['cuda_home']) / 'bin/ncu', '--import', report, '--page', 'raw', '--print-units', 'base', '--csv']
        imported = inputs.read(root / 'results/processes' / (label + '_import.json'))
        log = root / 'logs' / (label + '_import.log')
        import_proof = shared.private_import(imported, command, log, driver_digest)
        values = parse_csv(inputs.data(log).decode(), include_l2=True)
        assert values == row['ranges'] and shared.positive_metrics(values)
        replay = qualifier(output, anchor, c, session['gpu_uuid'])
        assert replay['passed'] and replay == row['replays']
        for replay_proof in replay['passes']:
            native = inputs.read(replay_proof['native'])
            manifest = inputs.read(replay_proof['manifest'])
            assert native['versions'] == anchor['versions'] and native['engine_settings'] == anchor['engine_settings']
            assert native['hardware']['uuid'] == session['gpu_uuid'] and native['hardware']['sm_count'] == 132
            assert valid_tokens(native, anchor['cases'][0]['trials'][0]['output_ids'])
            assert native['prefill_protocol']['version'] == protocol
            for trial in manifest['conditions'][c]['warmups'] + manifest['conditions'][c]['trials']:
                prefill = trial['prefill_and_first_token']
                assert prefix_coverage(prefill, 1024) and prefill['actual_prefill_steps'] == 1
                assert prefill['token_budget'] == (1024 if c == 'whole' else budget) and prefill['whole'] == (c == 'whole')
                assert trial['output_ids'] == anchor['cases'][0]['trials'][0]['output_ids'] and trial['decode_iterations'] == 63
        monitor = [json.loads(line) for line in inputs.data(proc['monitor']['source']).splitlines()]
        clocks = {key: dict(minimum=min(s[key] for s in monitor), maximum=max(s[key] for s in monitor))
                  for key in ('sm_clock_mhz', 'memory_clock_mhz')}
        pids.append(proc['pid'])
        results.append(dict(acquisition=a, condition=c, ranges=values, replay=replay, process=proof,
                            CPU_import=import_proof, raw_clocks=clocks))
    assert len(set(pids)) == len(pids) == 6
    inputs.unchanged()
    assert all(sha(path) == digest for path, digest in sealed.items())
    assert dependencies() == pins and sha(__file__) == hashlib.sha256(SOURCE_AT_IMPORT).hexdigest()
    return dict(status='independent1K_physical_prefill_totals_reproduced', job_id=JOB, context=1024, budget=budget,
        gpu_uuid=session['gpu_uuid'], numerical_identity=NUM, results=results,
        complete_physical_prefill_totals_reproduced=True, terminal_accounting=accounting,
        isolated_cache_compile_proof=compile_proof,
        archives=archives, input_sha256={**sealed, **inputs.hashes}, inputs_unchanged=True,
        reviewer_sha256={str(Path(__file__).resolve()): sha(__file__), **{str(REPO / p): h for p, h in pins.items()}},
        clean_TTFT_qualified=False, physical_HBM_bandwidth_GB_s=None, serving_qualified=False, primary_J_per_token=None,
        scope='Independent C1024whole/chunk' + str(budget) + 'selected app-range DRAM/L2totals;3fresh pairs, every replay and full64dualHF. '
              'Equal/larger budgets are one-step scheduling controls. One allocated H200 and a private FlashInfer cache; CPU compile is provenance, not GPU repair proof. '
              'No clean timing, achievedBW, goodput, energy, multi-chunk speedup or crossUUID/source/history pooling.')


def review(parent, budget):
    conditions(budget)
    return contracts.terminal_before_read(JOB, lambda accounting: review_terminal(parent, budget, accounting))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--budget', type=int, choices=(4096,), required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    result = review(args.parent, args.budget)
    output = args.output_root.resolve()
    assert output.is_relative_to(PREP) and not output.exists()
    for folder in ('results', 'analysis'):
        (output / folder).mkdir(parents=True, exist_ok=False)
    (output / 'results/review.json').write_text(json.dumps(result, indent=2) + '\n')
    (output / 'analysis/report.md').write_text('# Independent1Kphysical control\n\n' + result['scope'] + '\n')
    print(json.dumps({k: result[k] for k in ('status', 'job_id', 'budget', 'gpu_uuid')}))
