"""Explicit, nonfinal checks of closed current-allocation reference records."""
import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
PARENT = REPO / 'h200/20261213_job17093091_native_functional_c4096_eagerref_finite_eager_workers'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    rows = []
    limitation_rows = []
    hashes = {}
    for document, role in enumerate(('producer', 'consumer')):
        base = PARENT / 'eager_worker_stock/references' / role
        paths = [base / 'runs/reference/run.json', base / 'results/reference_HF.json',
                 base / 'results/reference_certificate.json']
        for path in paths:
            hashes[str(path)] = sha(path)
        source, hf, certificate = [json.loads(p.read_text()) for p in paths]
        assert certificate['reference_run_sha256'] == hashes[str(paths[0])]
        assert certificate['HF_reference_sha256'] == hashes[str(paths[1])]
        assert hf['source_sha256'] == hashes[str(paths[0])]
        assert source['status'] == 'complete' and hf['status'] == 'passed'
        config = source['config']
        assert config['precision'] == hf['precision'] == 'BF16'
        assert config['model_revision'] == hf['revision'] == '5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
        assert config['seed'] == 20261013 and config['layout']['num_hidden_layers'] == 64
        assert config['warmup_trials'] == config['trials'] == 3
        assert len(source['cases']) == 1
        case = source['cases'][0]
        assert (case['batch_size'], case['context_length'], case['generated_tokens']) == (1, 4096, 64)
        assert (hf['batch'], hf['context'], hf['generated_tokens']) == (1, 4096, 64)
        assert len(case['prompt_ids']) == 1 and len(case['prompt_ids'][0]) == 4096
        assert hf['prompt_ids'] == case['prompt_ids']
        expected = case['trials'][0]['output_ids']
        assert len(expected) == 1 and len(expected[0]) == 64
        assert len(case['trials']) == len(case['warmup_output_ids']) == 3
        assert all(ids == expected for ids in case['warmup_output_ids'])
        assert all(t['output_ids'] == expected and t['prefill_barrier']['passed'] is True
                   and t['decode_iterations'] == t['timed_generated_tokens'] == 63 for t in case['trials'])
        static = hf['static_cache_gate']
        assert hf['dynamic_cache_gate_passed'] and hf['reference_outputs_identical'] and static['passed']
        assert static['adapter_sha256'] == '786e270f6549d19395d49df0448f85e4a67897b261807835fc0fa62cb345a837'
        assert static['maximum_cache_length'] == 4160
        for group in (hf['warmups'], hf['trials'], static['warmups'], static['trials']):
            assert len(group) == 3 and all(t['output_ids'] == expected for t in group)
        assert all(t['cache_length'] == 4159 and t['matches_dynamic_reference'] and t['matches_source']
                   for t in static['warmups'] + static['trials'])
        clocks = [t[endpoint]['sm_clock_mhz'] for t in case['trials']
                  for endpoint in ('hardware_before', 'hardware_after')]
        log = base / 'logs/finite_stock_reference.log'
        hashes[str(log)] = sha(log)
        warnings = [line for line in log.read_text().splitlines() if 'Triton kernel JIT compilation during inference' in line]
        rows.append(dict(document_index=document, role=role, source=str(paths[0]), HF_reference=str(paths[1]),
                         full_layers=64, context=4096, batch=1, generated_tokens=64,
                         source_dynamic_static_warmups_and_trials_each=3, exact_outputs_passed=True))
        limitation_rows.append(dict(role=role, log=str(log), log_sha256=hashes[str(log)],
                                    JIT_warnings=warnings, source_trial_endpoint_SM_clocks_mhz=clocks))
    assert all(sha(Path(path)) == digest for path, digest in hashes.items())
    result = dict(observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(), job_id='17093091', rows=rows,
                  input_sha256=hashes, warnings=limitation_rows, status='live_explicit_full64_references_passed',
                  scope='Closed output/reference records only; no final process/monitor/source/archive/terminal admission or clean timing/serving/energy claim.')
    output = HERE / 'results/live_reference_records_full_scope.json'
    assert not output.exists()
    output.write_text(json.dumps(result, indent=2) + '\n')
    entry = ('\n## Job17093091 source correctness references: timing limitations\n\n'
             'Closed B1/C4096/64-token eager reference records pass explicit full64-layer BF16 '
             'source/dynamic-HF/unchanged-StaticCache output checks,3warmups and3trials per document. '
             'Both source logs retain a Triton slot-mapping JIT warning; recorded source-trial endpoint '
             'SM clocks vary. These records establish correctness prerequisites only. Neither warning '
             'alone establishes that JIT occurred inside a timed trial. No clean latency comparison '
             'or warmup sufficiency is inferred. Evidence: ' + str(output.relative_to(REPO)) + '. '
             'The running owner continues the separately declared real-KV placement and clean pilot; '
             'resume timing admission only with its own exact outputs, warmup, source, clock/isolation '
             'and terminal/archive checks. Active parent reports remain owner-controlled.\n')
    with (HERE / 'analysis/report.md').open('a') as stream:
        stream.write(entry)
    with (REPO / '.git/h200_checkpoint.lock').open('a') as checkpoint:
        try:
            fcntl.flock(checkpoint, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            (HERE / 'results/pending_reference_limitation.txt').write_text(entry)
        else:
            with (REPO / '.git/h200_limitations.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                with (REPO / 'docs/h200_measurement_limitations_20261125.md').open('a') as stream:
                    stream.write(entry)
    print(json.dumps({'status': result['status'], 'documents': len(rows)}))


if __name__ == '__main__':
    main()
