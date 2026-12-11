"""Retained endpoint-only clock diagnosis; no new GPU or timing comparison."""
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    spec = importlib.util.spec_from_file_location('retained_clock_archive',
        PREP / 'allocation_closeout_16473859/review.py')
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    rows, proofs, inputs = [], [], {}
    for job, context in [('16673999', 16384), ('16710860', 32704)]:
        review_root = PREP / ('pipeline_review_' + job)
        summary = review_root / 'results' / (f'c{context}_physical_summary.json')
        digest = json.loads(summary.read_text())['review_sha256']
        candidates = [p for p in summary.parent.glob('*.json') if sha(p) == digest]
        assert len(candidates) == 1
        review_path = candidates[0]
        review = json.loads(review_path.read_text())
        assert review['complete_physical_prefill_totals_reproduced'] is True
        assert review['parent'][1:] == ['COMPLETED', '0:0']
        proofs.append(verifier.verify_archive(review_root))
        for recorded in [review['verified_archive'], review['verified_parent_archive']]:
            proof = verifier.verify_archive(REPO / recorded['root'])
            assert proof['archive_sha256'] == recorded['archive_sha256']
            assert proof['manifest_sha256'] == recorded['manifest_sha256']
            proofs.append(proof)
        reference = Path(review['strict_reference']['reference'])
        case = reference.parent.parent
        native = case / 'runs' / f'P4a_prefill_c{context}_smoke' / 'prefill_resident.json'
        assert sha(native) == review['input_sha256'][str(native)]
        data = json.loads(native.read_text())
        assert data['status'] == 'complete'
        assert set(data['conditions']) == {'whole', 'chunk256'}
        for condition, arm in data['conditions'].items():
            assert arm['status'] == 'complete'
            assert len(arm['warmups']) == len(arm['trials']) == 3
            for phase in ['warmups', 'trials']:
                for index, trial in enumerate(arm[phase]):
                    a, b = trial['hardware_before'], trial['hardware_after']
                    assert a['uuid'] == b['uuid'] == review['gpu_uuid']
                    assert trial['prefill_barrier']['passed'] and trial['decode_iterations'] == 63
                    clocks = [a['sm_clock_mhz'], b['sm_clock_mhz']]
                    ratio = max(clocks) / min(clocks)
                    rows.append(dict(job_id=job, context=context, condition=condition,
                        phase=phase, index=index, gpu_uuid=a['uuid'],
                        numerical_identity=review['numerical_source_identity'],
                        SM_before_MHz=clocks[0], SM_after_MHz=clocks[1], endpoint_ratio=ratio,
                        endpoint_within_original_5percent=ratio <= 1.05,
                        memory_before_MHz=a['memory_clock_mhz'], memory_after_MHz=b['memory_clock_mhz'],
                        power_before_W=a['power_w'], power_after_W=b['power_w'],
                        power_limit_W=a['power_limit_w']))
        for path in [summary, review_path, native]:
            inputs[str(path.relative_to(REPO))] = sha(path)
    assert len(rows) == 24
    assert not any(r['endpoint_within_original_5percent'] for r in rows)
    chunk = [r['endpoint_ratio'] for r in rows if r['condition'] == 'chunk256']
    result = dict(status='retained_chunked_prefill_does_not_resolve_endpoint_clock_gate',
        observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), rows=rows,
        strict_archives=proofs, input_sha256=inputs, endpoint_pairs=24,
        chunk256_endpoint_ratio_range=[min(chunk), max(chunk)],
        new_GPU_execution=False, new_measurements=False, scientific_coverage_increment=0,
        clean_latency_qualified=False, bandwidth_qualified=False, serving_qualified=False,
        causal_power_cap_proved_by_this_analysis=False,
        scope='Two separate retained instrumented smoke acquisitions, all3warmup+3timed endpoints per condition. Endpoint-only necessary clock check; no causal policy improvement, clean timing, bandwidth or energy inference.')
    with (HERE / 'results/diagnosis.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    lines = ['# Retained chunked-prefill clock diagnosis', '',
        'Verified both independent physical reviews, original case and parent archives, and exact smoke-manifest hashes. '
        'Reused every warmup and timed endpoint in the two retained instrumented acquisitions; no new GPU execution.', '',
        '| Context | Condition | Phase | Trial | SM before MHz | SM after MHz | Endpoint ratio |',
        '|---:|---|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'| {r["context"]} | {r["condition"]} | {r["phase"]} | {r["index"]} | '
            f'{r["SM_before_MHz"]} | {r["SM_after_MHz"]} | {r["endpoint_ratio"]:.6f} |')
    lines += ['', 'All24endpoint pairs exceed the original1.05ratio limit. '
        f'Chunk256 pairs span {min(chunk):.6f}–{max(chunk):.6f}; these retained runs do not support assuming chunked prefill fixes the clock gate.', '',
        'This is an endpoint-only rejection, not a full monitor-based timing qualification. '
        'The two contexts use separate devices/source/history; condition order and instrumentation also limit causal interpretation. '
        'No clock-normalized latency or bandwidth is derived, no endpoints are filtered, and no power-cap cause is inferred from near-limit power alone. '
        'The accepted physical-byte comparisons keep their original scope. '
        'Do not repeat a GPU clock-repair pilot solely on the unsupported assumption that chunk256 resolves this issue. '
        'A future distinct pilot needs additional evidence, its own versioned configuration and unchanged source/clock/isolation/full64 dual-HF gates.', '']
    (HERE / 'analysis/report.md').write_text('\n'.join(lines))
    assert all(sha(REPO / p) == digest for p, digest in inputs.items())
    print(json.dumps(dict(status=result['status'], endpoint_pairs=len(rows),
        chunk256_endpoint_ratio_range=result['chunk256_endpoint_ratio_range'])))


if __name__ == '__main__':
    main()
