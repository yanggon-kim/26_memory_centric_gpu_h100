"""Read-only timestamp diagnosis of the earlier rejected pilot; no new admission."""
import datetime as dt
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
REVIEW = REPO / 'h200/20261127_resident_preparation/reader_repair_17093091/results/corrected_pilot_review.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def envelope(values):
    return dict(samples=len(values), minimum=min(values), maximum=max(values), max_min_ratio=max(values) / min(values)) if values else None


def main():
    review = json.loads(REVIEW.read_text())
    assert review['capture_complete_and_correct'] and not review['clock_envelopes_passed']
    assert len(review['rows']) == 4
    hashes = {str(REVIEW): sha(REVIEW)}
    rows = []
    for record in review['rows']:
        base = Path(record['run']).parents[2]
        monitor = base / 'results/monitors/matched_eager_worker_host.jsonl'
        assert sha(monitor) == review['input_sha256'][str(monitor)]
        hashes[str(monitor)] = sha(monitor)
        samples = [json.loads(line) for line in monitor.read_text().splitlines()]
        windows = []
        for row in record['metrics']['clock_windows']:
            c = row['calibration']
            assert row['wall_start_unix_ns'] == c['submit_unix_ns']
            assert row['wall_end_unix_ns'] == c['final_call_return_unix_ns']
            selected = [s for s in samples if row['wall_start_unix_ns'] <= s['unix_ns'] <= row['wall_end_unix_ns']]
            clocks = {key: envelope([s[key] for s in selected]) for key in ('sm_clock_mhz', 'memory_clock_mhz')}
            endpoints = {key: [row['hardware_before'][key], row['hardware_after'][key]] for key in clocks}
            windows.append(dict(document_index=row['document_index'], trial=row['trial'],
                observed_call_span_ms=(row['wall_end_unix_ns'] - row['wall_start_unix_ns']) / 1e6,
                sampled_inside_call=clocks, retained_endpoints=endpoints,
                producer_return_to_peer_completion_ms=(row['consumer_completion_unix_ns'] - c['final_call_return_unix_ns']) / 1e6
                    if record['role'] == 'producer' else None,
                final_call_return_to_record_completion_ms=(row['completed_unix_ns'] - c['final_call_return_unix_ns']) / 1e6,
                sample_timestamps=[s['unix_ns'] for s in selected]))
        assert len(windows) == 6
        rows.append(dict(arm=record['arm'], role=record['role'], gpu_uuid=record['gpu_uuid'],
            original_clock_qualification=record['clock'], original_endpoint_scope=record['metrics']['clock_endpoint_scope'],
            windows=windows))
    assert all(sha(Path(path)) == digest for path, digest in hashes.items())
    for folder in ('results', 'analysis'):
        (HERE / folder).mkdir(exist_ok=True)
    result = dict(status='timestamp_scope_diagnosis_only', observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  source_job='17093091', rows=rows, input_sha256=hashes, inputs_unchanged=True,
                  original_rejection_changed=False, qualified_performance=False, GPU_execution=False,
                  scope='Filtered samples diagnose timestamp scope only. No samples are removed from the original gate. '
                        'Sparse NVML samples may miss transients; no clock normalization, latency ratio or clean qualification.')
    (HERE / 'results/diagnosis.json').write_text(json.dumps(result, indent=2) + '\n')
    for row in rows:
        print(json.dumps(dict(arm=row['arm'], role=row['role'], original_gate=row['original_clock_qualification']['passed'],
            sampled_inside_call_SM_envelopes=[w['sampled_inside_call']['sm_clock_mhz'] for w in row['windows']],
            retained_SM_endpoints=[w['retained_endpoints']['sm_clock_mhz'] for w in row['windows']],
            producer_peer_wait_ms=[w['producer_return_to_peer_completion_ms'] for w in row['windows'] if w['producer_return_to_peer_completion_ms'] is not None])))


if __name__ == '__main__':
    main()
