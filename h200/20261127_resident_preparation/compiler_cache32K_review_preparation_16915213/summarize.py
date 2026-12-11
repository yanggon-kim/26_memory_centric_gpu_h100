"""Reduce independently qualified R46 physical counts; no clean timing join."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent


def main():
    path = HERE / 'results/physical32K4096_review.json'
    review = json.loads(path.read_text())
    assert review['status'] == 'physical_prefill_records_independently_reproduced'
    assert review['complete_physical_prefill_totals_reproduced'] is True
    assert review['context'] == 32704 and len(review['results']) == 6
    rows = []
    for record in review['results']:
        assert len(record['ranges']) == 1
        value = next(iter(record['ranges'].values()))
        read = value['dram__bytes_read.sum']
        write = value['dram__bytes_write.sum']
        rows.append(dict(acquisition=record['acquisition'], condition=record['condition'],
            DRAM_read_bytes=read, DRAM_write_bytes=write, DRAM_total_bytes=read + write,
            L2_bytes=value['lts__t_bytes.sum']))
    columns = ['DRAM_read_bytes', 'DRAM_write_bytes', 'DRAM_total_bytes', 'L2_bytes']
    ratios = []
    for acquisition in range(3):
        pair = {row['condition']: row for row in rows if row['acquisition'] == acquisition}
        assert set(pair) == {'whole', 'chunk4096'}
        ratios.append(dict(acquisition=acquisition,
            **{key: pair['chunk4096'][key] / pair['whole'][key] for key in columns}))
    medians = {condition: {key: statistics.median(row[key] for row in rows
        if row['condition'] == condition) for key in columns}
        for condition in ['whole', 'chunk4096']}
    summary = dict(status='complete_physical_comparison_independently_reviewed',
        created_utc=dt.datetime.now(dt.timezone.utc).isoformat(), job_id=review['job_id'],
        numerical_identity=review['numerical_identity'], gpu_uuid=review['gpu_uuid'],
        context=32704, conditions=['whole', 'chunk4096'], rows=rows,
        paired_chunk_over_whole_ratios=ratios, per_condition_median_bytes=medians,
        independent_acquisitions_per_condition=3,
        selected_interval='complete input prefill plus first selected token',
        review=str(path), review_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        clean_TTFT_qualified=False, bandwidth_qualified=False,
        semantic_attribution_qualified=False, producer_penalty_qualified=False,
        serving_qualified=False, primary_J_per_token=None,
        scope='Same-device physical DRAM/L2 counts for cold KV/prefix, selected-condition app-range replay. Three fresh acquisitions per arm; application replay passes are not acquisitions. Cold does not mean cold model weights. No cross-device/source/history pooling and no clean latency, achieved bandwidth, goodput or energy inference.')
    output = HERE / 'results/physical_summary.json'
    with output.open('x') as stream:
        json.dump(summary, stream, indent=2)
        stream.write('\n')
    text = ['# R46: H200 32K whole versus chunk4096 physical prefill', '',
        'All six arms independently reproduced after terminal parent/step accounting, '
        'full64 dynamic/unchanged StaticCache HF correctness, own-reference shutdown, '
        'source/process/closed-monitor/thermal checks and strict archive verification.', '',
        f"GPU: `{review['gpu_uuid']}`. Source: `{review['numerical_identity']}`.", '',
        'The selected interval is complete input prefill plus the first selected token. '
        'The table reports decimal GB of physical bytes, with one row per fresh acquisition.', '',
        '| Acquisition | Condition | DRAM read GB | DRAM write GB | DRAM total GB | L2 GB |',
        '|---|---|---:|---:|---:|---:|']
    for row in rows:
        text.append('| ' + str(row['acquisition']) + ' | ' + row['condition'] + ' | ' +
            ' | '.join(f'{row[key]/1e9:.6f}' for key in columns) + ' |')
    text += ['', '| Acquisition | chunk/whole DRAM read | write | total | L2 |',
        '|---|---:|---:|---:|---:|']
    for row in ratios:
        text.append('| ' + str(row['acquisition']) + ' | ' +
            ' | '.join(f'{row[key]:.9f}' for key in columns) + ' |')
    total_ratios = [row['DRAM_total_bytes'] for row in ratios]
    text += ['', f"Median physical DRAM total: whole {medians['whole']['DRAM_total_bytes']/1e9:.6f} GB; "
        f"chunk4096 {medians['chunk4096']['DRAM_total_bytes']/1e9:.6f} GB. "
        f'Paired total-byte ratios span {min(total_ratios):.9f}–{max(total_ratios):.9f}.', '',
        'These are physical-traffic results. They do not establish clean TTFT, achieved '
        'bandwidth, causal producer cost, semantic kernel attribution, goodput or primary energy. '
        'All raw clock variation is retained. Earlier chunk256/chunk1024/source cohorts remain separate.', '',
        'The other GPU was stopped deliberately by its thermal guard after observing86C, '
        'thermal_active=true and clock-event bit32. The native actor exited withSIGTERM(-15) '
        'after one full64 warmup and no accepted trials. This does not prove intrinsic compiler failure. '
        'Recovered343 text artifacts and3 mappings remain partial diagnostics. '
        'Evidence: `h200/20261127_resident_preparation/compiler_thermal_review_16951498/results/review.json` '
        'and the separately sealed thermal recovery root. No unchanged retry on the blocked device; '
        'retain the verified eager curve and continue eligible traffic/serving.', '',
        'Evidence: `results/physical32K4096_review.json`, `results/physical_summary.json` '
        'and the strict archive receipts linked by the independent review.', '']
    with (HERE / 'analysis/terminal_report.md').open('x') as stream:
        stream.write('\n'.join(text))
    print(json.dumps(dict(status=summary['status'], median_bytes=medians,
        paired_DRAM_total_ratios=total_ratios)))


if __name__ == '__main__':
    main()
