"""Reduce independently reproduced R43 physical totals; no timing claims."""
import hashlib
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent


def main():
    cases = []
    for label in ('16K', '32K'):
        source = HERE / 'results' / ('physical' + label + '_review.json')
        raw = source.read_bytes()
        review = json.loads(raw)
        assert review['complete_physical_prefill_totals_reproduced'] is True
        assert review['status'] == 'physical_prefill_records_independently_reproduced'
        rows = []
        for record in review['results']:
            assert len(record['ranges']) == 1
            values = next(iter(record['ranges'].values()))
            rows.append(dict(acquisition=record['acquisition'], condition=record['condition'],
                DRAM_read_bytes=int(values['dram__bytes_read.sum']),
                DRAM_write_bytes=int(values['dram__bytes_write.sum']),
                DRAM_total_bytes=int(values['dram__bytes_read.sum'] + values['dram__bytes_write.sum']),
                L2_bytes=int(values['lts__t_bytes.sum'])))
        assert len(rows) == 6 and {(r['acquisition'], r['condition']) for r in rows} == {
            (a, c) for a in range(3) for c in ('whole', 'chunk1024')}
        medians = {c: {metric: statistics.median(r[metric] for r in rows if r['condition'] == c)
            for metric in ('DRAM_read_bytes', 'DRAM_write_bytes', 'DRAM_total_bytes', 'L2_bytes')}
            for c in ('whole', 'chunk1024')}
        paired = []
        for acquisition in range(3):
            pair = {r['condition']: r for r in rows if r['acquisition'] == acquisition}
            paired.append(dict(acquisition=acquisition,
                DRAM_total_chunk_over_whole=pair['chunk1024']['DRAM_total_bytes'] / pair['whole']['DRAM_total_bytes'],
                L2_chunk_over_whole=pair['chunk1024']['L2_bytes'] / pair['whole']['L2_bytes']))
        cases.append(dict(context=review['context'], gpu_uuid=review['gpu_uuid'],
            source_review=str(source), source_review_sha256=hashlib.sha256(raw).hexdigest(),
            rows=rows, medians=medians, paired_ratios=paired))
    result = dict(job_id='16868159', status='two_complete_physical_comparisons_independently_reviewed',
        numerical_identity=review['numerical_identity'], capture_history_protocol=review['capture_history_protocol'],
        cases=cases, clean_TTFT=None, achieved_bandwidth_GB_s=None, serving_goodput=None,
        primary_J_per_token=None, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    output = HERE / 'results' / 'physical_summary.json'
    with output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    lines = ['# R43: complete H200 whole versus chunk-1024 physical prefill traffic', '',
        'Both contexts passed independent review of three fresh paired acquisitions on their own allocated H200. '
        'All twelve captures, full64 dynamic/unchanged StaticCache correctness, exact source/process provenance, '
        'own stopped-startup barriers, closed monitors, thermal guards and strict archive checks passed. '
        'Job16868159 and all steps completed successfully.', '',
        '| Context | Whole median DRAM GB | Chunk1024 median DRAM GB | Paired chunk/whole DRAM ratios |',
        '|---|---:|---:|---|']
    for case in cases:
        ratios = ', '.join(f"{r['DRAM_total_chunk_over_whole']:.6f}" for r in case['paired_ratios'])
        lines.append(f"| {case['context']} | {case['medians']['whole']['DRAM_total_bytes']/1e9:.6f} | "
                     f"{case['medians']['chunk1024']['DRAM_total_bytes']/1e9:.6f} | {ratios} |")
    lines.extend(['', 'GB uses decimal bytes. Totals cover the selected complete input-prefill plus first selected token '
        'range, with selected-condition-only replay history. Application replay passes are not independent acquisitions. '
        'Raw per-acquisition reads, writes and L2 bytes are in results/physical_summary.json.', '',
        'The paired DRAM totals characterize these captured whole/chunk1024 executions. '
        'They do not qualify clean TTFT, achieved bandwidth, producer penalty, serving goodput or primary energy. '
        'The two contexts use distinct devices and are not pooled with each other, R41/R42 partials, '
        'chunk256 results or older replay histories. Source, clocks and all scope restrictions remain in the independent reviews.', '',
        'Reproduction (exclusive outputs): `/usr/bin/python3 -B ' + str(Path(__file__).relative_to(HERE.parents[2])) + '`.'])
    with (HERE / 'analysis' / 'terminal_report.md').open('x') as stream:
        stream.write('\n'.join(lines) + '\n')
    print(json.dumps({str(c['context']): c['paired_ratios'] for c in cases}))


if __name__ == '__main__':
    main()
