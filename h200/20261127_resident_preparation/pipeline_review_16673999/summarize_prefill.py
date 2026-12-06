"""Summarize independently verified R35 physical totals; no timing inference."""
import hashlib
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent


def main():
    source = HERE/'results/c16384_prefill.json'
    reviewed = json.loads(source.read_text())
    assert reviewed['complete_physical_prefill_totals_reproduced'] is True
    rows = []
    for item in reviewed['results']:
        assert len(item['ranges']) == 1
        metrics = next(iter(item['ranges'].values()))
        read, write = metrics['dram__bytes_read.sum'], metrics['dram__bytes_write.sum']
        rows.append(dict(acquisition=item['acquisition'],condition=item['condition'],
            dram_read_bytes=read,dram_write_bytes=write,dram_total_bytes=read+write,
            l2_bytes=metrics['lts__t_bytes.sum']))
    assert {(r['acquisition'],r['condition']) for r in rows} == {
        (a,c) for a in range(3) for c in ('whole','chunk256')}
    paired = []
    for a in range(3):
        arms = {r['condition']:r for r in rows if r['acquisition'] == a}
        paired.append(dict(acquisition=a,dram_read_ratio=arms['chunk256']['dram_read_bytes']/arms['whole']['dram_read_bytes'],
            dram_total_ratio=arms['chunk256']['dram_total_bytes']/arms['whole']['dram_total_bytes']))
    medians = {c:{k:statistics.median(r[k] for r in rows if r['condition']==c)
        for k in ('dram_read_bytes','dram_write_bytes','dram_total_bytes','l2_bytes')}
        for c in ('whole','chunk256')}
    result = dict(status='independently_verified_physical_totals_summary',job_id='16673999',
        review_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        gpu_uuid=reviewed['gpu_uuid'],numerical_source_identity=reviewed['numerical_source_identity'],
        context=16384,independent_acquisitions_per_arm=3,rows=rows,paired_ratios=paired,medians=medians,
        units='bytes; report decimal GB = bytes/1e9',ordinary_TTFT=None,clean_latency=None,
        achieved_bandwidth_GB_s=None,goodput=None,primary_J_per_token=None,
        scope=reviewed['scope'])
    output = HERE/'results/c16384_physical_summary.json'
    with output.open('x') as stream:
        json.dump(result,stream,indent=2);stream.write('\n')
    lines = ['# R35 terminal scientific review','',
        'The 16K whole/chunk-256 physical-prefill comparison is independently verified on '
        +reviewed['gpu_uuid']+'. All six selected-range captures, full64 dynamic/StaticCache HF '
        'references, replay-prefix coverage, source/process provenance, thermal records and '
        'archive members/checksums passed. The range covers the complete16384-input prefill '
        'plus first selected token. Precision is BF16; seed20261013.','',
        '| Condition | DRAM read GB | DRAM write GB | DRAM total GB | L2 GB |',
        '|---|---:|---:|---:|---:|']
    for c in ('whole','chunk256'):
        m=medians[c]
        lines.append('| '+c+' | '+' | '.join(f'{m[k]/1e9:.9f}' for k in
            ('dram_read_bytes','dram_write_bytes','dram_total_bytes','l2_bytes'))+' |')
    lines += ['', 'Entries are medians of three independent captures per condition. Paired '
        'chunk/whole DRAM-read ratios are '+', '.join(f"{p['dram_read_ratio']:.9f}" for p in paired)+
        '. These quantify physical traffic for this cohort only; earlier8K results use a different '
        'UUID/source scope and are not pooled.','',
        'Process-wide SM clock ranges345–1980MHz include startup and instrumented replay. '
        'Raw clocks are retained. This qualifies physical totals, not clean TTFT, achieved '
        'bandwidth, ordinary latency, serving goodput or primary energy. NCU durations remain '
        'instrumented. Other chunk budgets,32K and detailed attribution remain unfinished.','',
        'The separate4K eager80/52SM contention pilot passed all three placement/overlap and '
        'clock checks. Clean acquisition0 retained10trials per idle/memory100/arithmetic100 arm; '
        'arithmetic clock1770–1980MHz violates the original5%envelope. The intended3x3x10 '
        'contrast is incomplete and unqualified; no ratio is reported. No favorable retry, '
        'normalization or cross-job pooling. A distinct supported arithmetic50 configuration '
        'is only a future candidate and requires a new bounded pilot.','',
        'Job16673999 completed0:0 from00:54:22 to01:40:21UTC on2026-12-06,2759seconds, '
        'two H200s:1.532777778GPU-hours. Not preempted.32Kprefill was deferred by the '
        'declared5400second admission bound, preserving the complete16K comparison.','',
        'Evidence: results/c16384_prefill.json, results/c16384_physical_summary.json, '
        'results/c4096_pilot.json, results/c4096_clean.json. Original sealed run roots were '
        'read only throughout review. Source preservation: sibling '
        'source_epoch_preservation_14424_16673999/results/preservation.json.','',
        'Reproduction commands are in terminal_review_commands.txt. After the three readers: '
        '`/usr/bin/python3 -B '+str(Path(__file__).relative_to(next(p for p in HERE.parents if (p/'.git').is_dir())))+'`. '
        'Reader and summary outputs are exclusive; retain previous attempts.','']
    with (HERE/'analysis/terminal_report.md').open('x') as stream:
        stream.write('\n'.join(lines))
    print(json.dumps(dict(medians=medians,paired_ratios=paired)))


if __name__ == '__main__':
    main()
