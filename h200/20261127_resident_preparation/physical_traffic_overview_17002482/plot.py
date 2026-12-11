"""Plot retained, independently reviewed within-cohort physical-byte ratios.

No measurement, pooling, timing join, or cross-cohort causal comparison.
"""
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
SOURCES = [
    ('R33', '16616778', 'external_review_16616778/results/prefill_physical_summary.json', 256),
    ('R35', '16673999', 'pipeline_review_16673999/results/c16384_physical_summary.json', 256),
    ('R37', '16710860', 'pipeline_review_16710860/results/c32704_physical_summary.json', 256),
    ('R40', '16775102', 'pipeline_review_16775102/results/physical_summary.json', 1024),
    ('R43', '16868159', 'physical_review_16868159/results/physical_summary.json', 1024),
    ('R44', '16891958', 'compiler4096_review_preparation_16868159/results/physical_summary.json', 4096),
    ('R45', '16915213', 'compiler_repair16K_review_preparation_16891958/results/physical_summary.json', 4096),
    ('R46', '16951498', 'compiler_cache32K_review_preparation_16915213/results/physical_summary.json', 4096),
]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    spec = importlib.util.spec_from_file_location('overview_strict_archive',
        PREP / 'allocation_closeout_16473859/review.py')
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    records, proofs, inputs = [], [], {}
    for label, job, relative, budget in SOURCES:
        path = PREP / relative
        root = path.parent.parent
        proof = verifier.verify_archive(root)
        proofs.append(proof)
        inputs[str(path.relative_to(REPO))] = sha(path)
        data = json.loads(path.read_text())
        assert data.get('job_id', job) == job
        cases = data.get('cases', [data])
        for case in cases:
            rows = case.get('rows', case.get('records'))
            assert len(rows) == 6
            condition = 'chunk' + str(budget)
            assert {(r['acquisition'], r['condition']) for r in rows} == {
                (a, c) for a in range(3) for c in ('whole', condition)}
            pairs = []
            for acquisition in range(3):
                pair = {r['condition']: r for r in rows if r['acquisition'] == acquisition}
                def total(r):
                    value = r.get('DRAM_total_bytes', r.get('dram_total_bytes'))
                    assert value > 0
                    return value
                pairs.append(dict(acquisition=acquisition,
                    whole_DRAM_bytes=total(pair['whole']),
                    chunk_DRAM_bytes=total(pair[condition]),
                    chunk_over_own_whole=total(pair[condition]) / total(pair['whole'])))
            records.append(dict(cohort=label, job_id=job, context=case['context'],
                chunk_budget=budget, gpu_uuid=case['gpu_uuid'],
                numerical_identity=data.get('numerical_identity', data.get('numerical_source_identity')),
                summary=str(path.relative_to(REPO)), summary_sha256=sha(path), pairs=pairs))
    # R37's summary omits numerical identity; obtain it from its sealed review.
    for record in records:
        if record['numerical_identity'] is None:
            assert record['cohort'] == 'R37'
            expected = json.loads((REPO / record['summary']).read_text())['review_sha256']
            matches = [p for p in (PREP / 'pipeline_review_16710860/results').glob('*.json')
                if sha(p) == expected]
            assert len(matches) == 1
            path = matches[0]
            review = json.loads(path.read_text())
            assert sha(path) == expected
            record['numerical_identity'] = review['numerical_source_identity']
            assert review['complete_physical_prefill_totals_reproduced'] is True
            assert review['job_id'] == record['job_id'] and review['gpu_uuid'] == record['gpu_uuid']
            inputs[str(path.relative_to(REPO))] = sha(path)
    assert len(records) == 9
    assert {(r['context'], r['chunk_budget']) for r in records} == {
        (c, b) for c in (8192, 16384, 32704) for b in (256, 1024, 4096)}
    assert all(sha(REPO / path) == digest for path, digest in inputs.items())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
        'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.5), sharey=True)
    colors = ['#2468a0', '#b87918', '#24836b']
    for ax, context in zip(axes, (8192, 16384, 32704)):
        ax.axhline(1, color='#606060', linestyle='--', linewidth=1)
        for x, (budget, color) in enumerate(zip((256, 1024, 4096), colors)):
            rows = [r for r in records if r['context'] == context and r['chunk_budget'] == budget]
            if not rows:
                raise AssertionError('Missing qualified physical cohort for declared cell')
            assert len(rows) == 1
            record = rows[0]
            values = [p['chunk_over_own_whole'] for p in record['pairs']]
            ax.vlines(x, min(values), max(values), color=color, linewidth=1.5)
            ax.scatter([x - .08, x, x + .08], values, color=color, s=30, zorder=3)
            median = statistics.median(values)
            ax.plot([x - .18, x + .18], [median, median], color=color, linewidth=2)
            ax.text(x, max(values) + .12, f'{median:.3f}×\n{record["cohort"]}',
                ha='center', va='bottom', fontsize=9)
        ax.set_title(f'{context:,} input tokens', fontsize=12)
        ax.set_xticks(range(3), ['256', '1024', '4096'])
        ax.set_xlabel('Chunk budget (tokens)')
        ax.set_xlim(-.5, 2.5)
        ax.set_ylim(.8, 3.65)
        ax.grid(axis='y', alpha=.18)
    axes[0].set_ylabel('Physical DRAM bytes / own whole-prompt bytes')
    fig.suptitle('H200 prefill traffic: nine separate measured cohorts', fontsize=14)
    fig.legend(handles=[Line2D([], [], color='#333333', marker='o', linestyle='',
        label='Three fresh acquisition pairs per point'),
        Line2D([], [], color='#333333', linewidth=2, label='Within-cohort median')],
        loc='lower center', bbox_to_anchor=(.5, .09), frameon=False, ncol=2, fontsize=9)
    fig.text(.5, .02, 'Complete prefill + first selected token. Different devices/source/history across cohorts; no pooling or clean-latency/BW claim.',
        ha='center', fontsize=8)
    fig.subplots_adjust(top=.81, bottom=.26, left=.08, right=.98, wspace=.12)
    for suffix in ('png', 'pdf'):
        fig.savefig(HERE / 'analysis' / ('physical_traffic_overview.' + suffix), dpi=180)
    plt.close(fig)
    result = dict(status='retained_separate_cohort_physical_traffic_overview',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        records=records, strict_source_archives=proofs, input_sha256=inputs,
        GPU_execution=False, new_measurements=False, cross_cohort_pooling=False,
        clean_latency_qualified=False, bandwidth_qualified=False, serving_qualified=False,
        latest_completed_case=dict(job_id='16951498', context=32704, chunk_budget=4096, independently_qualified_physical_counts=True),
        scope='Visualization of independently reviewed same-device pairs. Nine separate cohorts, not a matched cross-budget or cross-context experiment.')
    with (HERE / 'results/overview.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    lines = ['# Retained H200 physical prefill traffic', '',
        'Each ratio compares three fresh chunked/whole pairs within its own device/source/history cohort. '
        'Different cohorts are displayed together for visibility; they are not pooled or treated as a matched budget/context sweep.', '',
        '| Context | Budget | Cohort | Pair 0 | Pair 1 | Pair 2 |',
        '|---:|---:|---|---:|---:|---:|']
    for r in sorted(records, key=lambda r: (r['context'], r['chunk_budget'])):
        lines.append(f'| {r["context"]} | {r["chunk_budget"]} | {r["cohort"]} | ' +
            ' | '.join(f'{p["chunk_over_own_whole"]:.6f}' for p in r['pairs']) + ' |')
    lines += ['', '![Physical DRAM ratios](physical_traffic_overview.png)', '',
        'The interval is complete prefill plus first selected token. Raw profiler traffic totals support these ratios; '
        'they do not establish clean TTFT, achieved bandwidth, semantic timing, goodput or energy. '
        'Application replay passes are not independent acquisitions. GPU UUIDs, source identities, source hashes '
        'and strictly verified archives are retained in results/overview.json. '
        'R46 completes the displayed32K/chunk4096 cell within its own qualified physical-count scope. Matched clean TTFT, attribution and serving remain unresolved.', '']
    (HERE / 'analysis/report.md').write_text('\n'.join(lines))
    assert all(sha(REPO / path) == digest for path, digest in inputs.items())
    print(json.dumps(dict(status=result['status'], cohorts=len(records), new_measurements=False)))


if __name__ == '__main__':
    main()
