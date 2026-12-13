"""Add the reviewed R50 1K cohort to the retained physical-traffic overview."""
import datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def module(name, p):
    spec = importlib.util.spec_from_file_location(name, p)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    assert not (HERE / 'results/overview.json').exists(), 'Keep completed outputs immutable'
    verifier = module('ten_cohort_archive', PREP / 'allocation_closeout_16473859/review.py')
    sealer = module('ten_cohort_sealer', PREP / 'pipeline_review_16726763/read_phase_provenance.py')
    previous = PREP / 'physical_traffic_overview_17002482'
    prior_proof, _ = sealer.seal(previous.resolve(), verifier)
    old_path = previous / 'results/overview.json'
    old = json.loads(old_path.read_text())
    records = old['records']
    assert len(records) == 9
    assert {(r['context'], r['chunk_budget']) for r in records} == {
        (c, b) for c in (8192, 16384, 32704) for b in (256, 1024, 4096)}
    inputs = dict(old['input_sha256'])
    inputs[str(old_path.relative_to(REPO))] = sha(old_path)
    proofs = [prior_proof]
    for proof in old['strict_source_archives']:
        got, _ = sealer.seal((REPO / proof['root']).resolve(), verifier)
        assert got == proof
        proofs.append(proof)
    for p, digest in inputs.items():
        assert sha(REPO / p) == digest
    current = PREP / 'prefill1K_terminal_review_17073275'
    proof, _ = sealer.seal(current.resolve(), verifier)
    proofs.append(proof)
    review_path = current / 'results/review.json'
    review = json.loads(review_path.read_text())
    inputs[str(review_path.relative_to(REPO))] = sha(review_path)
    assert review['job_id'] == '17073275' and review['context'] == 1024
    assert review['complete_physical_prefill_totals_reproduced'] is True
    assert review['inputs_unchanged'] is True and review['clean_TTFT_qualified'] is False
    assert review['physical_HBM_bandwidth_GB_s'] is None and review['primary_J_per_token'] is None
    rows = review['results']
    assert len(rows) == 6 and {(r['acquisition'], r['condition']) for r in rows} == {
        (a, c) for a in range(3) for c in ('whole', 'chunk256')}
    pairs = []
    for acquisition in range(3):
        pair = {r['condition']: r for r in rows if r['acquisition'] == acquisition}
        totals = {}
        for condition, row in pair.items():
            assert row['replay']['passed'] is True
            assert row['CPU_import']['cleanup']['cleanup_complete'] is True
            assert not row['CPU_import']['cleanup']['remaining_live_pids']
            total = sum(value['dram__bytes_read.sum'] + value['dram__bytes_write.sum']
                        for value in row['ranges'].values())
            assert math.isfinite(total) and total > 0
            totals[condition] = total
        pairs.append(dict(acquisition=acquisition, whole_DRAM_bytes=totals['whole'],
            chunk_DRAM_bytes=totals['chunk256'],
            chunk_over_own_whole=totals['chunk256'] / totals['whole']))
    records.append(dict(cohort='R50', job_id='17073275', context=1024, chunk_budget=256,
        gpu_uuid=review['gpu_uuid'], numerical_identity=review['numerical_identity'],
        summary=str(review_path.relative_to(REPO)), summary_sha256=sha(review_path), pairs=pairs))
    assert len(records) == 10 and len({(r['context'], r['chunk_budget']) for r in records}) == 10
    assert all(len(r['pairs']) == 3 and r['gpu_uuid'] and r['numerical_identity'] for r in records)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.6), sharey=True)
    colors = ['#2468a0', '#b87918', '#24836b']
    for ax, context in zip(axes, (1024, 8192, 16384, 32704)):
        ax.axhline(1, color='#606060', linestyle='--', linewidth=1)
        for x, (budget, color) in enumerate(zip((256, 1024, 4096), colors)):
            matching = [r for r in records if r['context'] == context and r['chunk_budget'] == budget]
            if not matching:
                assert context == 1024 and budget in (1024, 4096)
                ax.text(x, 1.7, 'No accepted\ncontrast', ha='center', color='#777777', fontsize=8)
                continue
            assert len(matching) == 1
            row = matching[0]
            values = [p['chunk_over_own_whole'] for p in row['pairs']]
            ax.vlines(x, min(values), max(values), color=color, linewidth=1.5)
            ax.scatter([x - .08, x, x + .08], values, color=color, s=28, zorder=3)
            median = statistics.median(values)
            ax.plot([x - .18, x + .18], [median, median], color=color, linewidth=2)
            ax.text(x, max(values) + .12, f'{median:.3f}×\n{row["cohort"]}',
                    ha='center', va='bottom', fontsize=9)
        ax.set_title(f'{context:,} input tokens', fontsize=12)
        ax.set_xticks(range(3), ['256', '1024', '4096'])
        ax.set_xlabel('Chunk budget (tokens)')
        ax.set_xlim(-.5, 2.5)
        ax.set_ylim(.8, 3.65)
        ax.grid(axis='y', alpha=.18)
    axes[0].set_ylabel('Physical DRAM bytes / own whole-prompt bytes')
    fig.suptitle('H200 prefill traffic: ten separate measured cohorts', fontsize=14)
    fig.legend(handles=[Line2D([], [], color='#333333', marker='o', linestyle='',
        label='Three fresh acquisition pairs per contrast'),
        Line2D([], [], color='#333333', linewidth=2, label='Within-cohort median')],
        loc='lower center', bbox_to_anchor=(.5, .09), frameon=False, ncol=2, fontsize=9)
    fig.text(.5, .02,
        'Complete prefill + first selected token. Different devices/source/history across cohorts; no pooling or clean-latency/BW claim.',
        ha='center', fontsize=8)
    fig.subplots_adjust(top=.81, bottom=.26, left=.07, right=.99, wspace=.13)
    for suffix in ('png', 'pdf'):
        fig.savefig(HERE / 'analysis' / ('physical_traffic_overview.' + suffix), dpi=180)
    plt.close(fig)
    result = dict(status='retained_ten_separate_cohort_physical_traffic_overview',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), records=records,
        strict_source_archives=proofs, input_sha256=inputs,
        GPU_execution=False, new_measurements=False, cross_cohort_pooling=False,
        clean_latency_qualified=False, bandwidth_qualified=False, serving_qualified=False,
        scope='Historical accepted within-cohort physical totals only. Ten separate cohorts, not a matched cross-budget/context sweep. Accepted R50 review is reused with its closed source345epoch; queued353source is untouched.')
    (HERE / 'results/overview.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# Retained H200 physical prefill traffic', '',
        'Each ratio compares three fresh chunked/whole pairs within its own device/source/history cohort. '
        'The ten cohorts are shown together for visibility; they are not pooled or a matched cross-budget/context sweep.', '',
        '| Context | Budget | Cohort | Pair 0 | Pair 1 | Pair 2 |',
        '|---:|---:|---|---:|---:|---:|']
    for row in sorted(records, key=lambda r: (r['context'], r['chunk_budget'])):
        lines.append(f'| {row["context"]} | {row["chunk_budget"]} | {row["cohort"]} | ' +
            ' | '.join(f'{p["chunk_over_own_whole"]:.6f}' for p in row['pairs']) + ' |')
    lines += ['', '![Physical DRAM ratios](physical_traffic_overview.png)', '',
        'R50 adds the accepted1Kwhole/chunk256contrast (paired DRAM ratios2.296155/2.295931/2.295868). '
        'The interval is complete prefill plus first selected token, not clean TTFT. Raw selected app-range totals '
        'do not establish achieved bandwidth, semantic timing, goodput or energy. Application replay passes are '
        'not independent acquisitions. Different devices/source/history prevent attributing cross-cohort '
        'differences solely to context or budget. Unfilled1Kcells have no accepted distinct comparison here; '
        'no values are synthesized.', '',
        'GPU UUIDs, exact numerical epochs, hashes and strict archive proofs are in results/overview.json. '
        'The previous nine-cohort overview and all source captures remain immutable. This is a CPU-only '
        'summary update, not new GPU evidence or a coverage increment. Qualified scientific subcase coverage '
        'remains approximately35%; clean timing, attribution and serving work remain unfinished.', '']
    (HERE / 'analysis/report.md').write_text('\n'.join(lines))
    assert all(sha(REPO / p) == digest for p, digest in inputs.items())
    print(json.dumps(dict(status=result['status'], cohorts=len(records), new_measurements=False)))


if __name__ == '__main__':
    main()
