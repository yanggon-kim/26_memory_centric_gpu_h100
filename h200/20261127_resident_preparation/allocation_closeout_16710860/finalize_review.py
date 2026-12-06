"""Interpret independently reviewed R37 evidence and account the allocation once."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p/'.git').is_dir())
def load(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p, value):
    with p.open('x') as stream: json.dump(value, stream, indent=2); stream.write('\n')

def main():
    review = PREP/'pipeline_review_16710860'
    clean_path = review/'results/c16384_clean.json'
    physical_path = review/'results/c32704_prefill.json'
    clean, physical = load(clean_path), load(physical_path)
    terminal = load(HERE/'results/terminal_check.json')
    source = PREP/'source_epoch_preservation_f3cbd_16710860/results/preservation.json'
    assert clean['qualified_clean_timing_comparison'] and clean['complete_capture']
    assert len(clean['rows']) == 9 and all(r['clock']['passed'] for r in clean['rows'])
    assert physical['complete_physical_prefill_totals_reproduced'] and len(physical['results']) == 6
    assert clean['original_inputs_unchanged'] and physical['original_inputs_unchanged']
    assert load(source)['numerical_files'] == 323 and load(source)['private_files'] == 12
    rows = []
    for item in physical['results']:
        assert len(item['ranges']) == 1
        metrics = next(iter(item['ranges'].values()))
        read, written = metrics['dram__bytes_read.sum'], metrics['dram__bytes_write.sum']
        rows.append(dict(acquisition=item['acquisition'], condition=item['condition'],
            dram_read_bytes=read, dram_write_bytes=written, dram_total_bytes=read+written,
            l2_bytes=metrics['lts__t_bytes.sum'], profiled_duration_ns=metrics['gpu__time_duration.sum']))
    medians = {arm:{key:statistics.median(r[key] for r in rows if r['condition']==arm)
        for key in ('dram_read_bytes','dram_write_bytes','dram_total_bytes','l2_bytes')}
        for arm in ('whole','chunk256')}
    paired = []
    for a in range(3):
        arms={r['condition']:r for r in rows if r['acquisition']==a}
        paired.append(dict(acquisition=a,read_ratio=arms['chunk256']['dram_read_bytes']/arms['whole']['dram_read_bytes'],
            total_ratio=arms['chunk256']['dram_total_bytes']/arms['whole']['dram_total_bytes']))
    summary=dict(status='complete_physical_totals_independently_reproduced', context=32704,
        protocol='resident_prefill_selected_v1', gpu_uuid=physical['gpu_uuid'],
        rows=rows, medians=medians, paired_ratios=paired,
        review_sha256=sha(physical_path), ordinary_latency=None, achieved_bandwidth=None, primary_energy=None,
        scope='Complete input prefill plus first selected token physical DRAM/L2 counts only; no cross-UUID/source/history pooling.')
    write(review/'results/c32704_physical_summary.json',summary)
    lines=['# R37: qualified 16K eager contention and 32K physical prefill','',
        'Job 16710860 completed normally on two allocated H200s after 3276 seconds (1.82 GPU-hours). '
        'The parent and all steps ended successfully before first-hour preemption eligibility. '
        'Both completed comparisons independently reproduce against strict sealed archive checksums.','',
        '## 16K contention','',
        'Qwen2.5-32B BF16, batch 1, context 16384, full 64-token outputs; conditioned eager decoder '
        'on actual 80 SMs, disjoint owned competitor on 52 SMs. Three acquisitions each contain '
        'three treatments with three warmups and ten timed trials. Full dynamic/StaticCache reference, '
        'source, ownership, placement/selected-tick overlap, thermal and unchanged 5% clock gates pass.','',
        '| Treatment | Acquisition 0 ms/tick | Acquisition 1 | Acquisition 2 | Paired geometric latency ratio | 95% CI |',
        '|---|---:|---:|---:|---:|---|']
    idle=clean['summary']['memory100']['acquisition_mean_ms']
    lines.append('| idle | '+' | '.join(f"{r['idle']:.6f}" for r in idle)+' | 1 | reference |')
    for treatment, result in clean['summary'].items():
        lines.append('| '+treatment+' | '+' | '.join(f"{r['treatment']:.6f}" for r in result['acquisition_mean_ms'])+
            f" | {result['geometric_mean_latency_ratio']:.6f} | {result['paired_log_t_95CI'][0]:.6f}–{result['paired_log_t_95CI'][1]:.6f} |")
    lines += ['','The streaming-memory treatment increases latency in this measured cohort. '
        'The arithmetic50 estimate has a 95% interval spanning unity; these three acquisitions do not '
        'establish a positive arithmetic slowdown at that confidence level. Intervals use three paired '
        'log acquisition-mean ratios (Student t, df=2), not thirty independent samples.','',
        'Limitations: this is an eager 80/52-SM cohort. Nominal 50% arithmetic duty is distinct from '
        'measured actual activity and physical HBM dose. Selected ticks 4–6 are traced in matched pilots; '
        'every clean tick is not traced. No optimized restriction, physical bandwidth, serving goodput, '
        'primary energy, above-stock-bandwidth or architecture benefit follows. The earlier 4K cohort '
        'has a different UUID/source and is retained separately.','',
        '## 32K physical prefill','',
        'The complete 32704-token input prefill plus first selected token is measured under '
        '`resident_prefill_selected_v1`. Whole and chunk256 each have three independent NCU '
        'application-range captures. Paired full64 smoke, dynamic/StaticCache references, exact prefix '
        'coverage, 63-step decode barrier, selected-only commands, replay outputs, counters, source, '
        'ownership, thermal and archive gates independently pass.','',
        '| Condition | Median DRAM read GB | Median DRAM write GB | Median DRAM total GB | Median L2 GB |',
        '|---|---:|---:|---:|---:|']
    for arm, values in medians.items():
        lines.append('| '+arm+' | '+' | '.join(f'{values[k]/1e9:.9f}' for k in ('dram_read_bytes','dram_write_bytes','dram_total_bytes','l2_bytes'))+' |')
    lines += ['','Paired chunk256/whole DRAM-read ratios: '+', '.join(f"{x['read_ratio']:.9f}" for x in paired)+'.','',
        'Limitations: these are physical byte totals under the declared history protocol. Raw process '
        'SM clocks include startup/replay and remain unfiltered. Profiled duration is retained separately; '
        'ordinary TTFT, clean latency, achieved bandwidth, sustainable goodput and primary energy remain '
        'unqualified. Removing the unselected condition changes execution history relative to legacy '
        '32K partial captures. No pooling or old/new runtime improvement ratio is claimed. The final '
        'chunk capture emitted an NCU slow-launch warning but completed within its bound and passed '
        'all replay/counter gates; its raw warning is preserved in the observer evidence.','',
        '## Reproduction and remaining scope','',
        'Readers have already run; outputs are exclusive. Use a fresh observer output name to repeat:','',
        '```bash',
        '/usr/bin/python3 -B h200/20261127_resident_preparation/pipeline_review_16710860/clean_reader.py --root h200/20261206_job16710860_paired_pipeline_competition/c16384 --output <fresh-output.json>',
        '/usr/bin/python3 -B h200/20261127_resident_preparation/pipeline_review_16710860/pilot_prefill_reader.py --kind prefill_traffic --root h200/20261206_job16710860_paired_pipeline_prefill_traffic/c32704 --output <fresh-output.json>',
        '```','',
        'Reuse these controls and the separately qualified 4K contention, 8K/16K physical prefill and '
        'eager SM curves. Next prioritize producer/connector timing breakdown and full-versus-restricted '
        'decode workers on two allocated GPUs, with bounded implementation/clock pilots where required. '
        'Track decoder step latency and end-to-end goodput separately. Four/eight-GPU rows remain deferred. '
        'The overall campaign is unfinished.']
    (review/'analysis/terminal_report.md').write_text('\n'.join(lines)+'\n')
    register=REPO/'docs/h200_measurement_limitations_20261125.md'
    note='\n\n### R37 independently reviewed scope — 2026-12-06\n\n'
    assert '### R37 independently reviewed scope' not in register.read_text()
    note += ('Both complete comparisons passed independent source/output/process/thermal/archive gates. '
        'The 16K eager80/52SM arithmetic50 latency ratio is1.027354 with95%CI[0.955093,1.105083], spanning unity; '
        'no positive arithmetic slowdown is established at that confidence level. Three independent acquisitions '
        'and all timed trials are retained; no favorable retry, filtering or cross-cohort pooling. The memory100 '
        'ratio is1.623806[1.603899,1.643961] in its own cohort.\n\n'
        'The selected-only32K protocol is now GPU validated with six independently reproduced physical captures, '
        'superseding only the earlier implementation-unvalidated status. Its history differs from legacy partials; '
        'ordinaryTTFT/cleanlatency/achievedBW/goodput/primaryenergy remain unqualified. Raw startup/replay clocks '
        'and the final NCU slow-launch warning are retained; that capture completed and passed all gates. '
        'Evidence, exact commands, interpretation and resume scope: '
        'h200/20261127_resident_preparation/pipeline_review_16710860/analysis/terminal_report.md, '
        'results/c16384_clean.json, results/c32704_prefill.json and results/final_chunk_replay_observation.json. '
        'Resume with qualified-control reuse and bounded producer/connector/full-versus-restricted worker pilots; '
        'step latency remains separate from end-to-end goodput. Sealed original reports are unchanged.\n')
    with register.open('a') as stream:stream.write(note)
    mp=PREP/'results/campaign_progress.json';m=load(mp)
    assert '16710860' not in m['closed_job_ids']
    previous=m['closed_allocated_gpu_hours'];m['closed_job_ids'].append('16710860')
    m['closed_allocated_gpu_hours']=previous+terminal['allocation_gpu_hours']
    m.update(updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),latest_closed_job_id='16710860',last_closed_job_id='16710860',
        current_job_state='COMPLETED',current_state='COMPLETED',current_allocation_active=False,current_allocation_running=False,
        current_allocated_gpu_count=0,current_actual_end='2026-12-06T22:45:17+00:00',current_stage='independently_qualified_pending_unit_publication_and_sealing',
        current_queue_watcher_status='terminal_observer_and_follower_stopped',current_comparison_disposition='qualified_C16384_eager80_52SM_3x3x10',
        current_32K_physical_disposition='qualified_C32704_selected_protocol_3captures_per_arm_physical_totals_only',
        rough_qualified_scientific_coverage_percent=34,qualified_scientific_progress_estimate_percent=34,
        progress_percentage_interpretation='Approximate qualified scientific subcase coverage; R37adds16Keagercontention and32Kphysicalprefill. Not runtime, capture count or fraction of fully completed families.',
        next_command='/usr/bin/python3 -B h200/20261127_resident_preparation/allocation_closeout_16710860/publish_review.py',
        next_required_action='Publish reviewed comparisons and exact source, seal completed observer/review/source units, ff-only pull, then prepare one eligible producer/connector and worker successor')
    for family in m['families']:
        if family['id']=='P2b':
            family['R37_attempt'].update(status='independently_qualified_C16384_eager_contention',qualification=True,completed_contexts=[16384],review=str(clean_path.relative_to(REPO)))
            family['current_32B_status']='Separate qualified4K_R36_and16K_R37_eager80_52SM_3x3x10_cohorts'
            family['reason']='Both eager cohorts qualified separately. R37memory ratio1.623806[1.603899,1.643961]; arithmetic50ratio1.027354[0.955093,1.105083] spans unity. Mixed steps/dose/resource scope remains unfinished.'
            family['next']='Reuse qualified4K/16K; prioritize eligible producer/connector and worker comparisons, then remaining mixed-step/dose cases; no crossUUID/source pooling.'
        if family['id']=='P4a':
            family['R37_attempt'].update(status='independently_qualified_C32704_physical_totals',qualification=True,review=str(physical_path.relative_to(REPO)),summary=str((review/'results/c32704_physical_summary.json').relative_to(REPO)),ordinary_TTFT_qualified=False)
            family['reason']='8K_R33/16K_R35/32704_R37 physical whole/chunk256 cohorts qualified separately; R37selected-only history remains distinct. CleanTTFT/BW/energy and other chunk budgets remain unfinished.'
            family['next']='Reuse physical cohorts; producer/connector priority then remaining1024/4096chunk budgets, cleanTTFT and attribution; no crosscohort pooling.'
    tmp=mp.with_suffix('.tmp');tmp.write_text(json.dumps(m,indent=2)+'\n');tmp.replace(mp)
    result=dict(status='scientifically_reviewed_pending_unit_archives',job_id='16710860',qualified_16K_contention=True,
        qualified_32K_physical_prefill=True,reviewed_inputs={str(clean_path.relative_to(REPO)):sha(clean_path),str(physical_path.relative_to(REPO)):sha(physical_path)},
        archives=terminal['archives'],source_preservation=str(source.relative_to(REPO)),source_preservation_sha256=sha(source),
        once_only_accounting=dict(previous_gpu_hours=previous,allocation_gpu_hours=terminal['allocation_gpu_hours'],total_gpu_hours=m['closed_allocated_gpu_hours']),
        full_campaign_complete=False)
    write(HERE/'results/closeout.json',result)
    print(json.dumps(dict(status=result['status'],medians=medians,paired_ratios=paired,total_gpu_hours=m['closed_allocated_gpu_hours'])))

if __name__=='__main__':main()
