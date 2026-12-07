"""Interpret independently verified native records and account R38 once."""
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
def exclusive(p, data):
    with p.open('x') as f: json.dump(data, f, indent=2); f.write('\n')

def main():
    review = PREP/'pipeline_review_16726763'
    terminal = load(HERE/'results/terminal_check.json')
    assert terminal['status'] == 'terminal_complete_archives_verified'
    source = PREP/'source_epoch_preservation_c35b_16726763/results/preservation.json'
    assert load(source)['numerical_files'] == 325 and load(source)['private_files'] == 14
    results = {}
    for role in ('producer_clock','consumer_clock'):
        p = review/'results'/(role+'.json'); d = load(p)
        assert d['status'] == 'native_phase_records_independently_verified'
        assert all(d[k] is True for k in ('terminal_Slurm_verified','archives_verified','process_provenance_verified'))
        assert len(d['rows']) == 54 and d['producer_timing_qualified'] is False
        arms = {}
        for arm in ('idle','memory','gemm'):
            rows = [r for r in d['rows'] if r['arm'] == arm and not r['warmup']]
            assert len(rows) == 9 and {r['acquisition'] for r in rows} == {0,1,2}
            def bounds(values): return dict(min=min(values),median=statistics.median(values),max=max(values))
            arms[arm] = dict(observations=9, independent_acquisitions=3,
                endpoint_sm_clock_mhz={k:bounds([r['endpoints'][k]['sm_clock_mhz'] for r in rows])
                    for k in ('before','after','after_gap')},
                actual_gap_ms=bounds([r['actual_wait_ms'] for r in rows]),
                after_gap_query_delay_from_stimulus_ms=bounds([r['after_gap_query_delay_from_stimulus_ms'] for r in rows]),
                overlapping_power_cap_sample_count=sum(r['software_power_cap_sample_count'] for r in rows),
                boundary_straddling_queries=sum(r['boundary_straddling_queries'] for r in rows),
                scope='Descriptive non-warmup endpoints only; all 54 windows remain in the independent review. Sample counts are not time-weighted duty cycles.')
        results[role] = dict(gpu_uuid=d['gpu_uuid'], review_sha256=sha(p), arms=arms)
    summary = dict(status='native_clock_response_independently_verified', job_id='16726763', boards=results,
        model_clock_comparability_qualified=False, producer_timing_qualified=False,
        serving_goodput=None, physical_HBM_bandwidth_GB_s=None, primary_J_per_token=None)
    exclusive(review/'results/native_clock_summary.json',summary)
    lines = ['# R38 native clock-response prerequisite', '',
        'Job 16726763 completed on two H200s in 723 seconds (0.401666667 GPU-hours), including setup, publication and archive transfer. All parent/step accounting, source, owned-process, correctness, thermal and strict archive checks passed independent review. The allocation ended normally after its bounded pilot; it was not preempted.', '',
        'Each board ran a fresh known-byte 512 MiB memory-copy control (3 warmups, 10 trials), followed by three independent native phase processes. Each process ran idle, 256 MiB memory-copy and BF16 GEMM arms in a balanced order, with 3 warmups and 3 pilot observations per arm. All 54 phase windows per board are retained. No model was loaded. Board labels identify physical devices, not producer/consumer model workers.', '',
        'The following table summarizes the nine non-warmup endpoints per arm on each board. Clock entries are minimum / median / maximum MHz. These are descriptive pilot observations, not a 3-acquisition by 10-trial performance comparison.', '',
        '| Board UUID | Arm | Before | After | After nominal 25 ms gap | Actual gap ms range |',
        '|---|---|---|---|---|---|']
    for role,board in results.items():
        for arm,a in board['arms'].items():
            cells=[' / '.join(str(a['endpoint_sm_clock_mhz'][k][v]) for v in ('min','median','max')) for k in ('before','after','after_gap')]
            gap=a['actual_gap_ms']
            lines.append('| '+board['gpu_uuid']+' | '+arm+' | '+' | '.join(cells)+f" | {gap['min']:.6f}–{gap['max']:.6f} |")
    lines += ['',
        'On both boards, all recorded non-warmup idle and memory endpoints were 1980 MHz. GEMM after-stimulus endpoints were 1755 MHz; after-gap endpoints remained 1755 MHz on one board and 1755–1770 MHz on the other. Software power-cap events occurred during GEMM, with no thermal rejection. Raw sensor values, query brackets, boundary-straddling queries, all warmups and unfavorable observations are retained. The power-cap sample counts are not duty-cycle estimates.', '',
        '## Interpretation and limitation', '',
        'Compute-heavy stimulus changes the observed clock state even without a model. Memory-copy conditioning alone does not reproduce that response in this cohort. This supports investigating workload-dependent clock behavior, but synthetic GEMM has not repaired or qualified the model prefill clock gate. Prior model post-prefill clocks of 1140–1350 MHz came from a separate source/device cohort and cannot be pooled into a causal numerical comparison with this pilot.', '',
        'NVML samples and host query endpoints do not identify every kernel clock or establish time-weighted activity. Actual waits and query delays are retained rather than treating the nominal 25 ms gap as an exact observation time. No full-model working-set, clean producer latency, decoder SM placement, physical HBM service, serving goodput, architecture benefit or primary energy result follows. The original full64 dynamic/StaticCache correctness, 5% clock, isolation and independent-acquisition gates remain binding.', '',
        '## Commands and continuation', '',
        'Exact GPU commands and frozen source/process provenance are in each independent review. The terminal reviewers are reproducible with a fresh exclusive output path:', '', '```bash',
        '/usr/bin/python3 -B h200/20261127_resident_preparation/pipeline_review_16726763/read_phase_provenance.py --job-id 16726763 --parent-kind producer_clock --root h200/20261207_job16726763_paired_pipeline_producer_clock/clock_phase --parent-root h200/20261207_job16726763_paired_pipeline --declaration h200/20261127_resident_preparation/producer_clock_activation_16710860/candidate/results/activation.json --output h200/20261127_resident_preparation/pipeline_review_16726763/results/producer_clock_repeat.json',
        '```', '',
        'For the second board use consumer_clock in the role, pipeline path and fresh output name. Current outputs are exclusive and must not be overwritten. Next publish and seal this comparison, then pull with --ff-only at the safe boundary. Reuse qualified eager curves, contention and physical prefill controls. Prepare one distinct bounded full-model clock/producer pilot based on these records, with eligible independent full-GPU work on the spare device. Do not repeat unchanged memory conditioning or claim a synthetic GEMM fix. Producer/connector attribution and the full-versus-restricted decode-worker comparison remain priorities; decoder step latency and end-to-end goodput remain separate. Four/eight-GPU rows are deferred.', '',
        'Exact next command at this closeout stage:', '', '```bash',
        '/usr/bin/python3 -B h200/20261127_resident_preparation/allocation_closeout_16726763/publish_review.py', '```', '',
        'The full two-H200 campaign remains unfinished. This prerequisite does not increase the approximate 34% qualified scientific coverage or complete a measurement family.']
    (review/'analysis/terminal_report.md').write_text('\n'.join(lines)+'\n')
    register=REPO/'docs/h200_measurement_limitations_20261125.md'
    marker='### R38 native clock-response scope — 2026-12-07'
    assert marker not in register.read_text()
    with register.open('a') as f:
        f.write('\n\n'+marker+'\n\nNative idle/memory/GEMM clock records passed independent source, correctness, process, thermal and archive gates on both allocated H200s. All54windows/board are retained. Non-warmup idle/memory endpoints were1980MHz; GEMM after endpoints1755MHz and after-gap1755–1770MHz, with software-power-cap events. This is a synthetic native prerequisite, not a full-model clock repair or performance/serving result. Nominal25ms waits are distinguished from actual waits and query brackets; sensor counts are not duty cycles. No sensor normalization, filtering, weakened5%gate or system changes. Evidence and exact reproduction: h200/20261127_resident_preparation/pipeline_review_16726763/analysis/terminal_report.md and results/{producer_clock,consumer_clock,native_clock_summary}.json. Resume after publication/sealing with one distinct bounded full-model clock/producer pilot and eligible spare-device work; retain full64 dual-HF, source/isolation and3acquisition×10trial gates. Unchanged memory conditioning is not a demonstrated remedy.\n')
    mp=PREP/'results/campaign_progress.json';m=load(mp)
    assert '16726763' not in m['closed_job_ids']
    previous=m['closed_allocated_gpu_hours'];m['closed_job_ids'].append('16726763')
    m['closed_allocated_gpu_hours']=previous+terminal['allocation_gpu_hours']
    m.update(updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),latest_closed_job_id='16726763',last_closed_job_id='16726763',
        current_job_state='COMPLETED',current_state='COMPLETED',current_observed_state='COMPLETED',current_job_observed_state='COMPLETED',
        current_allocation_active=False,current_allocation_running=False,current_allocated_gpu_count=0,
        current_actual_end='2026-12-07T13:22:51+00:00',current_stage='native_records_independently_verified_pending_publication_and_seals',
        current_comparison_disposition='native_clock_response_verified_no_model_performance_qualification',
        current_queue_watcher_status='terminal_watcher_and_follower_stopped',
        current_terminal_evidence=str((HERE/'results/terminal_check.json').relative_to(REPO)),
        next_command='/usr/bin/python3 -B h200/20261127_resident_preparation/allocation_closeout_16726763/publish_review.py',
        next_required_action='Publish and seal R38 native prerequisite, safe ff-only pull, then prepare one distinct bounded full-model producer clock pilot and eligible independent spare-device measurement')
    m['R38_closed_evidence']=dict(status=summary['status'],summary=str((review/'results/native_clock_summary.json').relative_to(REPO)),
        report=str((review/'analysis/terminal_report.md').relative_to(REPO)),source_preservation=str(source.relative_to(REPO)),
        boards={k:v['gpu_uuid'] for k,v in results.items()},model_timing_qualified=False,serving_qualified=False,
        counted_gpu_hours=terminal['allocation_gpu_hours'],qualified_coverage_increment=0)
    tmp=mp.with_suffix('.tmp');tmp.write_text(json.dumps(m,indent=2)+'\n');tmp.replace(mp)
    exclusive(HERE/'results/closeout.json',dict(status='native_prerequisite_reviewed_pending_unit_archives',job_id='16726763',
        terminal_evidence_sha256=sha(HERE/'results/terminal_check.json'),summary_sha256=sha(review/'results/native_clock_summary.json'),
        source_preservation=str(source.relative_to(REPO)),source_preservation_sha256=sha(source),
        once_only_accounting=dict(previous_gpu_hours=previous,allocation_gpu_hours=terminal['allocation_gpu_hours'],total_gpu_hours=m['closed_allocated_gpu_hours']),
        full_campaign_complete=False))
    print(json.dumps(dict(status=summary['status'],total_gpu_hours=m['closed_allocated_gpu_hours'])))

if __name__=='__main__': main()
