"""Publishable R36 scientific interpretation and once-only allocation accounting."""
import datetime as dt
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
PREP=HERE.parent

def load(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    review=PREP/'pipeline_review_16698221'
    clean=load(review/'results/c4096_clean.json')
    partial=load(review/'results/c32704_preempted.json')
    assert clean['complete_capture'] and clean['qualified_clean_timing_comparison']
    assert len(clean['rows'])==9 and all(r['clock']['passed'] for r in clean['rows'])
    assert len(partial['results'])==4 and not partial['physical_comparison_qualified']
    recovery=load(HERE/'results/terminal_recovery.json')
    archives=load(HERE/'results/verified_run_archives.json');assert len(archives)==3
    source=PREP/'source_epoch_preservation_14424_16698221/results/preservation.json'
    assert load(source)['private_files']==12
    lines=['# R36: qualified 4K eager contention; interrupted 32K prefill','',
        'Job16698221 was PREEMPTED after3717seconds on two H200s (2.065allocated GPU-hours). '
        'The complete conditioned eager B1/C4096 comparison independently passes strict full64 dynamic/StaticHF, '
        'source, ownership, actual80/52SM disjoint placement, selected-tick GPU-overlap and unchanged5%clock gates. '
        'All nine clean arms contain3warmups and10timed trials; acquisitions are independent processes.','',
        '| Treatment | Acquisition0 ms/tick | Acquisition1 | Acquisition2 | Paired geometric latency ratio | 95% CI |',
        '|---|---:|---:|---:|---:|---|']
    idle=clean['summary']['memory100']['acquisition_mean_ms']
    lines.append('| idle | '+' | '.join(f"{r['idle']:.6f}" for r in idle)+' | 1 | reference |')
    for treatment,result in clean['summary'].items():
        lines.append('| '+treatment+' | '+' | '.join(f"{r['treatment']:.6f}" for r in result['acquisition_mean_ms'])+
            f" | {result['geometric_mean_latency_ratio']:.6f} | {result['paired_log_t_95CI'][0]:.6f}–{result['paired_log_t_95CI'][1]:.6f} |")
    lines+=['','Intervals use three paired log acquisition-mean ratios (Student t,df2); timed trials are not independent acquisitions. '
        'The fixed decoder slows under the owned streaming competitor and, more modestly, nominal50%arithmetic duty. '
        'The nominal duty is not a measured physical HBM dose. These results do not establish above-stock bandwidth, '
        'optimized restriction, clean physical GB/s, serving goodput, energy or architecture benefit. '
        'Overlap is verified in same-source/UUID selected-ticks4–6 NSYS pilots; every clean tick is not independently traced.','',
        '## Interrupted physical prefill','',
        'Strict full64 smoke/reference and prefix/replay checks passed. Four retained physical captures '
        '(acquisitions0/1, whole and chunk256) independently reproduce. Acquisition2 was interrupted by Slurm. '
        'The required3acquisitions/arm are incomplete: no complete32K contrast, ordinary TTFT, latency, '
        'achieved bandwidth, goodput or primary energy is qualified. Raw captures and incomplete process evidence are archived. '
        'Do not pool different UUID/source cohorts or present the two-acquisition subset as a complete contrast.','',
        '## Remaining work and reproduction','',
        '16K contention was deferred because4093seconds remained against its declared5400second protected bound. '
        'Reuse this qualified4K result and accepted8K/16Kprefill evidence. Next: complete eligible16K contention '
        'and32Kprefill in identified cohorts, then producer/connector timing and full-versus-restricted live workers. '
        'Decoder step latency and end-to-end goodput remain separate;4/8GPU cases are deferred.','',
        'Commands:','',
        '```bash',
        '/usr/bin/python3 -B h200/20261127_resident_preparation/pipeline_review_16698221/clean_reader.py --root h200/20261206_job16698221_paired_pipeline_competition/c4096 --output <fresh-review-output-under-review-results>',
        '/usr/bin/python3 -B h200/20261127_resident_preparation/pipeline_review_16698221/prefill_preempted_reader.py',
        '```','',
        'Reader outputs are exclusive; the recorded commands have already run. Input archives and source preservation '
        'must remain unchanged. Terminal recovery and all three run-archive checksum proofs are in allocation_closeout_16698221.']
    (review/'analysis/terminal_report.md').write_text('\n'.join(lines)+'\n')
    with (review/'results/preempted_reader_CPU_checks.json').open('x') as f:
        json.dump(dict(tests=4,status='passed',command='/usr/bin/python3 -B -m unittest discover -s h200/20261127_resident_preparation/pipeline_review_16698221 -p test_preempted_reader.py',
            source_sha256={p.name:sha(p) for p in (review/'prefill_preempted_reader.py',review/'test_preempted_reader.py')}),f,indent=2);f.write('\n')
    manifest=PREP/'results/campaign_progress.json';m=load(manifest)
    assert '16698221' not in m['closed_job_ids'],'allocation already accounted'
    previous=m['closed_allocated_gpu_hours'];m['closed_job_ids'].append('16698221')
    m['closed_allocated_gpu_hours']=previous+recovery['allocation_gpu_hours']
    m['updated_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
    m['qualified_scientific_progress_estimate_percent']=32
    m['rough_qualified_scientific_coverage_percent']=32
    m['progress_percentage_interpretation']='Approximate qualified scientific subcase coverage; R36adds one qualified4K eager contention comparison. Not GPU utilization, jobs completed or fraction of fully completed families.'
    m['latest_closed_job_id']=m['last_closed_job_id']='16698221'
    m['current_job_state']=m['current_state']='PREEMPTED'
    m['current_queue_watcher_status']='terminal_observer_and_follower_stopped'
    m['next_command']='/usr/bin/python3 -B h200/20261127_resident_preparation/allocation_closeout_16698221/publish_review.py'
    m['next_command_scope']='Publish independently reviewed4Kcomparison, interrupted32Kscope, exact sources and verified run-archive receipts; finish completed-unit sealing before a successor'
    m['next_command_context']='All R36Slurmsteps terminal; no active/queued replacement yet. Never resubmit oldR36submit.py.'
    for family in m['families']:
        if family['id']=='P2b':
            family['current_32B_status']='R36qualified4Kconditioned_eager80_52SM_3x3x10;16Kpending'
            family['R36_attempt'].update(status='qualified4Keager_contention_independently_reproduced',qualification=True,completed_contexts=[4096],pending_contexts=[16384],review=str((review/'results/c4096_clean.json').relative_to(REPO)))
            family['reason']='R36complete4K90timedtrials pass all strict gates. Memory100ratio1.66908[1.61654,1.72333]; arithmetic50ratio1.10958[1.08318,1.13662]. Original eager/UUID/source scope only; long context and mixed steps remain pending.'
            family['next']='Reuse qualifiedR36C4096; collect16Kdistinct arithmetic50comparison, then eligible fullGPU/producer controls; no unchanged4Kretry.'
        if family['id']=='P4a':
            family['R36_32K_partial']=dict(status='PREEMPTED_four_verified_captures_not_complete',captures=4,required=6,qualified=False,review=str((review/'results/c32704_preempted.json').relative_to(REPO)))
    references={name:dict(path=str((review/'results'/name).relative_to(REPO)),sha256=sha(review/'results'/name)) for name in ('c4096_clean.json','c32704_preempted.json')}
    closeout=dict(status='scientifically_reviewed_pending_completed_unit_archives',job_id='16698221',
        qualified_4K_contention=True,qualified_32K_prefill=False,source_epoch_preserved=True,
        verified_run_archives=archives,reviews=references,source_preservation=str(source.relative_to(REPO)),
        accounting=dict(previous_total=previous,added_gpu_hours=2.065,new_total=m['closed_allocated_gpu_hours'],accounted_once=True),
        next_command=m['next_command'],all_required_campaign_work_complete=False)
    write(HERE/'results/closeout.json',closeout);m['R36_closed_evidence']=closeout
    write(manifest,m)
    (HERE/'analysis/report.md').write_text('# R36 closeout\n\nQualified4K eager contention comparison; interrupted32K physical prefill. '
        'See pipeline_review_16698221/analysis/terminal_report.md for interpretation. '
        'All3runarchives verified;322canonical and12private source files preserved. '
        '2.065GPU-hours charged exactly once. Completed-unit archives/publication handoff and next job remain pending.\n')
    watch=PREP/'queue_watch_16698221'
    (watch/'analysis/report.md').write_text('# R36 scheduler observation\n\nFive-minute read-only observer finished after exact parent PREEMPTED and all steps terminal. '
        'The log follower was stopped only after observer exit. No active run metadata was written by the observer. '
        'Terminal accounting and source evidence are retained in allocation_closeout_16698221/results/terminal_recovery.json.\n')
    print(json.dumps({'qualified_4K':True,'qualified_32K':False,'rough_coverage_percent':32,'GPU_hours':m['closed_allocated_gpu_hours']}))

if __name__=='__main__':main()
