"""Once-only R41 closeout; partial science stays partial."""
import datetime as dt
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def main():
    terminal=load(HERE/'results/partial_terminal_check.json');review=PREP/'pipeline_review_16807382'
    model=load(review/'results/model_review.json');physical=load(review/'results/physical_failure_audit.json')
    assert model['original_clock_gate_passed'] is False and model['source_process_and_archives_verified'] is True
    assert physical['physical_totals_qualified'] is False and physical['complete_physical_comparison'] is False
    assert load(review/'results/startup_audit.json')['serialized_NCU_launch_verified'] is True
    preserved=load(PREP/'source_epoch_preservation_6133_16807382/results/preservation.json')
    assert preserved['numerical_files']==333 and preserved['private_files']==28
    manifest=PREP/'results/campaign_progress.json';m=load(manifest)
    assert '16807382' not in m['closed_job_ids'],'already accounted; inspect instead of rerun'
    prior=m['closed_allocated_gpu_hours'];m['closed_job_ids'].append('16807382');m['closed_allocated_gpu_hours']=prior+terminal['allocation_gpu_hours']
    command="sed -n '100,225p' scripts/h200_session.py"
    closeout=dict(status='independently_reviewed_pending_publication_and_unit_archives',job_id='16807382',
        model_phase_qualified=False,identity_mapping_exercised=True,model_phase_disposition='completed_six_records_but_5percent_clock_gate_rejected_1200_1380MHz',
        qualified_16K_whole_chunk1024_physical_totals=False,physical_disposition='partial_first_whole_passed_controller_chunk_rejected_monitor_shutdown_four_not_run',
        report=str((review/'analysis/terminal_report.md').relative_to(REPO)),terminal_evidence=str((HERE/'results/partial_terminal_check.json').relative_to(REPO)),
        source_preservation='h200/20261127_resident_preparation/source_epoch_preservation_6133_16807382',
        review_sha256={str(p.relative_to(REPO)):sha(p) for p in [review/'results/model_review.json',review/'results/physical_failure_audit.json',review/'results/startup_audit.json']},
        counted_gpu_hours=terminal['allocation_gpu_hours'],once_only_accounting=dict(previous=prior,total=m['closed_allocated_gpu_hours']),archives=terminal['archives'],
        full_campaign_complete=False,next_command=command)
    write(HERE/'results/closeout.json',closeout)
    m.update(updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),latest_closed_job_id='16807382',last_closed_job_id='16807382',
        last_closed_outcome='COMPLETED0:0; identity repair exercised but model clock rejected;16Ktraffic partial due monitor shutdown',
        last_closed_results='h200/20261208_job16807382_paired_pipeline',last_closed_bootstrap='h200/20261208_job16807382_locality_stage',
        last_closed_evidence=closeout['terminal_evidence'],current_job_state='COMPLETED',current_state='COMPLETED',current_observed_state='TERMINAL_ALL_FOUR_COMPLETED',
        current_job_observed_state='COMPLETED',current_stage='independently_reviewed_pending_publication',current_allocation_active=False,current_allocation_running=False,
        current_allocated_gpu_count=0,current_queue_reason=None,current_queue_watcher_status='exited_after_terminal_accounting',
        current_comparison_disposition=closeout['physical_disposition'],current_terminal_evidence=closeout['terminal_evidence'],next_command=command,next_exact_command=command,
        next_required_action='Publish and seal R41 evidence, safe ff-only pull. Bound monitor lifecycle repair without accepting rejected captures; prioritize eligible instrumented producer/connector attribution and full-GPU scheduling. Stop unchanged model priming retries. No overlapping jobs; all campaign families remain in scope.')
    m['R41_closed_evidence']=closeout
    for family in m['families']:
        if family['id']=='P4a':family['R41_partial16K_chunk1024']=dict(job_id='16807382',complete=False,qualified_physical_totals=False,review=str((review/'results/physical_failure_audit.json').relative_to(REPO)),remaining_acquisitions_unqualified=True)
    write(manifest,m)
    report='# R41 terminal result\n\nThe actual request identity mapping repair completed six priming/target records, but the unchanged5%clock gate rejected the stock-only pilot:1200–1380MHz(ratio1.15), memory3201MHz,43/43/42interior samples. No clean producer timing or serving claim.\n\nThe16Kwhole/chunk1024physical comparison stopped after its first pair. Whole passed controller gates; chunk NCU exited0, imported positive counters and passed replay, but supervisor rejected isolation-monitor shutdown. Four planned captures did not run. No complete contrast or ratio is qualified. Final monitor had1607samples and zero recorded rejection rows, but its final sample preceded completion; absence of sampled foreign processes does not close missing coverage. Cause remains unresolved.\n\nAll four Slurmrecords COMPLETED0:0; both child exit0 statuses are lifecycle outcomes only. Startup serialization, final log hashes, exact333+28source files and all three run archives independently verified. Both thermal guards passed. Allocation GPU-hours: '+str(terminal['allocation_gpu_hours'])+' (counted once). Preserve all failures. Stop unchanged priming retries; inspect bounded monitor lifecycle and continue eligible instrumented connector/full-GPU work. No cleanTTFT, achievedBW, serving goodput or primaryenergy. Full campaign remains active.\n'
    (review/'analysis/terminal_report.md').write_text(report)
    (HERE/'analysis/report.md').write_text(report+'\nSee ../pipeline_review_16807382/results for independent evidence; strict run archives remain authoritative.\n')
    print(json.dumps(dict(closed_jobs=len(m['closed_job_ids']),closed_gpu_hours=m['closed_allocated_gpu_hours'],scientific_comparison_complete=False)))
if __name__=='__main__':main()
