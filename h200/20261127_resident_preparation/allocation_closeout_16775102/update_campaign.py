"""Record once-only R40 accounting and independently qualified physical evidence."""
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
    terminal=load(HERE/'results/partial_terminal_check.json')
    review=PREP/'pipeline_review_16775102';summary=load(review/'results/physical_summary.json')
    assert summary['physical_totals_qualified'] is True
    assert load(review/'results/model_failure_audit.json')['performance_qualified'] is False
    manifest=PREP/'results/campaign_progress.json';m=load(manifest)
    assert '16775102' not in m['closed_job_ids'],'allocation already accounted; inspect rather than rerun'
    prior=m['closed_allocated_gpu_hours'];m['closed_job_ids'].append('16775102')
    m['closed_allocated_gpu_hours']=prior+terminal['allocation_gpu_hours']
    next_command="sed -n '1,140p' scripts/model_prefill_condition.py"
    closeout=dict(status='independently_reviewed_pending_publication_and_unit_archives',job_id='16775102',
        qualified_8K_whole_chunk1024_physical_totals=True,model_phase_qualified=False,
        model_phase_disposition='first_warmup_internal_external_request_identity_assertion',
        report=str((review/'analysis/terminal_report.md').relative_to(REPO)),
        terminal_evidence=str((HERE/'results/partial_terminal_check.json').relative_to(REPO)),
        source_preservation='h200/20261127_resident_preparation/source_epoch_preservation_579b_16775102',
        review_sha256={str(p.relative_to(REPO)):sha(p) for p in
            [review/'results/physical_review.json',review/'results/physical_summary.json',review/'results/model_failure_audit.json',review/'results/startup_audit.json']},
        counted_gpu_hours=terminal['allocation_gpu_hours'],once_only_accounting=dict(previous=prior,total=m['closed_allocated_gpu_hours']),
        archives=terminal['archives'],full_campaign_complete=False,next_command=next_command)
    write(HERE/'results/closeout.json',closeout)
    m.update(updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),latest_closed_job_id='16775102',last_closed_job_id='16775102',
        last_closed_outcome='COMPLETED0:0; qualified8Kphysical whole/chunk1024 three pairs; model helper rejected before first trial',
        last_closed_results='h200/20261208_job16775102_paired_pipeline',last_closed_bootstrap='h200/20261208_job16775102_locality_stage',
        last_closed_evidence=closeout['terminal_evidence'],current_job_state='COMPLETED',current_state='COMPLETED',
        current_observed_state='TERMINAL_ALL_FOUR_COMPLETED',current_stage='independently_reviewed_pending_publication',
        current_allocation_active=False,current_allocation_running=False,current_allocated_gpu_count=0,
        current_queue_reason=None,current_queue_watcher_status='exited_after_terminal_accounting',
        current_results_root='h200/20261208_job16775102_paired_pipeline',
        current_comparison_disposition='qualified8Kphysical_totals_model_helper_failed',
        current_8K_physical_disposition='three_independent_whole_chunk1024_pairs_qualified',
        current_terminal_evidence=closeout['terminal_evidence'],next_command=next_command,next_exact_command=next_command,
        next_required_action='Publish and seal reviewed R40 evidence, safe ff-only pull; then bounded identity-preserving priming repair and producer/connector work. No overlapping Slurm jobs; retain full campaign scope.')
    m['R40_closed_evidence']=closeout
    for family in m['families']:
        if family['id']=='P4a':
            family['R40_physical_prefill']=dict(job_id='16775102',context=8192,conditions=['whole','chunk1024'],
                independent_acquisitions_per_arm=3,qualified_physical_totals=True,
                review=str((review/'results/physical_review.json').relative_to(REPO)),
                summary=str((review/'results/physical_summary.json').relative_to(REPO)),ordinary_TTFT_qualified=False,achieved_HBM_GB_s=None)
            family['reason']='8K_R33/16K_R35/32704_R37 whole/chunk256 and8K_R40 whole/chunk1024 physical cohorts qualified separately. CleanTTFT/BW/energy, other shapes/budgets and attribution remain unfinished; no crosscohort pooling.'
    write(manifest,m)
    (HERE/'analysis').mkdir(exist_ok=True)
    (HERE/'analysis/report.md').write_text('# R40 closeout\n\nQualified8Kwhole/chunk1024 physical totals:3independent pairs. Model priming helper failed at first warmup identity assertion, zero target trials. All4Slurm records COMPLETED0:0; children model1/physical0; thermal guards passed. Exact parent allocation '+str(terminal['parent_elapsed_s'])+'seconds/two GPUs, '+str(terminal['allocation_gpu_hours'])+'GPU-hours counted once. See ../pipeline_review_16775102/analysis/terminal_report.md. No cleanTTFT/achievedBW/serving/energy inference. Source333+28 preserved;3run archives verified. Full campaign remains active.\n')
    print(json.dumps(dict(closed_jobs=len(m['closed_job_ids']),closed_gpu_hours=m['closed_allocated_gpu_hours'],qualified8Kphysical=True)))

if __name__=='__main__':main()
