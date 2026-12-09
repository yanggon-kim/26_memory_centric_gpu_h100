"""Once-only R42 accounting and independently verified partial disposition."""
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
    terminal=load(HERE/'results/initial_terminal_gate.json')
    review=PREP/'connector_review_16847329'
    functional=load(review/'results/terminal_functional_review.json')
    physical=load(review/'results/physical_partial_audit.json')
    assert functional['status']=='terminal_functional_and_instrumented_reviews_reproduced'
    assert physical['status']=='preempted_partial_physical_records_independently_audited'
    assert physical['complete_physical_prefill_totals_reproduced'] is False
    preserved=load(PREP/'source_epoch_preservation_722b_16847329/results/preservation.json')
    assert preserved['numerical_files']==333 and preserved['private_files']==10
    parent=REPO/'h200/20261209_job16847329_connector32K'
    manifest=PREP/'results/campaign_progress.json';m=load(manifest)
    assert '16847329' not in m['closed_job_ids'],'already accounted; do not rerun'
    prior=m['closed_allocated_gpu_hours'];m['closed_job_ids'].append('16847329')
    m['closed_allocated_gpu_hours']=prior+terminal['allocation_gpu_hours']
    command="sed -n '1,240p' h200/20261127_resident_preparation/connector32K_preparation_16807382/candidate/allocation_entrypoint.py"
    closeout=dict(status='independently_reviewed_pending_unit_archives',job_id='16847329',
        parent_state='PREEMPTED',functional_32K_verified=True,instrumented_capture_structure_verified=True,
        complete_optimized_semantic_coverage=False,qualified_16K_whole_chunk1024_contrast=False,
        physical_finished_arms=5,physical_planned_arms=6,completed_pairs=2,
        interrupted_arm='a2_chunk1024',performance_qualified=False,serving_qualified=False,
        counted_gpu_hours=terminal['allocation_gpu_hours'],once_only_accounting=dict(previous=prior,total=m['closed_allocated_gpu_hours']),
        review_sha256={str(p.relative_to(REPO)):sha(p) for p in [review/'results/terminal_functional_review.json',review/'results/physical_partial_audit.json']},
        archives=terminal['closed_child_archives']+[functional['archive']],
        report=str((review/'analysis/terminal_report.md').relative_to(REPO)),
        next_strategy='Fresh 16K whole/chunk1024 physical three-pair cohort first. Reuse completed32Kfunctional controls; no unchanged semantic callback or model priming retry. Use spare device for independent eligible case.',
        next_command=command,full_campaign_complete=False)
    write(HERE/'results/closeout.json',closeout)
    now=dt.datetime.now(dt.timezone.utc).isoformat()
    m.update(updated_utc=now,latest_closed_job_id='16847329',last_closed_job_id='16847329',
        last_closed_outcome='PREEMPTED;32Kfunctional and instrumented structure verified; module coverage partial;16Kphysical5of6 incomplete',
        last_closed_results=str(parent.relative_to(REPO)),last_closed_evidence=str((HERE/'results/initial_terminal_gate.json').relative_to(REPO)),
        current_job_state='PREEMPTED',current_state='PREEMPTED',current_observed_state='TERMINAL_ALL_FOUR',current_job_observed_state='PREEMPTED',
        current_stage='independently_reviewed_pending_unit_archives',current_allocation_active=False,current_allocation_running=False,
        current_allocated_gpu_count=0,current_queue_reason=None,current_queue_priority=None,current_queue_watcher_status='exited_after_terminal_accounting',
        current_comparison_disposition='5of6 physical arms; no complete contrast',current_terminal_evidence=str((HERE/'results/initial_terminal_gate.json').relative_to(REPO)),
        next_command=command,next_exact_command=command,next_required_action=closeout['next_strategy'],
        current_scheduler_verified_utc=now,current_accounting_state='PREEMPTED',R42_closed_evidence=closeout)
    # Reconcile obsolete presentation aliases without inventing new coverage.
    percent=m['qualified_scientific_progress_estimate_percent'];assert percent==34
    for key in ('progress_estimate','overall_progress_estimate'):
        m[key].update(percent=percent,updated_utc=now,basis='Retained qualified coverage; R42 adds32Kfunctional prerequisites and partial module diagnostics, but no complete16Kphysical contrast or clean serving comparison.')
    m['monitor_spool_preparation'].update(GPU_execution=True,GPU_verified_scope='R42finished component/model/profile and five physical arms only; interrupted final arm unqualified',verification=str((review/'results/terminal_functional_review.json').relative_to(REPO)))
    for family in m['families']:
        if family['id']=='P4a':family['R42_partial16K_chunk1024']=dict(job_id='16847329',finished_arms=5,planned_arms=6,qualified=False,review=str((review/'results/physical_partial_audit.json').relative_to(REPO)))
        if family['id']=='P3b':family['R42_32K_prerequisites']=dict(functional=True,instrumented_structure=True,complete_semantic_coverage=False,serving=False,review=str((review/'results/terminal_functional_review.json').relative_to(REPO)))
    write(manifest,m)
    report='''# R42 terminal result

Job16847329 was preempted after3735s (62min15s), charging2.075allocated GPU-hours once. No queued/running successor existed at terminal review.

32K (32704prompt+64output) stock graph and unchanged dynamic/StaticCache HF references passed. Both model roles completed all12 metadata/payload requests with exact full64outputs and verified realKV generation, transfer and injection. The known-data component and all canonical functional certificates were independently reproduced from raw records. Exact333numerical+10private sources and closed node-local monitor copies verified. These are functional prerequisites, not clean deployment timing.

Instrumented connector structure and actor completion passed. Independent module attribution reproduces only1producer/63consumer callbacks, leaving785/57519unattributed kernels respectively. Complete optimized semantic timing, clean producer penalty, wire bytes, serving goodput and primary J/token remain unqualified. An unchanged callback retry is not justified; a bounded future repair needs missing compiled/graph paths and intrusion calibration.

16K whole/chunk1024 physical capture completed five of six arms: a0whole/chunk, a1whole/chunk and a2whole. The last chunk arm was interrupted during replay. Independent partial review verified all five completed ranges, sources, replay/prefix correctness and monitors. Missing final status and worker outcome remain preserved. Two completed pairs cannot satisfy the declared three-pair contrast; no ratio is qualified and rejected R41captures are not pooled. Resume with a fresh physical-first cohort before repeated connector controls.

All four Slurm records are terminal. Both thermal guards passed. Strict parent and two child archives are verified. Postterminal SSH was denied by pam_slurm_adopt; no direct remote PID-disappearance claim is made. Parent publication cleanup and local writer audit provide the documented closeout evidence.

Overall qualified scientific coverage remains approximately34%, not a runtime forecast. No eligible whole family is complete. Four/eight-GPU and optional TP cases stay deferred. Full two-H200 campaign remains active.
'''
    (review/'analysis/terminal_report.md').write_text(report)
    (HERE/'analysis/report.md').write_text(report)
    print(json.dumps(dict(closed_jobs=len(m['closed_job_ids']),GPU_hours=m['closed_allocated_gpu_hours'],coverage_percent=percent)))
if __name__=='__main__':main()
