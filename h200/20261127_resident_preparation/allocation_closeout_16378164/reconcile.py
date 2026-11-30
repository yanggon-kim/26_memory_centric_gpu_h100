"""Reconcile stale current-state aliases from explicit live scheduler evidence.

Observer metadata only. No GPU case, source tree, allocation or sealed input is
changed. Preserve all previous aliases and dated historical coverage estimates.
"""
import datetime as dt
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
BASE=HERE.parent


def load(path):return json.loads(path.read_text())
def save(path,data):path.write_text(json.dumps(data,indent=2)+'\n')


def main():
    assert not (HERE/'results/reconciliation.json').exists(),'single-application observer reconciliation'
    observation=load(HERE/'results/scheduler_observation.json')
    assert observation['squeue']['exit_code']==observation['scontrol']['exit_code']==0
    fields=dict(item.split('=',1) for item in observation['scontrol']['output'].split() if '=' in item)
    assert fields['JobId']=='16378164' and fields['JobState']=='COMPLETED' and fields['ExitCode']=='0:0'
    assert not observation['squeue']['output'].strip()
    path=BASE/'results/campaign_progress.json';before=load(path)
    assert before['rough_qualified_scientific_coverage_percent']==26
    save(HERE/'results/previous_campaign_progress.json',before)
    data=json.loads(json.dumps(before))
    core=REPO/'h200/20261130_job16378164_native_functional_eagerref'
    parent=REPO/'h200/20261130_job16378164_longoutput_first'
    sessions=[load(core/'model'/role/'session.json') for role in ('producer','consumer')]
    assert {s['slurm_job_id'] for s in sessions}=={'16378164'}
    assert len({s['gpu_uuid'] for s in sessions})==2
    assert len({s['frozen_source_identity'] for s in sessions})==1
    submission=BASE/'longoutput_first_preparation_20261130/results/submission.json'
    submitted=load(submission);assert submitted['job_id']=='16378164'
    native=BASE/'native_supply_review_16378164/results/external_review.json'
    reviewed=load(native);assert reviewed['qualified_curve_count']==10 and reviewed['inputs_unchanged']
    captured=load(parent.with_name(parent.name+'_longoutput2048')/'results/worker_outcome.json')
    assert captured['complete_acquisition_set'] and captured['qualified_timing_baseline']
    historical={k:v for k,v in before.items() if k.startswith('current_')}
    historical.update(progress_estimate=before['progress_estimate'],
        overall_progress_estimate=before['overall_progress_estimate'],latest_status=before['latest_status'])
    data['historical_aliases_before_R25_live_reconciliation']=historical
    assert '16378164' not in data['closed_job_ids']
    elapsed=sum(int(v)*factor for v,factor in zip(fields['RunTime'].split(':'),(3600,60,1)))
    assert elapsed==4454
    data['closed_job_ids'].append('16378164')
    data['closed_allocated_gpu_hours']+=elapsed*2/3600
    data['qualified_scientific_progress_estimate_percent']=28
    data['rough_qualified_scientific_coverage_percent']=28
    reviews={}
    for tag in ('2048','32k_traffic','4096_reference'):
        evidence=BASE/'longoutput_first_review_preparation_16378164/results'/('R25_'+tag+'_external_review.json')
        value=load(evidence);assert value['inputs_unchanged']
        reviews[tag]=dict(path=str(evidence),sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(),status=value['status'])
    assert reviews['2048']['status']=='qualified_aggregate_conditioned_eager_baseline'
    assert reviews['32k_traffic']['status']=='three_independent32kphysical_captures_verified'
    assert reviews['4096_reference']['status']=='full4096_dynamic_and_unchanged_StaticCache_reference_verified'
    data['R25_completed_reviews']=reviews
    now=dt.datetime.now(dt.timezone.utc).isoformat()
    for key in ('progress_estimate','overall_progress_estimate'):data[key]['percent']=28
    data['progress_estimate'].update(updated_utc=now,latest_basis=
        'Retain accepted4K and16Kconditioned eagerSMcurves and512outputbaseline in their original scopes. '
        'R25native service10curves on the current decode UUID qualified and archived. '
        'R25full2048cohort and32Kphysicalcaptures are sealed and independently verified. '
        '4096full reference verified; timing cohort remains pending. Optimized restriction, physicalBWjoin and live producer/serving comparisons remain unfinished. '
        'CPUpreparation, partials and this metadata reconciliation do not raise coverage.')
    data['off_allocation_preparation']['classification']='Historical snapshot at its own utc; not current allocation state or current coverage'
    data.update(updated_utc=now,current_observed_state='COMPLETED',current_job_state='COMPLETED',
        current_allocation_active=False,current_allocation_running=False,current_allocated_gpu_count=2,
        current_allocation_start='2026-11-30T14:00:58+00:00',
        current_first_preemption_eligible='2026-11-30T15:00:58+00:00',
        current_node=fields['NodeList'],current_GPU_UUIDs=[s['gpu_uuid'] for s in sessions],
        current_gpu_uuids=[s['gpu_uuid'] for s in sessions],current_UUID_roles_verified=True,
        current_submitted_source_commit=submitted['source_commit'],current_submission=str(submission.relative_to(REPO)),
        current_expected_root=str(core.relative_to(REPO)),current_bootstrap='h200/20261130_job16378164_locality_stage',
        current_startup_status='current_pair_C128_functional_prerequisites_passed_and_sealed',
        current_scope='Two isolated-device2048output and32Ktraffic cases after current-pair controls;4096reference on released traffic GPU; supplemental same-allocation native service qualified separately.',
        current_source_commit_at_freeze=sessions[0]['source_commit'],
        current_prerequisite_evidence=str((core/'model/results/native_model_CPU_review.json').relative_to(REPO)),
        current_comparison_disposition='2048three acquisitions and32Kthree counter captures independently verified. Ten current-board native service curves independently qualified/published/archived.4096full reference verified; timing cohort remains pending.',
        current_children=load(parent/'results/children.json'),latest_closed_job_id=data['closed_job_ids'][-1],
        current_actual_end='2026-11-30T15:15:12+00:00',latest_status='R25COMPLETEDnormally;2048baseline and32Kphysicalcaptures verified;10native curves qualified;4096full reference verified,timing pending;28%rough qualified coverage.')
    data['current_source_freeze_verification']=dict(job_id='16378164',source_identity=sessions[0]['frozen_source_identity'],
        role_session_commits=[s['source_commit'] for s in sessions],scope='Actual current sealed-core role sessions, no numerical changes by reconciliation')
    data['current_native_functional_disposition']=dict(status='current_pair_functional_prerequisites_passed',
        evidence=data['current_prerequisite_evidence'],scope='C128normal functional controls only; retainedR24distinct concurrent proof remains in historical aliases and family evidence. No deployment performance qualification.')
    data['current_native_service_disposition']=dict(status='ten_qualified_native_curves',timed_native_trials=1200,
        review=str(native.relative_to(REPO)),gpu_uuid=reviewed['gpu_uuid'],physical_HBM_bandwidth_GB_s=None)
    data['current_2048_disposition']=dict(status='qualified_aggregate_conditioned_eager_baseline',
        captured_acquisitions=[0,1,2],timed_trials=30,all_completed_clock_gates_passed=True,
        third_acquisition_pending=False,external_review_qualified=True,review=reviews['2048']['path'])
    data['observer_current_children']=[{k:r[k] for k in ('name','root','gpu_uuid','exit_code')} for r in data['current_children']]
    data['current_32K_physical_disposition']=reviews['32k_traffic']
    data['current_4096_reference_disposition']=reviews['4096_reference']
    save(path,data)
    save(HERE/'results/reconciliation.json',dict(status='stale_current_aliases_reconciled',updated_utc=now,
        before_sha256=hashlib.sha256(json.dumps(before,sort_keys=True).encode()).hexdigest(),
        scheduler_observation=str(HERE/'results/scheduler_observation.json'),
        scientific_coverage_before=26,scientific_coverage_after=28,numerical_reanalysis=False,
        job_id='16378164',terminal_state='COMPLETED',elapsed_s=elapsed,allocated_GPU_hours=elapsed*2/3600,
        independent_reviews=reviews,coverage_change_reason='New independently qualified2048baseline and32Kphysicalcapture subcases; no CPUpreparation or repeated-board native coverage increase',
        allocation_or_case_changes=False,history_preserved=True))
    print('R25normal terminal closeout recorded once; stale aliases reconciled; approximate qualified coverage28percent')


if __name__=='__main__':main()
