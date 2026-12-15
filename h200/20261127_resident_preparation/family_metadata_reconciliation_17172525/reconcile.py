"""Reconcile stale family labels to already accepted evidence; never run GPU work."""
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())

def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')

def main():
    for name in ('results','analysis'):(HERE/name).mkdir(exist_ok=True)
    assert not (HERE/'results/reconciliation.json').exists()
    review=PREP/'physical_review_17141110_budget1024/results/review.json'
    accepted=load(review)
    assert sha(review)=='a76376b74d77daa68a870f9836f4bfdea835cb271e36f0ffee426967dd7d5728'
    assert accepted['status']=='independent1K_physical_prefill_totals_reproduced' and accepted['inputs_unchanged']
    assert accepted['context']==accepted['budget']==1024 and len(accepted['results'])==6
    diagnosis=PREP/'producer_clock_diagnosis_17123781/results/diagnosis.json'
    clock=load(diagnosis)
    assert clock['status']=='timestamp_scope_diagnosis_only' and clock['inputs_unchanged']
    assert not clock['original_rejection_changed'] and not clock['qualified_performance'] and not clock['GPU_execution']
    raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','17093091','-o','JobIDRaw,State,ExitCode'],text=True)
    rows=[r.split('|') for r in raw.splitlines() if r.strip()]
    assert len(rows)==4 and {r[0] for r in rows}=={'17093091','17093091.batch','17093091.extern','17093091.0'}
    assert all(r[1:] == ['COMPLETED','0:0'] for r in rows)
    now=datetime.datetime.now(datetime.timezone.utc).isoformat()
    manifest=PREP/'results/campaign_progress.json'
    central=REPO/'docs/h200_measurement_limitations_20261125.md'
    with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        m=load(manifest);assert m['current_job_id']=='17172525'
        assert '17093091' in m['closed_job_ids'] and '17141110' in m['closed_job_ids']
        assert m['R53_physical_review']['accepted_matrix_contrasts']==11
        save(HERE/'results/families_before.json',m['families'])
        for family in m['families']:
            if family['id']=='P4a':
                family['reason']='Eleven independently reviewed physical contrasts: C8192/C16384/C32704 x whole versus chunk256/1024/4096 (nine distinct cohorts), plus C1024whole/chunk256 and C1024whole/chunk1024 (three pairs each). No cross-device/source/history pooling. C1024whole/chunk4096 remains incomplete after a third-pair compiler failure; job17172525 is its separate recovery. CleanTTFT, semantic attribution and independent context/prefix/width sweeps remain unfinished.'
                family['next']='Finish the current C1024whole/chunk4096 recovery under its own source/UUID and gates, then prioritize two-device producer/connector timing and full/restricted workers. Reuse all eleven accepted physical contrasts; do not recapture them by default. Remaining cleanTTFT, attribution and serving require separate qualification.'
                family['R53_complete1K_chunk1024']=dict(job_id='17141110',context=1024,conditions=['whole','chunk1024'],
                    independent_acquisitions_per_arm=3,captures=6,qualified_physical_totals=True,
                    review=str(review.relative_to(REPO)),review_sha256=sha(review),ordinary_TTFT_qualified=False,
                    achieved_HBM_GB_s=None,serving_qualified=False)
                family['historical_pending_physical_case']=family.get('active_pending_physical_case')
                family['active_pending_physical_case']=dict(job_id='17172525',context=1024,chunk_budget=4096,
                    status='submitted_separate_recovery_no_admission',accepted=False)
            if family['id'] in ('P3b','P5a'):
                family['historical_active_attempt_before_R54_reconciliation']=family.get('active_attempt')
                family['R51_closed_worker_attempt']=dict(job_id='17093091',status='terminal_functional_prerequisites_retained_clean_clock_gate_rejected',
                    diagnosis=str(diagnosis.relative_to(REPO)),diagnosis_sha256=sha(diagnosis),
                    clean_timing_qualified=False,serving_qualified=False,original_rejection_changed=False)
                family['active_attempt']=dict(job_id=None,status='await_current_physical_control_then_distinct_bounded_repair',
                    current_campaign_job='17172525',scope='Current allocation request is for one-device physical traffic, not a producer/consumer timing or serving acquisition.')
                family['reason']+=' R51 also closed: functional realKV/placement prerequisites retained, but producer samples vary inside measured calls and reject the unchanged5%clock gate. No clean worker timing or serving result is admitted.'
        basis='Eleven independently accepted physical-prefill contrasts, plus previously qualified eager curves and contention/baseline evidence, retained within original scopes. Current4096 recovery is pending; R51 producer-clock rejection remains. No complete priority family or new GPU result is claimed by metadata reconciliation.'
        assert m['progress_estimate']['percent']==35
        m['progress_estimate'].update(updated_utc=now,latest_basis=basis,basis=basis)
        m['progress_percentage_interpretation']=basis
        m['latest_family_metadata_reconciliation']=dict(root=str(HERE.relative_to(REPO)),updated_utc=now,
            accepted_physical_contrasts=11,rough_qualified_coverage_percent=35,GPU_execution=False,
            current_job_preserved=True,numerical_source_changed=False)
        m['updated_utc']=now
        note=('\n## 2026-12-15: stale family progress labels reconciled\n\n'
            'The family summaries still listed ten accepted physical contrasts and old producer/physical jobs as queued, '
            'while authoritative closeout and external review already recorded eleven contrasts and terminal producer-clock rejection. '
            'This limits interpretation of the former family labels, not the retained raw measurements. '
            'Reconciled P4a/P3b/P5a labels to existing accepted review and terminal Slurm evidence, retained prior metadata, '
            'and left rough coverage35%, all timing gates, current job17172525 and its source unchanged. '
            'Evidence, exact command and before/after: '+str(HERE.relative_to(REPO))+'/results/reconciliation.json and analysis/report.md. '
            'Resume: finish the current recovery and reconcile future family summaries after terminal independent review; no pending result counts as evidence.\n')
        with (REPO/'.git/h200_limitations.lock').open('a') as limitation:
            fcntl.flock(limitation,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with central.open('a') as stream:stream.write(note)
        save(manifest,m)
        save(HERE/'results/families_after.json',m['families'])
        result=dict(status='family_metadata_reconciled_from_existing_evidence',observed_utc=now,
            command='python3 -B '+str(Path(__file__).relative_to(REPO)),input_sha256={str(review.relative_to(REPO)):sha(review),str(diagnosis.relative_to(REPO)):sha(diagnosis)},
            previous_job_terminal_accounting=raw,current_job_id='17172525',accepted_physical_contrasts=11,
            qualified_coverage_percent=35,GPU_execution=False,new_scientific_results=False,
            no_gate_relaxed=True,numerical_source_changed=False)
        save(HERE/'results/reconciliation.json',result)
        (HERE/'analysis/report.md').write_text('# Family metadata reconciliation\n\nEleven physical-prefill contrasts are independently accepted. The family summary still said ten and retained obsolete active-job labels. Existing external review and terminal Slurm accounting now govern those labels; previous family metadata is preserved in results/families_before.json. P3b/P5a remain partial with R51 producer clock rejection and no clean timing/goodput admission.\n\nThis is a metadata correction, not a new GPU result. Coverage remains a rough35%; no priority family is declared complete. Current job17172525 and all numerical/private source files are untouched. Continue its same-device three-pair4096 recovery, then the owner-prioritized two-device producer/connector and worker work. Evidence and exact command are in results/reconciliation.json.\n')
        subprocess.run(['git','add','--',str(manifest.relative_to(REPO)),str(central.relative_to(REPO))],check=True)
    print(json.dumps(result))

if __name__=='__main__':main()
