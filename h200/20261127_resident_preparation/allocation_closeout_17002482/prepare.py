"""Account R47 exactly once after terminal source/reference/failure audit."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert not (HERE/'results/closeout.json').exists()
    raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','17002482',
        '-o','JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,NodeList'],text=True,env=dict(os.environ,TZ='UTC'))
    rows=[r.split('|') for r in raw.splitlines() if r.strip()]
    assert len(rows)==4 and {r[0] for r in rows}=={'17002482','17002482.batch','17002482.extern','17002482.0'}
    assert all(r[1] in ('FAILED','COMPLETED') for r in rows)
    row=next(r for r in rows if r[0]=='17002482');assert row[1:3]==['FAILED','1:0']
    audit=load(HERE/'results/failure_review.json')
    assert audit['status']=='terminal_failure_and_reference_evidence_reviewed_no_worker_qualification'
    assert audit['strict_unit_archive_count']==11 and len(audit['reference_proofs'])==2
    assert not audit['reference_transfer_to_future_allocation_permitted']
    repair=load(PREP/'eager_output_repair_17002482/results/regression.json')
    assert repair['status']=='original_regression_reproduced_candidate_four_tests_passed'
    assert [r['returncode'] for r in repair['records']]==[1,0]
    manifest=PREP/'results/campaign_progress.json';campaign=load(manifest)
    assert '17002482' not in campaign['closed_job_ids']
    elapsed=int(row[5]);hours=elapsed*2/3600
    result=dict(status='reviewed_closed_pending_final_seals',job_id='17002482',accounting=raw,
        accounting_timezone='UTC',parent_elapsed_s=elapsed,allocation_gpu_hours=hours,
        previous_GPU_hours=campaign['closed_allocated_gpu_hours'],
        total_GPU_hours=campaign['closed_allocated_gpu_hours']+hours,
        numerical_identity=audit['numerical_identity'],archives=load(HERE/'results/terminal_unit_archives.json'),
        failure_review_sha256=sha(HERE/'results/failure_review.json'),
        repair_evidence_sha256=sha(PREP/'eager_output_repair_17002482/results/regression.json'),
        references_verified_in_original_scope=2,worker_capture_qualified=False,
        failed_capture='Missing output mkdir in direct actor main wrapper; both actor run files absent and no Nsight reports.',
        failure_receipt_limit='Producer rejected missing synchronized completion; consumer supervisor receipt unfinished.',
        source_epoch_sealed=True,all_eleven_unit_archives_verified=True,
        remaining_seals=['allocation_observer_17002482','eager_output_repair_17002482','allocation_closeout_17002482'],
        clean_timing_qualified=False,serving_qualified=False,primary_energy_qualified=False,
        full_campaign_complete=False,next_command='git pull --ff-only',
        next_scope='After final closeout publication/seal and safe ff-only pull, activate one-file output-directory repair with new exact342+3source declaration, publish and submit one sequential two-H200 worker continuation. Reacquire references on fresh UUID/source; reuse prior science only in its qualified scope.')
    with (HERE/'results/closeout.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    campaign['closed_job_ids'].append('17002482');campaign['closed_allocated_gpu_hours']=result['total_GPU_hours']
    campaign.update(updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),latest_closed_job_id='17002482',
        last_closed_job_id='17002482',last_closed_outcome=result['failed_capture'],
        last_closed_results='h200/20261212_job17002482_native_functional_c4096_eagerref_finite_eager_workers',
        last_closed_evidence=str((HERE/'results/closeout.json').relative_to(REPO)),
        current_stage='R47_reviewed_closed_pending_final_seals',current_allocation_active=False,
        current_allocation_running=False,current_allocated_gpu_count=0,R47_closed_evidence=result,
        next_command=result['next_command'],next_required_action=result['next_scope'])
    manifest.write_text(json.dumps(campaign,indent=2)+'\n')
    (HERE/'analysis').mkdir(exist_ok=True)
    (HERE/'analysis/report.md').write_text('# R47 allocation closeout\n\n'
        'Both distinct B1/C4096/full64 eager references passed independent dynamic-HF/unchanged StaticCache, exact source/process/monitor and strict archive review in their original scope. Known-data transport passed its component review. The stock real-KV actor capture failed before model initialization because the direct wrapper omitted exclusive output mkdir. Green132/112 were unstarted. No clean timing, actual decoder restriction, serving/goodput or energy qualification.\n\n'
        'Producer exit1 was rejected for missing synchronized completion; consumer supervisor metadata remained unfinished after peer stop. Preserve both states; no closed consumer monitor/drain is inferred. All4 Slurm records are terminal. Eleven underlying units are strictly sealed; receipt-only handoff is excluded. Original342+3source remains preserved.\n\n'
        'Bounded candidate adds exclusive output mkdir after unchanged guards; original regression reproduced, candidate4/4actual-entrypoint CPU tests passed. No GPU proof from these fixtures. Next: publish and seal final units; safe git pull --ff-only; activate/publish exact repaired source and submit sequential two-H200 continuation. Fresh allocation must acquire fresh source/UUID references.\n\n'
        f'Elapsed {elapsed}s; {hours} allocated GPUh counted once; total {result["total_GPU_hours"]}. Full campaign active at approximately34%qualified subcase coverage;4/8GPU andTP deferred.\n')
    print(json.dumps({k:result[k] for k in ['status','allocation_gpu_hours','total_GPU_hours']}))
if __name__=='__main__':main()
