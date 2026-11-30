"""Reconcile stale family summaries against selected sealed accepted reviews.

Metadata only: no new numerical reanalysis, captures or coverage credit. Never
write archived roots. Keep the queued job, blocked cases and full scope intact.
"""
import hashlib
import json
from pathlib import Path
import tarfile
import datetime as dt

REPO=next(p for p in Path(__file__).resolve().parents if (p/'.git').is_dir())
HERE=Path(__file__).resolve().parent
BASE=REPO/'h200/20261127_resident_preparation'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text())
def write(path,data):Path(path).write_text(json.dumps(data,indent=2)+'\n')


def sealed_review(path):
    path=path.resolve();root=path.parents[1]
    receipts=list((root/'results').glob('archive_transfer_*.json'));assert len(receipts)==1
    receipt=load(receipts[0]);assert receipt['status']=='archive_transfer_verified' and receipt['every_archive_member_verified']
    manifest=Path(receipt['source_manifest']);assert sha(manifest)==receipt['manifest_sha256']
    relative=str(path.relative_to(root));entry=next(r for r in load(manifest)['files'] if r['path']==relative)
    assert sha(path)==entry['sha256']
    archive=Path(receipt['archive']);assert sha(archive)==receipt['archive_sha256']==receipt['destination_sha256']
    with tarfile.open(archive,'r:gz') as tar:
        matches=[m for m in tar.getmembers() if m.isfile() and (m.name==relative or m.name.endswith('/'+relative))]
        assert len(matches)==1
        assert hashlib.sha256(tar.extractfile(matches[0]).read()).hexdigest()==sha(path)
    return load(path),dict(review=str(path.relative_to(REPO)),review_sha256=sha(path),archive=str(archive),
        archive_sha256=sha(archive),selected_archive_member=relative,live_review_matches_verified_archive=True,
        manifest=str(manifest.relative_to(REPO)),manifest_sha256=sha(manifest),receipt=str(receipts[0].relative_to(REPO)),receipt_sha256=sha(receipts[0]))


def main():
    output=HERE/'results/reconciliation.json';assert not output.exists(),'one explicit reconciliation only; inspect prior result before rerunning'
    curve,cproof=sealed_review(BASE/'resident16k_review_16372520/results/independent_reproduction.json')
    tail,tproof=sealed_review(BASE/'longoutput512_case_16372520/results/longoutput512_CPU_review.json')
    assert curve['status']=='qualified16Kconditioned_eager_curve_independently_reproduced'
    assert curve['timing_conditions']==27 and curve['timed_trials']==270
    assert curve['original_clock_qualifications_independently_reproduced']==27
    assert curve['NVIDIA_thresholds_derived_from_AMD'] is False
    placements=curve['actual_decoder_placement_proofs_independently_reparsed']
    assert len(placements)==7 and all(r['actual_decoder_context_verified'] and r['kernel_launches']>0 for r in placements)
    thresholds={k:curve['thresholds'][k]['smallest_tested_demonstrated_sm_count'] for k in ('0.05','0.1','0.25')}
    assert thresholds=={'0.05':132,'0.1':80,'0.25':40}
    assert tail['qualified_timing_baseline'] and tail['strict_full512_dynamic_and_unchanged_StaticCache_passed']
    assert tail['independent_acquisitions']==3 and tail['warmups_per_acquisition']==3 and tail['timed_trials_per_acquisition']==10
    assert tail['timed_trials_total']==30 and tail['pure_decode_timed_tokens']==15330 and tail['generated_tokens']==512
    assert tail['all_original_clocks_independently_reproduced'] and tail['primary_J_per_token'] is None
    path=BASE/'results/campaign_progress.json';before=load(path);after=json.loads(json.dumps(before))
    write(HERE/'results/previous_campaign_manifest.json',before)
    families={r['id']:r for r in after['families']};changes=[]
    row=families['P1b'];changes.append(dict(id='P1b',previous_reason=row.get('reason'),previous_next=row.get('next')))
    row.update(reason='Qualified conditioned eager B1/C16384 sweep retained:3independent acquisitions x9conditions x10trials,27original clock qualifications and7actual decoder placement proofs. B8/B32 strict-reference/capacity outcomes remain blocked separately; optimized restriction remains blocked. No crossUUID/source/context timing pooling.',
        next='Reuse qualified16Kcurve in its original scope. Preserve B8/B32 and optimized restriction blocks; complete eligible traffic/serving and unresolved long-context/refinement cases without repeating accepted curves by default.',
        qualified_16K_curve=dict(status=curve['status'],review=cproof['review'],review_sha256=cproof['review_sha256'],job_id='16372520',
            source_identity=curve['source_identity'],gpu_uuid=curve['gpu_uuid'],timed_trials=270,conditions=27,placement_proofs=7,
            smallest_tested_SM_within_5_10_25_percent=thresholds,archive_sha256=cproof['archive_sha256'],scope=curve['scope']))
    row=families['P4b'];changes.append(dict(id='P4b',previous_status=row['status'],previous_reason=row.get('reason')))
    row.update(status='partial',reason='Qualified512-output conditioned eager aggregate baseline retained.2048-output cohort has2of3independently verified acquisitions; its remainder is queued in16378164.4096output,per-token tails,injection,prefix and loaded/mixed comparisons remain pending.',
        qualified_512_baseline=dict(status=tail['status'],review=tproof['review'],review_sha256=tproof['review_sha256'],job_id='16372520',
            source_identity=tail['source_identity'],gpu_uuid=tail['gpu_uuid'],independent_acquisitions=3,timed_trials=30,
            pure_decode_timed_tokens=15330,aggregate_ms_per_tick=tail['aggregate_ms_per_tick'],archive_sha256=tproof['archive_sha256'],
            scope=tail['scope'],primary_J_per_token=None),
        next='Preserve queued16378164. Complete2048cohort under its declared same-device/source eligibility or fresh identified cohort; then eligible4096/injection/prefix/load work. Do not repeat qualified512aggregate by default.')
    after.update(updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),last_family_metadata_reconciliation=str(output.relative_to(REPO)),
        progress_percentage_interpretation='Approximate qualified scientific subcase coverage inherited from latest closeout; not jobs completed, GPU utilization or fraction of entire families finished. Metadata reconciliation adds no scientific coverage.')
    assert after['current_job_id']==before['current_job_id']=='16378164'
    assert after['closed_job_ids']==before['closed_job_ids'] and after['closed_allocated_gpu_hours']==before['closed_allocated_gpu_hours']
    assert after['rough_qualified_scientific_coverage_percent']==before['rough_qualified_scientific_coverage_percent']==26
    assert [r for r in after['families'] if r['id'] not in ('P1b','P4b')]==[r for r in before['families'] if r['id'] not in ('P1b','P4b')]
    result=dict(status='sealed_review_metadata_reconciled_no_new_measurements',checked_utc=after['updated_utc'],changes=changes,
        verified_review_archives=[cproof,tproof],archive_inputs_modified=False,new_numerical_analysis=False,new_GPU_measurements=False,
        queued_job_preserved='16378164',closed_GPU_hours_unchanged=before['closed_allocated_gpu_hours'],qualified_coverage_percent_unchanged=26,
        note='Only selected accepted review bytes and their declared scope/counts were revalidated against sealed archives. Original acquisition/clock/placement numerical reanalyses are retained evidence, not rerun by this metadata repair.')
    write(output,result);write(path,after)
    print(json.dumps({k:v for k,v in result.items() if k not in ('changes','verified_review_archives')}))


if __name__=='__main__':main()
