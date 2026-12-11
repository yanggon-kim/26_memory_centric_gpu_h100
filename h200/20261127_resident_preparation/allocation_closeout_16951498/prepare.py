"""Account R46 once, retaining thermal failure and independent physical result."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
JOB='16951498'
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n')
def main():
    raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',JOB,'-o','JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,NodeList'],text=True,env=dict(os.environ,TZ='UTC'))
    rows=[r.split('|') for r in raw.splitlines() if r.strip()]
    assert len(rows)==4 and {r[0] for r in rows}=={JOB,JOB+'.batch',JOB+'.extern',JOB+'.0'}
    assert all(r[1:3]==['COMPLETED','0:0'] for r in rows)
    parent=REPO/'h200/20261211_job16951498_compiler4096'
    outcome=load(parent/'results/worker_outcome.json')
    assert outcome['status']=='independent_cases_partial_or_failed' and outcome['safe_to_archive'] is True
    assert {r['kind']:r['exit_code'] for r in outcome['children']}==dict(compilerOrigin=1,prefill32K4096=0)
    roles=load(parent/'environment/admission.json')['uuid_roles']
    thermal={r['gpu_uuid']:r for r in outcome['thermal_qualification']}
    assert thermal[roles['compilerOrigin']]['passed'] is False
    assert thermal[roles['prefill32K4096']]['passed'] is True
    publishers={}
    for root in (parent,parent.with_name(parent.name+'_compilerOrigin'),parent.with_name(parent.name+'_prefill32K4096')):
        receipts=list(root.rglob('results/publications/*.json'));assert receipts
        for path in receipts:
            r=load(path)
            assert r['status']=='completed' and r['returncode']==0 and r['cleanup_complete'] and not r['remaining_pids']
            publishers[str(path)]=sha(path)
    physical_root=PREP/'compiler_cache32K_review_preparation_16915213'
    physical_path=physical_root/'results/physical32K4096_review.json'
    summary_path=physical_root/'results/physical_summary.json'
    failure_path=PREP/'compiler_thermal_review_16951498/results/review.json'
    physical,summary,failure=map(load,(physical_path,summary_path,failure_path))
    assert physical['context']==summary['context']==32704
    assert physical['complete_physical_prefill_totals_reproduced'] and len(physical['results'])==6
    assert physical['terminal_Slurm_verified'] and physical['source_process_and_archives_verified']
    assert summary['status']=='complete_physical_comparison_independently_reviewed' and summary['review_sha256']==sha(physical_path)
    assert failure['status']=='terminal_thermal_stop_and_partial_recovery_verified_not_qualified'
    assert failure['accepted_measured_trials']==0 and failure['recorded_warmup_ticks']==64
    assert failure['source_identity']==physical['numerical_identity']
    source=PREP/'source_epoch_preservation_576b_16951498'
    preserved=load(source/'results/preservation.json')
    assert preserved['numerical_files']==339 and preserved['private_files']==21
    assert preserved['numerical_identity']==physical['numerical_identity']
    for row in preserved['records']:assert sha(source/row['preserved'])==row['sha256']
    manifest=PREP/'results/campaign_progress.json';campaign=load(manifest)
    assert JOB not in campaign['closed_job_ids'] and len(campaign['closed_job_ids'])==45
    elapsed=int(next(r for r in rows if r[0]==JOB)[5]);hours=elapsed*2/3600
    for folder in ('results','analysis'):(HERE/folder).mkdir(exist_ok=False)
    write(HERE/'results/manifest_before.json',campaign)
    archives={p['archive']:p for p in physical['archives']}
    for p in failure['archives'].values():archives[p['archive']]=p
    assert len(archives)==4
    result=dict(status='scoped_reviews_complete_pending_unit_archives',job_id=JOB,observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),raw_accounting=raw,accounting_timezone='UTC',parent_elapsed_s=elapsed,allocation_gpu_hours=hours,previous_GPU_hours=campaign['closed_allocated_gpu_hours'],total_GPU_hours=campaign['closed_allocated_gpu_hours']+hours,parent_case_disposition=outcome,publishers=publishers,numerical_identity=physical['numerical_identity'],uuid_roles=roles,independent_review_sha256={str(p.relative_to(REPO)):sha(p) for p in (physical_path,summary_path,failure_path)},archives=list(archives.values()),source_preserved=True,source_epoch_sealed=False,completed_contexts=[32704],captures_per_context=6,chunk_budget=4096,physical_comparisons_qualified=True,compiler_origin_qualified=False,compiler_thermal_stop_verified=True,compiler_intrinsic_failure_proven=False,compiler_accepted_trials=0,clean_TTFT_qualified=False,bandwidth_qualified=False,semantic_attribution_qualified=False,serving_qualified=False,primary_energy_qualified=False,full_campaign_complete=False,next_preparation='h200/20261127_resident_preparation/eager_launch_preparation_16951498',next_command='Publish and seal this closeout, then safe git pull --ff-only and activate the outcome-selected two-H200 eager worker pilot.')
    write(HERE/'results/closeout.json',result)
    campaign['closed_job_ids'].append(JOB);campaign['closed_allocated_gpu_hours']=result['total_GPU_hours']
    campaign.update(updated_utc=result['observed_utc'],latest_closed_job_id=JOB,last_closed_job_id=JOB,last_closed_outcome='COMPLETED parent;32Kchunk4096 physical counts qualified; compiler guard stopped SIGTERM after86C thermal event',last_closed_results=str(parent.relative_to(REPO)),last_closed_evidence=str((HERE/'results/closeout.json').relative_to(REPO)),current_job_state='COMPLETED',current_state='COMPLETED',current_observed_state='TERMINAL_ALL_FOUR',current_job_observed_state='COMPLETED',current_allocation_active=False,current_allocation_running=False,current_allocated_gpu_count=0,current_queue_reason=None,current_stage=result['status'],R46_closed_evidence=result,next_command=result['next_command'],next_exact_command=result['next_command'],next_required_action='Publish/strictly seal source,scoped reviews,stopped watcher and observer; safe ff-only pull; prioritize prepared full versus eager restricted decode-worker pilot. No unchanged retry on thermally blocked GPU. Defer4/8GPU/TP.')
    for family in campaign['families']:
        if family['id']=='P4a':
            family['R46_complete_chunk4096']=dict(contexts=[32704],captures=6,qualified_physical=True,clean_TTFT=False,bandwidth=False,review=str(physical_path.relative_to(REPO)))
            family['R46_compiler_origin']=dict(qualified=False,accepted_trials=0,warmup_ticks=64,stop='Parent thermal safety SIGTERM at86C, thermal_active true,reason32; intrinsic compiler failure not proven',audit=str(failure_path.relative_to(REPO)))
    campaign['progress_percentage_interpretation']='Approximate qualified scientific subcase coverage remains34%;R46 adds32Kchunk4096 physical counts, no family complete and no clean timing/serving increment.'
    manifest.write_text(json.dumps(campaign,indent=2)+'\n')
    medians=summary['per_condition_median_bytes'];ratios=[r['DRAM_total_bytes'] for r in summary['paired_chunk_over_whole_ratios']]
    (HERE/'analysis/report.md').write_text('# R46 allocation closeout\n\n32K whole/chunk4096 physical prefill passed independent review: whole '+str(medians['whole']['DRAM_total_bytes']/1e9)+'GB, chunk '+str(medians['chunk4096']['DRAM_total_bytes']/1e9)+'GB; paired ratios '+str(ratios)+'. Complete prefill plus first selected token; no clean TTFT/BW/goodput/energy inference.\n\nCompiler actor was deliberately stopped by the thermal guard at86C with thermal_active=true,reason32. Exit-15,64warmup ticks,0accepted trials. This does not establish intrinsic compiler failure. Recovered343text files/3maps remain unqualified; strict source/process/closed-monitor/archive failure audit passed. No unchanged retry on the blocked device or system changes.\n\nAll4Slurm records terminal; elapsed '+str(elapsed)+'s, '+str(hours)+'allocatedGPUh counted once. Exact339+21source preserved. Full campaign active;4/8GPU/TP deferred. Next: publish/strictly seal this closeout, safe ff-only pull, then outcome-selected two-H200 full/eager-Green worker pilot.\n')
    print(json.dumps({k:result[k] for k in ('status','allocation_gpu_hours','total_GPU_hours')}))
if __name__=='__main__':main()
