"""Terminal-only R26 closeout; preserve successful controls and failed timings."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
BASE=HERE.parent
def load(path):return json.loads(path.read_text())
def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert not (HERE/'results/closeout.json').exists(),'record allocation hours exactly once'
    accounting=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','16382256',
        '-o','JobIDRaw,State,ExitCode,ElapsedRaw,Start,End,AllocTRES'],text=True)
    rows=[row.split('|') for row in accounting.splitlines() if row.split('|')[0]=='16382256']
    assert len(rows)==1 and rows[0][1:4]==['COMPLETED','0:0','2958']
    queue=subprocess.check_output(['timeout','25s','squeue','-u','jkim4112','-h','-o','%i|%j|%T'],text=True)
    assert not any(row.startswith('16382256|') for row in queue.splitlines())
    parent=REPO/'h200/20261130_job16382256_metadata_first'
    reviews={}
    for name,status in [('intrusive','external_functional_review_passed'),('metadata','external_metadata_functional_review_passed')]:
        path=parent/'results'/(name+'_external_review.json');value=load(path)
        assert value['status']==status and value['inputs_unchanged'] and value['performance_qualified'] is False
        reviews[name]=dict(path=str(path),sha256=sha(path),status=status)
    archives=[]
    roots=[REPO/'h200/20261130_job16382256_native_functional_c16384_eagerref_finite_distinct',parent,
        parent.with_name(parent.name+'_metadata_control'),parent.with_name(parent.name+'_windows_c4096'),
        parent.with_name(parent.name+'_windows_c32704')]
    for root in roots:
        receipts=list((root/'results').glob('archive_transfer_*.json'));assert len(receipts)==1
        receipt=load(receipts[0]);assert receipt['status']=='archive_transfer_verified' and receipt['every_archive_member_verified']
        assert sha(receipt['archive'])==receipt['archive_sha256']
        assert sha(receipt['source_manifest'])==receipt['manifest_sha256']
        archives.append(dict(root=str(root),receipt=str(receipts[0]),archive=receipt['archive'],sha256=receipt['archive_sha256'],destination_rehashed=True))
    progress=BASE/'results/campaign_progress.json';data=load(progress)
    assert '16382256' not in data['closed_job_ids'];save(HERE/'results/previous_campaign_progress.json',data)
    data['closed_job_ids'].append('16382256');data['closed_allocated_gpu_hours']+=2958*2/3600
    now=dt.datetime.now(dt.timezone.utc).isoformat()
    data.update(updated_utc=now,latest_closed_job_id='16382256',current_job_state='COMPLETED',current_observed_state='COMPLETED',
        current_allocation_running=False,current_allocation_active=False,current_actual_end='2026-11-30T16:25:31+00:00',
        current_comparison_disposition='Intrusive and metadata-only2request correctness independently passed;4Kwindow clock rejected;32Kreference passed and timing stopped for observed91C/SWthermal slowdown. No clean timing/BW/serving acceptance.',
        next_visible_scheduler_poll_not_before=None,next_exact_command='git -c pull.rebase=false pull --ff-only',
        next_job_exclude_nodes=['atl1-1-02-014-9-0','atl1-1-02-012-23-0'],
        latest_status='R26COMPLETEDafterthermalstop;functional controls passed;timing pilots rejected/partial;28%rough qualified coverage.')
    data['current_native_functional_disposition']=reviews['intrusive']
    data['current_native_metadata_disposition']=reviews['metadata']
    for family in data['families']:
        if family['id'] in ('P3b','P5a'):
            family['current_metadata_control']=dict(status='external_metadata_functional_review_passed',evidence=reviews['metadata']['path'],
                source_identity='c0300aac17ab1e0da64a5eeb3c5326921706d058791b1c93d1e00a09bebc8230',requests=2,outputs_each=64,performance_qualified=False)
        if family['id'] in ('P2a','P5c'):
            family['exact_window_R26']=dict(status='clock_rejected_and_thermal_stopped',
                evidence='h200/20261127_resident_preparation/thermal_limit_16382256/analysis/report.md',
                clean_bandwidth_GB_s=None,comparison_qualified=False,unchanged_retry_authorized=False)
    save(progress,data)
    result=dict(job_id='16382256',terminal_state='COMPLETED',exit_code='0:0',elapsed_s=2958,
        allocated_GPU_hours=2958*2/3600,cumulative_closed_GPU_hours=data['closed_allocated_gpu_hours'],
        ended_after_operator_thermal_stop=True,preempted=False,independent_reviews=reviews,
        archives=archives,coverage_percent=28,accounting=accounting,user_queue=queue,recorded_utc=now)
    save(HERE/'results/closeout.json',result)
    save(BASE/'results/live_scheduler_16382256.json',dict(job_id='16382256',state='COMPLETED',exit_code='0:0',
        actual_start_utc='2026-11-30T15:36:13+00:00',actual_end_utc='2026-11-30T16:25:31+00:00',
        elapsed_s=2958,evidence=str(HERE/'results/closeout.json'),next_visible_scheduler_poll_not_before=None))
    print(json.dumps({k:v for k,v in result.items() if k not in ('archives','accounting','independent_reviews','user_queue')}))


if __name__=='__main__':main()
