"""Terminal-only metadata finalizer for the single-H200 recovery; no GPU work.

All writers and the observer must close before any run metadata is changed.
Scientific admission remains the independent reader's job after strict archival.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
JOB='17172525'
TERMINAL={'COMPLETED','FAILED','PREEMPTED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','DEADLINE','REVOKED'}

def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2)+'\n')

def terminal_accounting(raw):
    rows=[r.split('|') for r in raw.splitlines() if r.strip()]
    assert rows and all(len(r)==7 for r in rows),'Incomplete Slurm accounting columns'
    assert len({r[0] for r in rows})==len(rows),'Duplicate Slurm rows'
    parent,=[r for r in rows if r[0]==JOB]
    assert all(r[0]==JOB or r[0].startswith(JOB+'.') for r in rows)
    assert all(r[1].split()[0].rstrip('+') in TERMINAL for r in rows),'Slurm parent/step is nonterminal'
    tres=dict(x.split('=',1) for x in parent[6].split(',') if '=' in x)
    devices=int(tres.get('gres/gpu','0'))
    assert devices in (0,1) and (devices==0 or int(tres['gres/gpu:h200'])==1)
    elapsed=int(parent[5]);assert elapsed>=0
    return dict(rows=rows,state=parent[1],exit_code=parent[2],start=parent[3],end=parent[4],
        elapsed_s=elapsed,allocated_gpu_count=devices,allocated_gpu_hours=elapsed*devices/3600,
        preempted=parent[1].split()[0]=='PREEMPTED')

def case_disposition(traffic,outcome):
    records=[] if traffic is None else traffic.get('records',[])
    wanted={(a,c) for a in range(3) for c in ('whole','chunk4096')}
    keys=[(r['acquisition'],r['condition']) for r in records]
    assert len(keys)==len(set(keys)) and set(keys)<=wanted
    passed=[r for r in records if r['status']=='physical_capture_passed_pending_external_review']
    complete=(set(keys)==wanted and len(passed)==6 and outcome.get('status')=='prefill_physical_complete_pending_external_review'
        and outcome.get('numerical_cleanup',{}).get('cleanup_complete') is True and outcome.get('thermal_block') is None)
    return dict(budget=4096,context=1024,registered_arms=6,recorded_arms=[{k:r.get(k) for k in ('acquisition','condition','status','report_sha256')} for r in records],
        passed_controller_arms=len(passed),capture_complete=complete,independent_review_complete=False,
        status='complete_capture_pending_external_review' if complete else 'partial_or_failed_pending_diagnosis',
        ordinary_latency=None,bandwidth_GB_s=None,serving_qualified=False,primary_J_per_token=None,
        worker_status=outcome.get('status'),worker_error=outcome.get('error'),thermal_block=outcome.get('thermal_block'))

def stopped(record):
    cleanup=record.get('cleanup',record.get('driver_cleanup',record.get('numerical_cleanup')))
    assert cleanup and cleanup['cleanup_complete'] is True and not cleanup.get('remaining_live_pids',cleanup.get('remaining_pids',[]))

def plan(accounting):
    assert not Path('/proc/1975768').exists(),'Read-only watcher still live; wait for its terminal observation'
    roots=sorted(p for p in (REPO/'h200').glob('*_job'+JOB+'_*') if p.is_dir())
    for root in roots:
        assert not list((root/'results').glob('archive_transfer_*.json')),'Never rewrite archived metadata'
        receipt=root/'results/publication.json'
        if receipt.exists():
            value=load(receipt)
            assert value['status']=='remote_verified_after_closed_publisher' and value['returncode']==0
            stopped(value)
        for process in (root/'results/processes').glob('*.json'):
            value=load(process)
            if value.get('cleanup'):stopped(value)
            elif value.get('monitor'):
                publication=value['monitor']['publication']
                assert publication['status']=='closed_writer_bytes_verified' and publication['writer_stopped_before_copy'] is True
    parents=[p for p in roots if p.name.endswith('_prefill1K_controls')]
    assert len(parents)<=1
    cases=[];parent=None
    if parents:
        parent=parents[0];outcome=load(parent/'results/outcome.json')
        assert outcome['job_id']==JOB
        assert outcome['plan']==[dict(budget=4096,gpu_uuid=outcome['plan'][0]['gpu_uuid'],context=1024,conditions=['whole','chunk4096'],acquisitions=3)]
        for child in outcome.get('children_cleanup',[]):stopped(child)
        case=parent.with_name(parent.name+'_budget4096')
        if case.exists():
            worker_path=case/'results/worker_outcome.json'
            worker=load(worker_path) if worker_path.exists() else dict(status='no_closed_worker_outcome')
            if worker.get('numerical_cleanup'):stopped(worker)
            current=case/'results/current_process.json'
            if current.exists():
                value=load(current)
                assert value['status']=='idle','Owner did not close its numerical lifecycle; inspect terminal recovery evidence'
            path=case/'results/prefill_traffic.json'
            row=case_disposition(load(path) if path.exists() else None,worker)
            row['root']=str(case.relative_to(REPO))
            preflight=case/'results/flashinfer_compile_preflight.json'
            row['compiler_preflight_status']=load(preflight).get('status') if preflight.exists() else 'no_passed_compile_record'
            cases.append(row)
    for root in roots:
        journal=root/'results/publication_journal.json'
        if journal.exists():
            for record in load(journal)['records']:
                receipt=Path(record['receipt']);assert receipt.is_file()
                value=load(receipt);assert value['status']=='remote_verified_after_closed_publisher' and value['returncode']==0
                stopped(value)
    summary=dict(job_id=JOB,status='terminal_capture_review_pending' if cases else 'terminal_startup_or_entry_failure_no_case',
        observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**accounting,
        cases=cases,independent_review_complete=False,terminal_archive_complete=False,
        finalizer_source_sha256=sha(__file__),run_roots=[str(p.relative_to(REPO)) for p in roots],
        writer_closure_scope='Recorded owner cleanup and closed monitors on the actual allocation plus terminal Slurm rows. Remote actor PIDs are never checked against login-node /proc.',
        next_required='Publish finalized metadata and evidence, strictly verify every archive/member/live tree, then independently review all six4096arms. Preserve every failure; no unchanged retry or admission from exit status.')
    return parent,summary

def main(args):
    raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',JOB,'-o','JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,AllocTRES'],text=True)
    try:accounting=terminal_accounting(raw)
    except (AssertionError,ValueError) as error:
        if args.check_only:
            print(json.dumps(dict(status='not_terminal_no_run_reads_or_writes',error=repr(error),raw_accounting=raw)));return
        raise
    parent,summary=plan(accounting)
    if args.check_only:
        print(json.dumps(dict(status='terminal_plan_validated_no_writes',summary=summary)));return
    closeout=PREP/('allocation_closeout_'+JOB)
    assert not closeout.exists(),'Inspect existing/partial closeout before resuming; never overwrite blindly'
    for name in ('results','analysis'):(closeout/name).mkdir(parents=True,exist_ok=False)
    (closeout/'finalize.py').write_bytes(Path(__file__).read_bytes())
    for row in summary['cases']:
        case=REPO/row['root'];write(case/'results/case_manifest.json',row)
        with (case/'analysis/report.md').open('a') as stream:
            stream.write('\n## Terminal allocation closeout\n\n'+json.dumps(row)+'\n\nController dispositions only; independent strict terminal/source/reference/replay/counter/monitor/archive review pending. Instrumented durations and CPU preflight do not establish cleanTTFT, bandwidth, serving or energy.\n')
    if parent is not None:
        write(parent/'results/case_manifest.json',summary);write(parent/'STATUS.json',summary)
        with (parent/'analysis/report.md').open('a') as stream:stream.write('\n## Terminal allocation closeout\n\n'+json.dumps(summary)+'\n')
    write(closeout/'results/terminal_accounting.json',summary)
    (closeout/'analysis/report.md').write_text('# Terminal single-H200 recovery closeout\n\n'+json.dumps(summary,indent=2)+'\n\nMetadata is finalized before publication/archive. Scientific acceptance remains pending independent review.\n')
    print(json.dumps(dict(status=summary['status'],elapsed_s=summary['elapsed_s'],allocated_gpu_hours=summary['allocated_gpu_hours'])))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check-only',action='store_true')
    main(parser.parse_args())
