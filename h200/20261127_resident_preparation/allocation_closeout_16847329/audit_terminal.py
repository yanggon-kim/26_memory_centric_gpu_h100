"""Initial R42 preemption closeout gate; preserve original partial metadata."""
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(HERE.parent/'connector_review_16847329'))
import contracts as C

def main():
    raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',C.JOB,'-o',
        'JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,NodeList'],text=True,env=dict(os.environ,TZ='UTC'))
    rows=C.terminal(raw)
    states={v[0]:v[1:3] for v in rows}
    assert states=={C.JOB:['PREEMPTED','0:0'],C.JOB+'.batch':['FAILED','143:0'],
        C.JOB+'.extern':['COMPLETED','0:0'],C.JOB+'.0':['FAILED','143:0']}
    root=REPO/'h200/20261209_job16847329_connector32K'
    outcome=C.load(root/'results/worker_outcome.json')
    assert outcome['status']=='failed_or_partial' and outcome['error']=='SystemExit(143)' and outcome['safe_to_archive'] is False
    assert len(outcome['thermal_qualification'])==2 and all(v['passed'] is True and v['blocked'] is None for v in outcome['thermal_qualification'])
    for kind,code in (('functional',0),('connector',0),('physical',-15)):
        row=C.load(root/'results'/(kind+'_controller.json'));assert row['exit_code']==code
    receipts={}
    for path in root.rglob('results/publications/*.json'):
        row=C.load(path)
        assert row['status']=='completed' and row['returncode']==0 and row['cleanup_complete'] is True and not row['remaining_pids']
        receipts[str(path)]=C.sha(path)
    assert receipts
    live=[]
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid!=os.getuid():continue
            args=proc.joinpath('cmdline').read_bytes().decode().split('\0')
            names=[Path(v).name for v in args[1:] if v and not v.startswith('-')]
            if any(v in {'checkpoint_h200.py','archive_h200.py','archive_h200_priority.py','archive_priority.py'} for v in names):live.append(dict(pid=int(proc.name),args=args))
        except (OSError,UnicodeError):continue
    assert not live,live
    child=root/'20261209_job16847329_native_functional_c32704'
    helper=C.module('R42_initial_archive',HERE.parent/'allocation_closeout_16473859/review.py')
    archives=[helper.verify_archive(p) for p in (child,root/'connector_semantic')]
    case=root/'post_connector_prefill/c16384_chunk1024'
    captures=C.load(case/'results/prefill_traffic.json')
    expected={(0,'whole'),(0,'chunk1024'),(1,'whole'),(1,'chunk1024'),(2,'whole')}
    assert captures['physical_comparison_complete'] is False and len(captures['records'])==5
    assert {(r['acquisition'],r['condition']) for r in captures['records']}==expected
    finished={}
    session=C.load(case/'session.json')
    for row in captures['records']:
        assert row['status']=='physical_capture_passed_pending_external_review' and row['replays']['passed'] is True
        label='P4a_prefill_c16384_a'+str(row['acquisition'])+'_'+row['condition']
        path=case/'results/processes'/(label+'.json');record=C.load(path)
        assert record==row['producer'] and record['source_freeze_identity']==C.NUM
        finished[label]=dict(process_sha256=C.sha(path),closed_monitor=C.spool_contract(record,session,case))
    last=case/'results/processes/P4a_prefill_c16384_a2_chunk1024.json'
    assert not C.load(last).get('status') and not (case/'results/worker_outcome.json').exists()
    parent=next(v for v in rows if v[0]==C.JOB)
    result=dict(status='terminal_preempted_partial_initial_gate_verified',observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        job_id=C.JOB,raw_accounting=raw,parent_elapsed_s=int(parent[5]),allocation_gpu_hours=int(parent[5])*2/3600,
        publishers=receipts,local_campaign_writers=live,closed_child_archives=archives,finished_arm_monitors=finished,
        interrupted_final_arm=dict(path=str(last),sha256=C.sha(last),final_disposition_absent=True),
        parent_archive_pending=True,remote_PID_inspection='Denied by pam_slurm_adopt after allocation termination; no remote PID-disappearance claim',
        physical_comparison_qualified=False,scope='Initial terminal/publisher/closed-child archive and finished monitor gate. Parent preservation archive, exact source preservation and independent scientific review still required.')
    with (HERE/'results/initial_terminal_gate.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:result[k] for k in ('status','parent_elapsed_s','allocation_gpu_hours')}))

if __name__=='__main__':main()
