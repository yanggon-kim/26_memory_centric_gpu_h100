"""Fresh pair prerequisites,32K exact windows and4096-output eager baseline."""
import argparse
import datetime as dt
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from common import REPO,finish
from h200_priority_campaign import load,write,sha,limitation
from h200_native_functional_campaign import role_environment

PREP=Path(__file__).resolve().parent

def task_specs(core):
    return [('longoutput4096',core/'model/producer','capture_longoutput.py',['--generated-tokens','4096']),
            ('windows_c32704',core/'model/consumer','window_pipeline.py',['--context','32704'])]


def main(args):
    job=os.environ['SLURM_JOB_ID'];assert job.isdigit()
    parent=REPO/'h200'/f'{dt.datetime.now():%Y%m%d}_job{job}_continuation'
    for name in ('results','logs','analysis','environment'):(parent/name).mkdir(parents=True,exist_ok=False)
    (parent/'analysis/report.md').write_text('# Two-H200 continuation after R28\n\nFresh C128 paired prerequisites precede an independent4096-output conditioned eager baseline and32K exact-window pilot/actualcoverage/complete3x10comparison. The rejected R28C4096window pilot is not repeated. Fresh source/job/UUID/full-lengthHF, original clocks/output/ownership and thermal gates remain; old pilot evidence never substitutes for fresh allocation admission. Publishing uses the bounded exact-SHA read repair. No bandwidth, energy or serving promotion by exit code.\n')
    children=[];outcome={'status':'preparing','job_id':job,'scientific_complete':False}
    def interrupted(signum,frame):raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,interrupted)
    try:
        visibility=load(Path(os.environ['H200_VISIBILITY_MANIFEST']))
        assert visibility['slurm_job_id']==job and len(set(visibility['gpu_uuids']))==2
        from thermal_guard import Guard
        # Check both allocated UUIDs before paying for model startup.
        for index,uuid in enumerate(visibility['gpu_uuids']):
            guard=Guard(dict(gpu_uuid=uuid),parent/'environment'/('thermal_preflight_'+str(index)))
            try:guard.start()
            finally:guard.close()
            assert guard.blocked is None,'allocated device thermal admission failed'
        command=[sys.executable,REPO/'scripts/h200_native_functional_campaign.py','--context','128',
            '--reference-engine','eager','--preceding-job',args.preceding_job]
        write(parent/'environment/launch.json',dict(command=list(map(str,command)),
            orchestration_sources={str(p.relative_to(REPO)):sha(p) for p in PREP.glob('*.py')},
            scope='All numerical children use canonical frozen scripts. CPU orchestration is independently pinned.'))
        with (parent/'logs/prerequisites.log').open('x') as log:
            subprocess.run(list(map(str,command)),stdout=log,stderr=subprocess.STDOUT,check=True)
        roots=list((REPO/'h200').glob('*_job'+job+'_native_functional_eagerref'))
        assert len(roots)==1;core=roots[0]
        assert load(core/'results/worker_outcome.json')['status']=='functional_prerequisites_passed'
        receipts=list((core/'results').glob('archive_transfer_*.json'));assert len(receipts)==1
        assert load(receipts[0])['status']=='archive_transfer_verified'
        tasks=task_specs(core)
        records=[]
        for name,role,entry,extra in tasks:
            session,_,env=role_environment(role)
            root=parent.with_name(parent.name+'_'+name)
            command=[session['python'],'-u',PREP/entry,'--root',root,'--session',role/'session.json',*extra]
            log=(parent/'logs'/(name+'.log')).open('x')
            proc=subprocess.Popen(list(map(str,command)),env=env,stdout=log,stderr=subprocess.STDOUT,cwd=REPO)
            children.append((proc,log));records.append(dict(name=name,root=str(root),pid=proc.pid,
                command=list(map(str,command)),gpu_uuid=session['gpu_uuid'],exit_code=None))
        write(parent/'results/children.json',records)
        # Independent peers continue when one fails. Wait observes these same PIDs.
        while any(proc.poll() is None for proc,_ in children):
            for record,(proc,_) in zip(records,children):record['exit_code']=proc.poll()
            write(parent/'results/children.json',records)
            time.sleep(10)
        for record,(proc,log) in zip(records,children):
            record['exit_code']=proc.wait();log.close()
            result=Path(record['root'])/'results/worker_outcome.json'
            record['outcome']=load(result) if result.exists() else {'status':'missing_outcome'}
        write(parent/'results/children.json',records)
        outcome.update(status='children_terminal',children=records,
            scope='Each child disposition, acquisition count and independent review govern scientific qualification; exit0 alone is insufficient.')
        if any(r['exit_code']!=0 for r in records):
            limitation(parent,'child_failure','One or more independent children failed; peer evidence retained',
                'results/children.json; logs','Isolated UUIDs and separate supervised frozen numerical children',
                'Inspect first failing command and preserved outcome before bounded repair')
    except BaseException as error:
        outcome.update(status='failed_or_partial',error=repr(error))
        limitation(parent,'guarded_window_allocation',repr(error),'logs; results/children.json',
            'Fresh allocated-pair controls, per-case thermal monitoring, independent per-UUID source/full64/clock/coverage gates',
            'Retain partials; inspect actual scheduler and terminal processes before replacement job')
        raise
    finally:
        for proc,log in children:
            if proc.poll() is None:proc.terminate()
        for proc,log in children:
            if proc.poll() is None:
                try:proc.wait(timeout=60)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
            log.close()
        write(parent/'results/worker_outcome.json',outcome)
        write(parent/'STATUS.json',outcome)
        with (parent/'analysis/report.md').open('a') as stream:
            stream.write('\nActual disposition: '+outcome['status']+'. Inspect results/children.json for each exact scientific scope.\n')
        finish(parent,'H200 guarded windows: publish terminal child outcomes and unresolved work before sealing')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--preceding-job',required=True)
    main(parser.parse_args())
