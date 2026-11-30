"""Fresh pair prerequisites, early full-output cohort, independent32K traffic."""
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
OLD=REPO/'h200/20261127_resident_preparation/longoutput2048_case_16374593'


def assignments(core,preferred):
    roles=[core/'model'/name for name in ('producer','consumer')]
    sessions=[load(role/'session.json') for role in roles]
    assert len({s['gpu_uuid'] for s in sessions})==2
    assert len({s['frozen_source_identity'] for s in sessions})==1
    index=next((i for i,s in enumerate(sessions) if s['gpu_uuid']==preferred),1)
    return roles[index],roles[1-index]


def main(args):
    job=os.environ['SLURM_JOB_ID'];assert job.isdigit()
    parent=REPO/'h200'/f'{dt.datetime.now():%Y%m%d}_job{job}_longoutput_first'
    for name in ('results','logs','analysis','environment'):(parent/name).mkdir(parents=True,exist_ok=False)
    (parent/'analysis/report.md').write_text('# Long-output-first allocation\n\nNew current-pair functional prerequisites precede independently supervised isolated-device work. No timing or serving qualification transfers from functional controls. Completed raw comparisons are published and sealed separately.\n')
    children=[];outcome={'status':'preparing','job_id':job,'scientific_complete':False}
    def interrupted(signum,frame):raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,interrupted)
    try:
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
        selected,spare=assignments(core,load(OLD/'session.json')['gpu_uuid'])
        tasks=[('longoutput2048',selected,'capture_longoutput.py',['--generated-tokens','2048','--retained-root',str(OLD)]),
            ('traffic32k',spare,'capture_traffic32k.py',[])]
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
        spare_followup_decided=False
        while any(proc.poll() is None for proc,_ in children):
            for record,(proc,_) in zip(records,children):record['exit_code']=proc.poll()
            if not spare_followup_decided and children[1][0].poll() is not None:
                spare_followup_decided=True
                source=Path(records[1]['root'])/'results/worker_outcome.json'
                traffic=load(source) if source.exists() else {}
                session,_,env=role_environment(spare)
                available=dt.datetime.fromisoformat(session['launch_cutoff']).timestamp()-time.time()
                admitted=records[1]['exit_code']==0 and traffic.get('complete_counter_acquisition_set') and available>=4200
                write(parent/'results/output4096_admission.json',dict(available_s=available,required_s=4200,
                    admitted=bool(admitted),scope='Separate full4096 reference pilot only; no timing cohort or reuse of2048 outputs.'))
                if admitted:
                    root=parent.with_name(parent.name+'_longoutput4096_reference')
                    command=[session['python'],'-u',PREP/'capture_longoutput.py','--root',root,
                        '--session',spare/'session.json','--generated-tokens','4096','--reference-only']
                    log=(parent/'logs/longoutput4096_reference.log').open('x')
                    proc=subprocess.Popen(list(map(str,command)),env=env,stdout=log,stderr=subprocess.STDOUT,cwd=REPO)
                    children.append((proc,log));records.append(dict(name='longoutput4096_reference',root=str(root),
                        pid=proc.pid,command=list(map(str,command)),gpu_uuid=session['gpu_uuid'],exit_code=None))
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
        limitation(parent,'longoutput_first_allocation',repr(error),'logs; results/children.json',
            'Fresh allocated-pair controls, current source, independent per-UUID workers and full-length reference gates',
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
        finish(parent,'H200 long-output-first: publish terminal child outcomes and unresolved work before sealing')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--preceding-job',required=True)
    main(parser.parse_args())
