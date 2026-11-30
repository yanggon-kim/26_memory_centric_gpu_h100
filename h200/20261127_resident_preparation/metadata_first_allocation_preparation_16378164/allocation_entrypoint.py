"""Future allocation: fresh intrusive certificate, metadata pilot, spare windows.

Unsubmitted. Requires terminal predecessor and promoted/frozen adapters. Every
GPU child remains supervised by the allocated-device source/ownership gates.
"""
import argparse
import datetime as dt
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

PREP=Path(__file__).resolve().parent
REPO=next(p for p in PREP.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from h200_priority_campaign import load,write,sha,publish,limitation
from h200_native_functional_campaign import role_environment
from h200_sealed_handoff import archive_and_handoff


def sealed(root):
    receipts=list((root/'results').glob('archive_transfer_*.json'))
    assert len(receipts)==1 and load(receipts[0])['status']=='archive_transfer_verified'


def load_reviewer(name,path):
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def main(args):
    def interrupted(signum,frame):raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    job=os.environ['SLURM_JOB_ID'];assert job.isdigit()
    parent=REPO/'h200'/f'{dt.datetime.now():%Y%m%d}_job{job}_metadata_first'
    for name in ('results','logs','analysis','environment'):(parent/name).mkdir(parents=True,exist_ok=False)
    (parent/'analysis/report.md').write_text('# Metadata-first paired allocation\n\nFresh same-source intrusive and metadata-only correctness precede performance work. Independent exact-window pilots use released devices only. No pilot establishes deployed goodput or clean bandwidth.\n')
    review_prep=PREP.parent/'native_metadata_execution_preparation_16378164'
    window_prep=PREP.parent/'exact_window_preparation_16378164'
    children=[];result=dict(status='preparing',job_id=job,performance_qualified=False)
    def run(label,command,env=None):
        write(parent/'results'/(label+'_command.json'),dict(command=list(map(str,command))))
        with (parent/'logs'/(label+'.log')).open('x') as log:
            subprocess.run(list(map(str,command)),env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    try:
        write(parent/'environment/controller_sources.json',
            {str(p.relative_to(REPO)):sha(p) for folder in (PREP,review_prep,window_prep)
             for p in folder.glob('*.py')})
        run('intrusive_core',[sys.executable,REPO/'scripts/h200_native_functional_campaign.py',
            '--context','16384','--reference-engine','eager','--finite-distinct-first',
            '--preceding-job',args.preceding_job])
        roots=list((REPO/'h200').glob('*_job'+job+'_native_functional_c16384_eagerref_finite_distinct'))
        assert len(roots)==1;core=roots[0];sealed(core)
        reviewer=load_reviewer('future_intrusive_external_review',review_prep/'review_capture.py')
        certificate=reviewer.review(core)
        certificate_path=parent/'results/intrusive_external_review.json';write(certificate_path,certificate)
        assert certificate['status']=='external_functional_review_passed'
        publish(parent,'H200 native pair: publish fresh external intrusive correctness certificate')
        roles={role:core/'finite/pair'/role for role in ('producer','consumer')}
        sessions={role:load(path/'session.json') for role,path in roles.items()}
        cutoff=min(dt.datetime.fromisoformat(s['launch_cutoff']).timestamp() for s in sessions.values())
        metadata=parent.with_name(parent.name+'_metadata_control')
        admitted=cutoff-time.time()>=1000
        write(parent/'results/metadata_budget.json',dict(admitted=admitted,available_s=cutoff-time.time(),required_s=1000))
        if admitted:
            try:
                session=sessions['producer'];frozen=Path(session['frozen_source_root'])/'scripts'
                run('metadata_control',[session['python'],frozen/'native_metadata_campaign.py',
                    '--core',core,'--certificate',certificate_path,'--root',metadata,'--repository',REPO])
                publish(metadata,'H200 metadata-only native: publish actual bounded correctness capture')
                archive_and_handoff(metadata);sealed(metadata)
                reviewer=load_reviewer('future_metadata_external_review',review_prep/'review_metadata_capture.py')
                reviewed=reviewer.review(metadata,core)
                write(parent/'results/metadata_external_review.json',reviewed)
                publish(parent,'H200 native metadata-only pair: publish independent correctness review')
            except Exception as error:
                write(parent/'results/metadata_failure.json',dict(error=repr(error),traceback=traceback.format_exc()))
                limitation(parent,'metadata_only_native_control',repr(error),'results/metadata_failure.json; logs/metadata_control.log',
                    'Fresh intrusive certificate and current metadata pilot with unchanged correctness/ownership gates',
                    'Retain failed pilot; inspect first actual failure before bounded repair. Continue eligible isolated fullGPUcontrols only on idle released devices.')
                # The synchronous controller has returned and stops its owned
                # actors in finally. Preserve its failure without reopening a
                # case already sealed before an external-review failure.
                if metadata.exists() and not list((metadata/'results').glob('archive_transfer_*.json')):
                    currents=[load(metadata/role/'results/current_process.json') for role in roles]
                    assert all(value['status']=='idle' for value in currents),'metadata role is not safely terminal'
                    publish(metadata,'H200 metadata-only native: preserve terminal failed pilot')
                    archive_and_handoff(metadata)
        # Always retain time for complete independent pilots and their publication.
        available=cutoff-time.time();admitted=available>=2100
        write(parent/'results/window_admission.json',dict(admitted=admitted,available_s=available,required_s=2100))
        if admitted:
            for role,context in (('producer',4096),('consumer',32704)):
                session,_,environment=role_environment(roles[role])
                root=parent.with_name(parent.name+'_windows_c'+str(context))
                command=[session['python'],'-u',window_prep/'capture_windows.py','--root',root,
                    '--session',roles[role]/'session.json','--context',str(context),'--mode','pilot']
                log=(parent/'logs'/('windows_'+role+'.log')).open('x')
                process=subprocess.Popen(list(map(str,command)),env=environment,stdout=log,stderr=subprocess.STDOUT,cwd=REPO)
                children.append((process,log,dict(role=role,context=context,root=str(root),pid=process.pid,exit_code=None)))
            while any(p.poll() is None for p,_,_ in children):
                for process,_,record in children:record['exit_code']=process.poll()
                write(parent/'results/children.json',[r for _,_,r in children]);time.sleep(10)
            for process,log,record in children:record['exit_code']=process.wait();log.close()
            write(parent/'results/children.json',[r for _,_,r in children])
        result.update(status='stages_terminal',scientific_acceptance='Per-case actual reviews and gates only')
    except BaseException as error:
        result.update(status='partial_or_failed',error=repr(error),traceback=traceback.format_exc())
        limitation(parent,'metadata_first_allocation',repr(error),'results/worker_outcome.json; logs',
            'Fresh same-allocation intrusive proof, strict references and separately reviewed metadata pilot',
            'Preserve all evidence, verify terminal scheduler and owned processes before repair/replacement')
        raise
    finally:
        for process,_,_ in children:
            if process.poll() is None:process.terminate()
        for process,log,_ in children:
            if process.poll() is None:
                try:process.wait(timeout=45)
                except subprocess.TimeoutExpired:process.kill();process.wait()
            log.close()
        write(parent/'results/worker_outcome.json',result)
        write(parent/'STATUS.json',result)
        with (parent/'analysis/report.md').open('a') as stream:stream.write('\nDisposition: '+result['status']+'\n')
        publish(parent,'H200 metadata-first allocation: preserve stage dispositions and reviews')
        archive_and_handoff(parent)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preceding-job',required=True)
    main(parser.parse_args())
