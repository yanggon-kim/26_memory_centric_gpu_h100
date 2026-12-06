"""One bounded native phase case per owned board; no automatic model retry."""
import argparse
import datetime as dt
from pathlib import Path
import os
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from h200_priority_campaign import load,write,limitation
from publication import publish

def admission(session,now):
    remaining=dt.datetime.fromisoformat(session['launch_cutoff']).timestamp()-now
    assert remaining>=1380,'inventory180s plus whole native pilot1080s and120s margin do not fit'
    return remaining

def main(args):
    base=load(args.root/'session.json');outcome=dict(status='partial',performance_qualified=False,producer_timing_qualified=False)
    try:
        admission(base,time.time())
        root=args.root/'clock_phase'
        for name in ('results','analysis','environment','logs','configs','runs','profiles'):
            (root/name).mkdir(parents=True,exist_ok=False)
        session=dict(base,workspace=base['workspace']+'_clock_phase')
        Path(session['workspace']).mkdir(exist_ok=False)
        write(root/'session.json',session)
        for source in (args.root/'environment').glob('source_freeze_*.json'):
            shutil.copyfile(source,root/'environment'/source.name)
        (root/'analysis/report.md').write_text('# Native producer-clock mechanism diagnostic\n\n'
            'Fresh known-byte control followed by three independent balanced idle/memory/BF16-GEMM processes. '
            'Synthetic instrumented clock response only. Every endpoint, host gap, reason flag and failure retained. '
            'No full model, producer ratio, serving, physical bandwidth or primary energy qualification.\n')
        env=os.environ.copy();env.pop('H200_SESSION_CONFIG',None)
        command=[sys.executable,HERE/'case.py','--root',root,'--kind',args.kind]
        with (args.root/'logs/clock_phase.log').open('x') as log:
            result=subprocess.run(list(map(str,command)),cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        actual=load(root/'results/worker_outcome.json')
        outcome.update(status=('fixed_native_phase_pilot_captured_pending_independent_review'
            if result.returncode==0 and actual['status']=='fixed_native_phase_pilot_captured_pending_independent_review'
            else 'stopped_after_failed_or_partial_case'),case_root=str(root),exit_code=result.returncode,outcome=actual)
    except BaseException as error:
        outcome.update(status='failed_or_partial',error=repr(error))
        limitation(args.root,'native_clock_pipeline',repr(error),'results/pipeline_outcome.json',
            'No retry or model expansion; full bounded pilot required',
            'Inspect actual terminal partials and phase/source/thermal gates before a distinct repair')
        raise
    finally:
        write(args.root/'results/pipeline_outcome.json',outcome);write(args.root/'STATUS.json',outcome)
        publish(args.root,'H200 native phase pipeline: complete or partial actual disposition')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--kind',choices=('producer_clock','consumer_clock'),required=True)
    main(parser.parse_args())
