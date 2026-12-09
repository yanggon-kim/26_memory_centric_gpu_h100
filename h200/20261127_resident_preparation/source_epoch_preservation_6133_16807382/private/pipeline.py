"""One finite owned case per board; parent owns all publication and archives."""
import argparse
import datetime as dt
import os
from pathlib import Path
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
    assert remaining>=1860, 'bounded fresh model/reference/pilot stages do not fit'
    return remaining


def main(args):
    base=load(args.root/'session.json');outcome=dict(status='partial',performance_qualified=False,serving_qualified=False)
    try:
        admission(base,time.time())
        suffix='model_phase' if args.kind=='model_clock' else 'c16384_chunk1024'
        root=args.root/suffix
        for name in ('results','analysis','environment','logs','configs','runs','profiles'):
            (root/name).mkdir(parents=True,exist_ok=False)
        session=dict(base,workspace=base['workspace']+'_'+suffix)
        Path(session['workspace']).mkdir(exist_ok=False);write(root/'session.json',session)
        for source in (args.root/'environment').glob('source_freeze_*.json'):
            shutil.copyfile(source,root/'environment'/source.name)
        (root/'analysis/report.md').write_text('# '+args.kind+'\n\n'
            'Distinct frozen-source owned-GPU cohort. See admission and actual case evidence. '
            'NCU startup waits for the model worker numerical-group release. Startup stage/stack diagnostics are instrumented, not clean timing. No qualification follows from process success. Model clock pilot is instrumented and stock-only; '
            'physical prefill compares whole and1024-token chunks at16K, with no clean latency/BW/energy inference.\n')
        env=os.environ.copy();env.pop('H200_SESSION_CONFIG',None)
        with (args.root/'logs'/('case_'+args.kind+'.log')).open('x') as log:
            result=subprocess.run(list(map(str,[sys.executable,HERE/'case.py','--root',root,'--kind',args.kind])),
                cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        actual=load(root/'results/worker_outcome.json')
        outcome.update(status=actual['status'] if result.returncode==0 else 'stopped_after_failed_or_partial_case',
            case_root=str(root),exit_code=result.returncode,outcome=actual)
        assert result.returncode==0, 'owned case failed; preserve actual partials'
    except BaseException as error:
        outcome.update(status='failed_or_partial',error=repr(error))
        limitation(args.root,args.kind+'_pipeline',repr(error),'results/pipeline_outcome.json',
            'Finite owned child, fresh correctness/source/thermal/deadline gates, no automatic expansion',
            'Inspect terminal partials and stop writers before strict archive and independent review')
        raise
    finally:
        write(args.root/'results/pipeline_outcome.json',outcome);write(args.root/'STATUS.json',outcome)
        publish(args.root,'H200 '+args.kind+' pipeline: final bounded disposition')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--kind',choices=('model_clock','prefill_budget'),required=True);main(p.parse_args())
