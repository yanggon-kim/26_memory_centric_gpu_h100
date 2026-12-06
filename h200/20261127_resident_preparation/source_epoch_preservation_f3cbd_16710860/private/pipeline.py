"""Sequential context cases owned by the allocated parent, never a detached srun."""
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
from h200_priority_campaign import load,write,publish,limitation
from publication import publish, journal


def contexts(kind):
    assert kind in ('competition','prefill_traffic')
    return (16384,) if kind=='competition' else (32704,)


def case_bound(kind,context):
    assert context in contexts(kind)
    return 3600 if kind=='competition' and context==4096 else 5400


def main(args):
    base=load(args.root/'session.json');rows=[]
    cutoff=dt.datetime.fromisoformat(base['launch_cutoff']).timestamp()
    outcome=dict(status='partial',performance_qualified=False)
    try:
        for context in contexts(args.kind):
            remaining=cutoff-time.time()
            if remaining<case_bound(args.kind,context)+120:
                outcome.update(status='partial_budget',next_context=context,remaining_s=remaining)
                limitation(args.root,'pipeline_budget','Complete next context comparison does not fit conservative protected bound',
                    'results/pipeline_outcome.json','Preserve completed contexts and full repetition counts',
                    'Fresh explicitly identified allocation for unfinished context; no crossUUID pooling')
                break
            root=args.root/('c'+str(context))
            for name in ('results','analysis','environment','logs','configs','runs','profiles'):
                (root/name).mkdir(parents=True,exist_ok=False)
            session=dict(base,workspace=base['workspace']+'_c'+str(context))
            Path(session['workspace']).mkdir(exist_ok=False)
            write(root/'session.json',session)
            for source in (args.root/'environment').glob('source_freeze_*.json'):
                shutil.copyfile(source,root/'environment'/source.name)
            (root/'analysis/report.md').write_text('# Owned '+args.kind+' context '+str(context)+'\n\n'
                'Fresh full64 strict references and unchanged clock/source/isolation gates. '
                'Contention: eager BF16, actual80/52SM, idle/memory100/arithmetic50 nominal50%duty, three NSYS pilots then3x3x10 clean trials; '
                'physical prefill: optimized whole/chunk256, three independent selected-condition-only app-range acquisitions per arm; distinct resident_prefill_selected_v1 history. '
                'Physical traffic, profiled duration, clean decoder step latency and end-to-end goodput remain separate. '
                'No scientific qualification is inferred from process completion.\n')
            env=os.environ.copy();env.pop('H200_SESSION_CONFIG',None)
            command=[sys.executable,HERE/'case.py','--root',root,'--kind',args.kind,'--context',str(context)]
            with (args.root/'logs'/('c'+str(context)+'.log')).open('x') as log:
                result=subprocess.run(list(map(str,command)),cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
            actual=load(root/'results/worker_outcome.json')
            row=dict(context=context,root=str(root),exit_code=result.returncode,outcome=actual,command=list(map(str,command)))
            rows.append(row)
            write(args.root/'results/contexts.json',rows)
            journal(args.root,'H200 owned pipeline: publish actual context disposition before expansion')
            passed=(actual['status']=='contention_clean_3x3x10_complete_pending_external_review' if args.kind=='competition'
                    else actual['status']=='prefill_physical_complete_pending_external_review')
            if result.returncode or not passed:
                outcome.update(status='stopped_after_failed_or_partial_context',next_context=context)
                break
        else:outcome['status']='all_contexts_captured_pending_external_review'
    finally:
        outcome.update(rows=rows,performance_qualified=False)
        write(args.root/'results/pipeline_outcome.json',outcome)
        write(args.root/'STATUS.json',outcome)
        publish(args.root,'H200 owned pipeline: final context outcomes; external review pending')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--kind',choices=('competition','prefill_traffic'),required=True)
    main(parser.parse_args())
