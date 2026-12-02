"""One owned GPU: pilot, actual coverage, then complete intrusion comparison."""
import argparse
import datetime as dt
from pathlib import Path
import signal
import subprocess
import sys
import time
from common import REPO,finish
from h200_priority_campaign import load,write,sha,limitation
from window_budget import case_bound

PREP=Path(__file__).resolve().parent


def main(args):
    def interrupted(signum,frame):raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,interrupted)
    root=args.root.resolve();session=load(args.session)
    for name in ('results','logs','analysis','environment'):(root/name).mkdir(parents=True,exist_ok=False)
    (root/'analysis/report.md').write_text('# Guarded exact-window pipeline\n\nEach case preserves original clocks/source/outputs and adds continuous positive thermal admission. Full3x10comparison requires sealed same-job pilot and actual three-route coverage. Counter traffic and primary energy remain separate.\n')
    write(root/'environment/controller_sources.json',{p.name:sha(p) for p in PREP.glob('*.py')})
    cutoff=dt.datetime.fromisoformat(session['launch_cutoff']).timestamp()
    result=dict(status='starting',context=args.context,stages=[],comparison_qualified=False)
    def stage(name,script,minimum,extra=()):
        available=cutoff-time.time();admitted=available>=minimum
        write(root/'results'/(name+'_admission.json'),dict(available_s=available,required_s=minimum,admitted=admitted))
        if not admitted:return None
        target=root.with_name(root.name+'_'+name)
        command=[session['python'],'-u',PREP/script,'--root',target,'--session',args.session,'--context',str(args.context),*extra]
        record=dict(name=name,root=str(target),command=list(map(str,command)))
        write(root/'results/current_stage.json',record)
        with (root/'logs'/(name+'.log')).open('x') as log:
            child=subprocess.Popen(list(map(str,command)),stdout=log,stderr=subprocess.STDOUT,cwd=REPO)
            try:child.wait()
            finally:
                if child.poll() is None:
                    child.terminate()
                    # Wait on this same child, including its publisher, before sealing logs.
                    child.wait()
        record['exit_code']=child.returncode;result['stages'].append(record)
        write(root/'results/stages.json',result['stages'])
        outcome=load(target/'results/worker_outcome.json')
        assert child.returncode==0 and outcome['thermal_qualification']['passed'],name+'failed; preserve original failure'
        receipts=list((target/'results').glob('archive_transfer_*.json'));assert len(receipts)==1
        assert load(receipts[0])['status']=='archive_transfer_verified'
        return target,outcome
    try:
        pilot=stage('pilot','capture_windows.py',2100,('--mode','pilot'))
        if pilot is None:result['status']='pilot_budget_deferred';return
        assert pilot[1]['status']=='pilot_captured_source_output_clocks_passed'
        coverage=stage('coverage','capture_coverage.py',2700,('--pilot-root',pilot[0]))
        if coverage is None:result['status']='coverage_budget_deferred';return
        assert coverage[1]['status']=='three_window_event_stream_coverage_verified'
        bounds=[case_bound(row['producer_elapsed_s'],load(row['run']))['estimated_process_s'] for row in pilot[1]['pilot_rows']]
        required=max(3600,3*sum(bounds)+180)
        compared=stage('comparison','capture_windows.py',required,
            ('--mode','comparison','--pilot-root',pilot[0],'--coverage-review',coverage[0]/'results/event_stream_coverage.json'))
        if compared is None:result['status']='comparison_budget_deferred';return
        result.update(status=compared[1]['status'],comparison_qualified=compared[1].get('candidate_intrusion_gate_passed',False),
            scope='Exact-window intrusion only; no automatic physicalBW or energy promotion.')
    except BaseException as error:
        result.update(status='failed_or_partial',error=repr(error))
        limitation(root,'guarded_window_pipeline',repr(error),'results/stages.json; per-stage logs and sealed outcomes',
            'One separately identified healthy-allocation attempt, positive thermal guard, unchanged pilot/coverage/3x10/clock/source/output gates',
            'Preserve first failure; no unchanged favourable-clock retry. Investigate actual evidence before a versioned repair; continue eligible independent cases.')
        raise
    finally:
        write(root/'results/worker_outcome.json',result)
        with (root/'analysis/report.md').open('a') as stream:stream.write('\nDisposition: '+result['status']+'\n')
        finish(root,'H200 guarded windows: publish complete/partial pipeline disposition')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--context',type=int,choices=(4096,32704),required=True)
    main(parser.parse_args())
