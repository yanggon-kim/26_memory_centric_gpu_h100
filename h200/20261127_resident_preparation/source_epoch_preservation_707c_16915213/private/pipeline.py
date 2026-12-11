"""Independent compiler-origin or chunk4096 worker on one owned GPU."""
import argparse
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from h200_priority_campaign import Worker,write,limitation
from publication import publish


def main(root):
    worker=Worker(root,root/'session.json')
    from h200_resident_campaign import build_environment
    build_environment(worker)
    outcome=dict(status='partial',performance_qualified=False,serving_qualified=False)
    try:
        proc=worker.execute('inventory',[worker.py,worker.script/'inventory.py','--gpu-uuid',worker.uuid,
            '--check-cuda','--output',root/'environment/inventory.json'],timeout=180)
        assert proc['status']=='complete'
        if worker.settings['case_kind']=='compilerOrigin':
            from compiler_flow import capture
            outcome=capture(worker)
        else:
            assert worker.settings['case_kind']=='prefill16K4096' and worker.settings['prefill_context']==16384
            from budget_prefill_traffic import capture
            outcome=capture(worker,16384)
    except BaseException as error:
        outcome.update(status='failed_or_partial',error=repr(error))
        limitation(root,'compiler_or_chunk4096',repr(error),'results/worker_outcome.json; logs; runs',
            'Owned UUID, frozen source, unchanged full64dualHF, closed monitor and thermal gates; bounded cases; no unchanged retry',
            'Preserve all actual outputs/partial compiler exports/captures; inspect terminal source/process/archive evidence before a distinct repair')
        raise
    finally:
        write(root/'results/worker_outcome.json',outcome);write(root/'STATUS.json',outcome)
        publish(root,'H200 compiler-origin or chunk4096: actual bounded worker disposition')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    main(parser.parse_args().root)
