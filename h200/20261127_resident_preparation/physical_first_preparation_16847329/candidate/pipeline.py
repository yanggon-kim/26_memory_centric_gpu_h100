"""One owned UUID, fresh strict references, six independent physical arms."""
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
        from budget_prefill_traffic import capture
        outcome=capture(worker,worker.settings['prefill_context'])
    except BaseException as error:
        outcome.update(status='failed_or_partial',error=repr(error))
        limitation(root,'physical_first_prefill',repr(error),'results/worker_outcome.json; logs',
            'Fresh full64dualHF, exact source/UUID, node-local closed monitor and own stopped-group barrier; no automatic retry',
            'Retain every completed arm and terminal accounting; qualify only complete three-pair same-device cohorts')
        raise
    finally:
        write(root/'results/worker_outcome.json',outcome);write(root/'STATUS.json',outcome)
        publish(root,'H200 physical-first: publish actual complete or partial traffic cohort')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);main(p.parse_args().root)
