"""Owned stock model clock prerequisite or independent16Kphysical-prefill case."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys
import traceback

REPO=next(p for p in Path(__file__).resolve().parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from h200_priority_campaign import Worker,write,limitation
from publication import publish


def run_model(worker):
    path=worker.script/'model_clock_case.py'
    assert path.parent.resolve()==(Path(worker.settings['frozen_source_root'])/'scripts').resolve()
    spec=importlib.util.spec_from_file_location('owned_model_clock_case',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert hashlib.sha256(module.SOURCE_AT_IMPORT).digest()==hashlib.sha256(path.read_bytes()).digest()
    sys.path.insert(0,str(worker.script))
    try:return module.run(worker)
    finally:sys.path.pop(0)


def main(args):
    worker=Worker(args.root,args.root/'session.json')
    from h200_resident_campaign import build_environment
    build_environment(worker)
    outcome=dict(status='preparing',performance_qualified=False,serving_qualified=False)
    try:
        if args.kind=='model_clock':outcome=run_model(worker)
        else:
            proc=worker.execute('inventory',[worker.py,worker.script/'inventory.py',
                '--gpu-uuid',worker.uuid,'--check-cuda','--output',args.root/'environment/inventory.json'],timeout=180)
            assert proc['status']=='complete'
            from budget_prefill_traffic import capture
            outcome=capture(worker,16384)
    except BaseException as error:
        outcome.update(status='failed_or_partial',error=repr(error),traceback=traceback.format_exc())
        limitation(args.root,args.kind+'_controller',repr(error),'results/worker_outcome.json; logs; runs',
            'Bounded owned UUID and frozen source, fresh full64 dual-HF prerequisites, no automatic retry',
            'Preserve every failure/partial, verify terminal accounting and immutable archives, then independently review before a distinct successor')
        raise
    finally:
        write(args.root/'results/worker_outcome.json',outcome);write(args.root/'STATUS.json',outcome)
        if args.kind=='model_clock':
            from startup_barrier import release_model
            release_model(worker,outcome)
        publish(args.root,'H200 independent '+args.kind+': actual bounded disposition')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--kind',choices=('model_clock','prefill_budget'),required=True);main(p.parse_args())
