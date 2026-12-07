"""Owned fixed native diagnostic; no model or serving measurement is invoked."""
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

def run_phase(worker):
    controller=worker.script/'h200_producer_compute_clock_pilot.py'
    expected=Path(worker.settings['frozen_source_root'])/'scripts'
    assert worker.script.resolve()==expected.resolve()
    assert controller.resolve().is_relative_to(expected.resolve())
    spec=importlib.util.spec_from_file_location('owned_phase_controller',controller)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert hashlib.sha256(module.SOURCE_AT_IMPORT).digest()==hashlib.sha256(controller.read_bytes()).digest()
    phase_path=worker.script/'h200_producer_compute_phase.py'
    phase_spec=importlib.util.spec_from_file_location('h200_producer_compute_phase',phase_path)
    phase=importlib.util.module_from_spec(phase_spec);phase_spec.loader.exec_module(phase)
    assert hashlib.sha256(phase.SOURCE_AT_IMPORT).digest()==hashlib.sha256(phase_path.read_bytes()).digest()
    previous=sys.modules.get('h200_producer_compute_phase')
    sys.modules['h200_producer_compute_phase']=phase
    sys.path.insert(0,str(worker.script))
    try:return module.run(worker)
    finally:
        assert sys.path[0]==str(worker.script)
        sys.path.pop(0)
        if previous is None:sys.modules.pop('h200_producer_compute_phase',None)
        else:sys.modules['h200_producer_compute_phase']=previous

def main(args):
    worker=Worker(args.root,args.root/'session.json')
    from h200_resident_campaign import build_environment
    build_environment(worker)
    outcome=dict(status='preparing',performance_qualified=False,producer_timing_qualified=False)
    try:
        result=worker.execute('inventory',[worker.py,worker.script/'inventory.py',
            '--gpu-uuid',worker.uuid,'--check-cuda','--output',args.root/'environment/inventory.json'],timeout=180)
        assert result['status']=='complete'
        outcome=run_phase(worker)
    except BaseException as error:
        outcome.update(status='failed_or_partial',error=repr(error),traceback=traceback.format_exc())
        limitation(args.root,'native_clock_controller',repr(error),'results/worker_outcome.json; runs; logs',
            'Fixed supervised known-byte control and three balanced native processes; original model5%clock/full64 gates unchanged',
            'Retain all endpoints and failures; independently review before any distinct producer/model conditioning pilot')
        raise
    finally:
        write(args.root/'results/worker_outcome.json',outcome)
        write(args.root/'STATUS.json',outcome)
        publish(args.root,'H200 native producer-clock phase: actual bounded pilot disposition')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--kind',choices=('producer_clock','consumer_clock'),required=True)
    main(parser.parse_args())
