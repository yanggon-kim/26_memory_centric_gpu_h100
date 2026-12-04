"""CPU thread-context and failure-retention contracts; no CUDA qualification."""
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace as NS
import unittest
ROOT=Path(__file__).resolve().parent
REPO=next(p for p in ROOT.parents if (p/'.git').is_dir())
sys.path[:0]=[str(ROOT/'candidate'),str(REPO/'scripts')]
from competition_lifecycle import activate_worker
from competition_worker import Worker
from shoreline_competition_v3 import write_failed_trial

class ThreadBinding(unittest.TestCase):
    def fixture(self):
        state=threading.local(); events=[]
        class Device:
            def set_current(self,target=None):
                if target is None:
                    events.append('initialize');state.context='primary';return None
                if not hasattr(state,'context'):raise RuntimeError('empty calling-thread context stack')
                previous=state.context;state.context=target;events.append(target);return previous
        def get_stream():
            if not hasattr(state,'context'):raise RuntimeError('no calling-thread context')
            return getattr(state,'stream','default')
        torch=NS(cuda=NS(current_stream=get_stream,set_stream=lambda v:setattr(state,'stream',v)))
        return state,events,Device(),torch
    def test_fresh_real_worker_initializes_before_binding_and_joins(self):
        state,events,device,torch=self.fixture(); receipts=[]
        def binding():return activate_worker(device,'green',torch,'owned')
        def action():
            receipts.append((state.context,state.stream));return dict(gpu_active_ms=.1)
        worker=Worker(action,binding,1,max_lifetime_s=1,startup_timeout_s=1)
        worker.start();worker.stop()
        self.assertEqual(events[0],'initialize');self.assertEqual(events[-1],'primary')
        self.assertTrue(receipts);self.assertEqual(set(receipts),{('green','owned')})
        self.assertFalse(worker.thread.is_alive());self.assertEqual(worker.errors,[])
        self.assertFalse(hasattr(state,'context'))
    def test_idle_binding_also_initializes_and_restores(self):
        state,events,device,torch=self.fixture()
        worker=Worker(lambda:None,lambda:activate_worker(device,'green',torch,'owned'),0,max_lifetime_s=1,startup_timeout_s=1)
        worker.start();worker.stop();self.assertEqual(events,['initialize','green','primary'])
    def test_body_error_restores_both_and_is_retained(self):
        state,events,device,torch=self.fixture(); restoration=[]
        from contextlib import contextmanager
        @contextmanager
        def binding():
            try:
                with activate_worker(device,'green',torch,'owned'):yield
            finally:restoration.append((state.context,state.stream))
        def fail():raise RuntimeError('actual action failure')
        worker=Worker(fail,binding,1,max_lifetime_s=1,startup_timeout_s=1)
        with self.assertRaises(AssertionError):worker.start()
        with self.assertRaises(AssertionError):worker.stop()
        self.assertEqual(restoration,[('primary','default')]);self.assertIn('actual action failure',worker.errors[0])
    def test_initializer_failure_does_not_enter_body(self):
        state,events,device,torch=self.fixture(); called=[]
        device.set_current=lambda *args:(_ for _ in ()).throw(RuntimeError('initializer failed'))
        with self.assertRaisesRegex(RuntimeError,'initializer failed'):
            with activate_worker(device,'green',torch,'owned'):called.append(True)
        self.assertEqual(called,[])

class FailureRetention(unittest.TestCase):
    def test_missing_directory_created_and_full_failure_payload_retained(self):
        with tempfile.TemporaryDirectory() as name:
            output=Path(name)/'new_run';record=dict(error='primary context failure',worker_errors=['invalid context'],samples=[],primary_result=None,performance_qualified=False)
            path=write_failed_trial(output,'B1C4096_warmup0',record)
            self.assertEqual(json.loads(path.read_text()),record)
            self.assertFalse(list(path.parent.glob('*.tmp')))
            other=write_failed_trial(output,'B1C4096_warmup1',dict(record,error='second failure'))
            self.assertNotEqual(path,other);self.assertEqual(json.loads(path.read_text()),record)

if __name__=='__main__':unittest.main()
