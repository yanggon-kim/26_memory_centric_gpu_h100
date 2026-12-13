"""CPU helper contracts, not CUDA placement or decoder qualification."""
from contextlib import nullcontext
import threading
import time
from types import SimpleNamespace as NS
import unittest
from competition_partition import requested_split
from competition_lifecycle import activate,measured_trial,enclosure_overlap
from competition_worker import Worker


class Partition(unittest.TestCase):
    def test_original_and_boundary_requested_counts(self):
        self.assertEqual(requested_split(132,16,8),104)
        self.assertEqual(requested_split(132,16,8,80),80)
        self.assertEqual(requested_split(132,16,8,112),112)
    def test_invalid_or_no_remainder_refused(self):
        for count in (True,80.,0,7,79,120,128,132,144):
            with self.subTest(count=count):
                with self.assertRaises(AssertionError):requested_split(132,16,8,count)


class Binding(unittest.TestCase):
    def run_case(self,error=False,setter_error=False):
        state=dict(context='primary',stream='original')
        class Device:
            def set_current(self,target):old=state['context'];state['context']=target;return old
        def stream_set(target):
            if setter_error and target=='owned':raise RuntimeError('fixture stream bind failure')
            state['stream']=target
        torch=NS(cuda=NS(current_stream=lambda:state['stream'],set_stream=stream_set))
        try:
            with activate(Device(),'green',torch,'owned'):
                self.assertEqual(state,dict(context='green',stream='owned'))
                if error:raise RuntimeError('fixture body failure')
        finally:self.assertEqual(state,dict(context='primary',stream='original'))
    def test_context_and_stream_restore(self):self.run_case()
    def test_body_and_stream_failures_restore_previous_bindings(self):
        with self.assertRaises(RuntimeError):self.run_case(error=True)
        with self.assertRaises(RuntimeError):self.run_case(setter_error=True)


class Lifecycle(unittest.TestCase):
    def fixture(self,with_upstream=True):
        events=[];engine=NS()
        if with_upstream:
            def upstream():events.append('upstream');return dict(protocol='original_receipt')
            engine._h200_predecode_condition=upstream
        class Runner:
            expired=False;ready_unix_ns=10;stop_requested_unix_ns=None
            def start(self):events.append('worker_ready')
            def stop(self):events.append('worker_stop');self.stop_requested_unix_ns=30
        return engine,Runner(),events
    def original(self,events):
        def call(engine):
            events.append('prefill_barrier');upstream=engine._h200_predecode_condition()
            events.extend(['timed_start','timed_end'])
            return dict(wall_start_unix_ns=20,wall_end_unix_ns=25,post_prefill_conditioning=upstream)
        return call
    def test_start_and_drain_excluded_and_upstream_receipt_unchanged(self):
        engine,runner,events=self.fixture();old=engine._h200_predecode_condition
        result=measured_trial(self.original(events),runner,engine)
        self.assertEqual(events,['prefill_barrier','upstream','worker_ready','timed_start','timed_end','worker_stop'])
        self.assertIs(engine._h200_predecode_condition,old)
        self.assertEqual(result['post_prefill_conditioning'],dict(protocol='original_receipt'))
        self.assertFalse(result['competition_lifecycle']['startup_inside_primary_window'])
        self.assertFalse(result['competition_lifecycle']['drain_inside_primary_window'])
    def test_absent_upstream_restored_to_absent(self):
        engine,runner,events=self.fixture(False);measured_trial(self.original(events),runner,engine)
        self.assertFalse(hasattr(engine,'_h200_predecode_condition'))
    def test_original_failure_stops_worker_and_restores_hook(self):
        engine,runner,events=self.fixture();old=engine._h200_predecode_condition
        def failed(engine):engine._h200_predecode_condition();raise RuntimeError('fixture primary failure')
        with self.assertRaises(RuntimeError):measured_trial(failed,runner,engine)
        self.assertEqual(events,['upstream','worker_ready','worker_stop']);self.assertIs(engine._h200_predecode_condition,old)
    def test_stop_failure_still_restores_hook(self):
        engine,runner,events=self.fixture();old=engine._h200_predecode_condition
        runner.stop=lambda:(_ for _ in ()).throw(RuntimeError('fixture worker stop failure'))
        with self.assertRaises(RuntimeError):measured_trial(self.original(events),runner,engine)
        self.assertIs(engine._h200_predecode_condition,old)
    def test_missing_hook_or_expired_overlap_refuses_complete_result(self):
        engine,runner,events=self.fixture()
        with self.assertRaises(AssertionError):measured_trial(lambda e:dict(wall_start_unix_ns=20,wall_end_unix_ns=25),runner,engine)
        engine,runner,events=self.fixture();runner.expired=True
        with self.assertRaises(AssertionError):measured_trial(self.original(events),runner,engine)


class Enclosures(unittest.TestCase):
    def test_endpoint_touch_is_not_positive_intersection(self):
        rows=[dict(start_unix_ns=a,end_unix_ns=b) for a,b in [(0,10),(20,30)]]
        self.assertEqual(enclosure_overlap(rows,10,20),0)
    def test_partial_enclosures_are_necessary_only_and_retained(self):
        rows=[dict(start_unix_ns=a,end_unix_ns=b) for a,b in [(0,15),(15,25),(11,19)]]
        self.assertEqual(enclosure_overlap(rows,10,20),3)
        with self.assertRaises(AssertionError):enclosure_overlap(rows,20,10)


class OwnedWorker(unittest.TestCase):
    def test_idle_worker_is_owned_and_joined(self):
        worker=Worker(lambda:None,nullcontext,0,max_lifetime_s=1,startup_timeout_s=1)
        worker.start();worker.stop();self.assertFalse(worker.thread.is_alive());self.assertFalse(worker.expired)
    def test_nonidle_requires_actual_action_before_ready(self):
        def action():time.sleep(.001);return dict(gpu_active_ms=1.)
        worker=Worker(action,nullcontext,.5,max_lifetime_s=1,startup_timeout_s=1)
        worker.start();self.assertTrue(worker.samples);worker.stop();self.assertFalse(worker.thread.is_alive())
    def test_action_failure_is_retained_and_not_restarted(self):
        def bad():raise RuntimeError('fixture action failure')
        worker=Worker(bad,nullcontext,1,max_lifetime_s=1,startup_timeout_s=1)
        with self.assertRaises(AssertionError):worker.start()
        with self.assertRaises(AssertionError):worker.stop()
        self.assertTrue(worker.errors);self.assertFalse(worker.thread.is_alive())
        with self.assertRaises(AssertionError):worker.start()
    def test_idle_lifetime_expires_without_unbounded_thread(self):
        worker=Worker(lambda:None,nullcontext,0,max_lifetime_s=.02,startup_timeout_s=1)
        worker.start();worker.thread.join(timeout=1);self.assertFalse(worker.thread.is_alive());self.assertTrue(worker.expired);worker.stop()


if __name__=='__main__':unittest.main()
