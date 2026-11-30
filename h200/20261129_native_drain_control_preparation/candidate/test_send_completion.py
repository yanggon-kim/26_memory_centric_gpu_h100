from collections import deque
import threading
import time
from types import SimpleNamespace
import unittest
from native_send_completion import SendCompletion
import test_pinned_controls as pinned


class CompletionTests(unittest.TestCase):
    def native(self):return pinned.PinnedControlTests().instance()

    def test_partial_and_complete_sets_remain_unqualified_CPU_snapshots(self):
        native=self.native()
        def send(item):native.have_sent_tensor_id(item.tensor_id);return True
        native.send_sync=send;observer=SendCompletion(native,['r0#layer0','r1#layer0'])
        try:
            self.assertTrue(native.send_sync(SimpleNamespace(tensor_id='r0#layer0')))
            self.assertFalse(observer.snapshot()['mechanical_send_conditions_satisfied'])
            native.send_sync(SimpleNamespace(tensor_id='r1#layer0'))
            snap=observer.snapshot();self.assertTrue(snap['mechanical_send_conditions_satisfied'])
            for key in ('actual_GPU_validation','transfer_drain_qualified','performance_qualified','backend_source_verified'):self.assertFalse(snap[key])
            self.assertEqual(native.send_request_id_to_tensor_ids,{'r0':{'r0#layer0'},'r1':{'r1#layer0'}})
        finally:observer.close()

    def test_empty_queue_last_send_cannot_pass_or_detach_while_inflight(self):
        native=self.native();entered=threading.Event();release=threading.Event();errors=[]
        def send(item):
            if item.tensor_id=='STOP':raise pinned.StopFixture()
            entered.set()
            if not release.wait(2):raise RuntimeError('CPU fixture timeout')
            native.have_sent_tensor_id(item.tensor_id);return True
        native.send_sync=send;observer=SendCompletion(native,['r0#layer0'])
        native.send_queue.append(SimpleNamespace(tensor_id='r0#layer0'))
        def run():
            try:native.send_async()
            except pinned.StopFixture:pass
            except BaseException as error:errors.append(repr(error))
        thread=threading.Thread(target=run);thread.start()
        try:
            self.assertTrue(entered.wait(1));native.wait_for_sent()
            snap=observer.snapshot();self.assertEqual(snap['queued_tensor_ids'],[])
            self.assertEqual(snap['in_flight_send_calls'],1);self.assertFalse(snap['mechanical_send_conditions_satisfied'])
            with self.assertRaisesRegex(RuntimeError,'in-flight'):observer.close()
            release.set();deadline=time.monotonic()+2
            while not observer.snapshot()['mechanical_send_conditions_satisfied'] and time.monotonic()<deadline:time.sleep(.001)
            self.assertTrue(observer.snapshot()['mechanical_send_conditions_satisfied'])
        finally:
            release.set()
            if not observer.closed:observer.close()
            with native.send_queue_cv:native.send_queue.append(SimpleNamespace(tensor_id='STOP'));native.send_queue_cv.notify()
            thread.join(2)
        self.assertFalse(thread.is_alive());self.assertEqual(errors,[])

    def test_failure_unknown_and_duplicate_calls_remain_errors(self):
        for mode in ('false','unknown','duplicate'):
            with self.subTest(mode=mode):
                native=self.native()
                def send(item):native.have_sent_tensor_id(item.tensor_id);return mode!='false'
                native.send_sync=send;observer=SendCompletion(native,['r0#layer0'])
                try:
                    native.send_sync(SimpleNamespace(tensor_id='other#layer0' if mode=='unknown' else 'r0#layer0'))
                    if mode=='duplicate':native.send_sync(SimpleNamespace(tensor_id='r0#layer0'))
                    self.assertTrue(observer.snapshot()['errors']);self.assertFalse(observer.snapshot()['mechanical_send_conditions_satisfied'])
                finally:observer.close()

    def test_foreign_method_replacement_is_preserved(self):
        native=self.native();native.send_sync=lambda item:True
        observer=SendCompletion(native,['r0#layer0']);foreign=lambda identifier:None
        native.have_sent_tensor_id=foreign;observer.close()
        self.assertIs(native.have_sent_tensor_id,foreign)
        self.assertTrue(observer.snapshot()['errors'])

    def test_cached_call_after_detach_preserves_native_behavior_and_records_error(self):
        native=self.native();native.send_sync=lambda item:True
        observer=SendCompletion(native,['r0#layer0']);cached=native.send_sync;observer.close()
        self.assertIs(cached(SimpleNamespace(tensor_id='r0#layer0')),True)
        self.assertTrue(observer.snapshot()['errors']);self.assertFalse(observer.snapshot()['mechanical_send_conditions_satisfied'])


if __name__=='__main__':unittest.main(verbosity=2)
