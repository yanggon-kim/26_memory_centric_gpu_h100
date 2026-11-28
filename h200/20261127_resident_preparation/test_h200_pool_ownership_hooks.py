"""CPU toy backend: hook behavior preservation, not actual connector proof."""
import threading
import unittest
from h200_pool_ownership_hooks import Hooks


class Pool:
    def __init__(self):self.values={};self.next=10;self.operations=[];self.fail_store=None;self.fail_free=None
    def store_tensor(self,tensor):
        self.operations.append(('store',tensor))
        if self.fail_store:raise self.fail_store
        address=self.next;self.next+=1;self.values[address]=tensor;return address
    def load_tensor(self,address,dtype=None,shape=None,device=None):
        self.operations.append(('load',address));return self.values[address]
    def free(self,address):
        self.operations.append(('free',address))
        if self.fail_free:raise self.fail_free
        del self.values[address]


class Native:
    def __init__(self):self.pool=Pool();self.addresses={};self.barrier=None
    def recv_tensor(self,tensor_id,remote_address=None):
        if self.barrier:self.barrier.wait(timeout=3)
        return self.pool.load_tensor(self.addresses[tensor_id])


class HookTests(unittest.TestCase):
    def test_return_identity_backend_calls_and_restoration_are_preserved(self):
        native=Native();original=native.recv_tensor;hooks=Hooks(native,['a']);payload=object()
        address=native.pool.store_tensor(payload);native.addresses['a#layer']=address
        self.assertIs(native.recv_tensor('a#layer'),payload);native.pool.free(address)
        self.assertEqual(native.pool.operations,[('store',payload),('load',address),('free',address)])
        out=hooks.snapshot();self.assertEqual([e['resolved_request_id'] for e in out['events']],['a']*3)
        self.assertFalse(out['observer_errors']);hooks.close();hooks.close()
        self.assertEqual(native.recv_tensor,original);self.assertFalse(hasattr(native,'_h200_pool_ownership_hooks'))
        self.assertFalse(out['observer_added_GPU_operations']);self.assertIsNone(out['backend_GPU_execution'])
        self.assertFalse(out['backend_source_verified'])

    def test_original_failures_are_reraised_by_identity_and_failed_store_is_unassigned(self):
        native=Native();hooks=Hooks(native,['a']);failure=RuntimeError('original store failure');native.pool.fail_store=failure
        try:
            with self.assertRaises(RuntimeError) as caught:native.pool.store_tensor(object())
            self.assertIs(caught.exception,failure)
            out=hooks.snapshot();self.assertEqual(out['API_records'][0]['status'],'failed')
            self.assertIsNone(out['events'][0]['generation']);self.assertFalse(out['generations'])
        finally:hooks.close()

    def test_parallel_receive_scopes_do_not_share_request_owner(self):
        native=Native();hooks=Hooks(native,['a','b']);native.barrier=threading.Barrier(2);errors=[];outputs={}
        for rid in ('a','b'):native.addresses[rid+'#layer']=native.pool.store_tensor(object())
        def receive(rid):
            try:outputs[rid]=native.recv_tensor(rid+'#layer')
            except BaseException as error:errors.append(error)
        threads=[threading.Thread(target=receive,args=(r,)) for r in ('a','b')]
        for t in threads:t.start()
        for t in threads:t.join(timeout=5)
        try:
            self.assertFalse(errors);self.assertTrue(all(not t.is_alive() for t in threads))
            out=hooks.snapshot();self.assertEqual([g['owner'] for g in out['generations']],['a','b'])
            self.assertFalse(out['observer_errors']);self.assertIs(outputs['a'],native.pool.values[native.addresses['a#layer']])
        finally:hooks.close()

    def test_unknown_owner_is_retained_unassigned_without_changing_backend_success(self):
        native=Native();hooks=Hooks(native,['a']);payload=object();address=native.pool.store_tensor(payload);native.addresses['unknown#layer']=address
        try:
            self.assertIs(native.recv_tensor('unknown#layer'),payload)
            out=hooks.snapshot();self.assertTrue(out['observer_errors'])
            self.assertTrue(all(e['resolved_request_id'] is None for e in out['events']))
        finally:hooks.close()

    def test_foreign_replacement_is_preserved_and_second_install_rejects(self):
        native=Native();hooks=Hooks(native,['a'])
        with self.assertRaises(AssertionError):Hooks(native,['a'])
        replacement=lambda *a,**k:None;native.recv_tensor=replacement;hooks.close()
        self.assertIs(native.recv_tensor,replacement);self.assertTrue(hooks.snapshot()['observer_errors'])

    def test_failed_free_preserves_original_exception_and_live_generation(self):
        native=Native();hooks=Hooks(native,['a']);address=native.pool.store_tensor(object());failure=KeyError('original free failure');native.pool.fail_free=failure
        try:
            with self.assertRaises(KeyError) as caught:native.pool.free(address)
            self.assertIs(caught.exception,failure);out=hooks.snapshot();self.assertEqual(out['live_generation_count'],1)
            self.assertFalse(out['generations'][0]['free_complete'])
        finally:hooks.close()

    def test_metadata_failure_does_not_change_backend_return(self):
        native=Native();native.pool.store_tensor=lambda tensor:None;hooks=Hooks(native,['a'])
        try:
            self.assertIsNone(native.pool.store_tensor(object()))
            self.assertTrue(hooks.snapshot()['observer_errors'])
        finally:hooks.close()

    def test_busy_close_rejects_without_detaching_and_running_record_is_retained(self):
        native=Native();started=threading.Event();release=threading.Event();payload=object()
        def receive(tensor_id,remote_address=None):
            started.set();assert release.wait(timeout=3);return payload
        native.recv_tensor=receive;hooks=Hooks(native,['a']);outputs=[]
        thread=threading.Thread(target=lambda:outputs.append(native.recv_tensor('a#layer')));thread.start()
        try:
            self.assertTrue(started.wait(timeout=3));out=hooks.snapshot()
            self.assertEqual(out['API_records'][0]['status'],'running')
            self.assertIsNone(out['API_records'][0]['host_end_unix_ns'])
            with self.assertRaisesRegex(RuntimeError,'API calls remain active'):hooks.close()
            self.assertFalse(hooks.closed)
        finally:release.set();thread.join(timeout=5);hooks.close()
        self.assertEqual(outputs,[payload]);self.assertEqual(hooks.snapshot()['in_flight_API_calls'],0)


if __name__=='__main__':unittest.main()
