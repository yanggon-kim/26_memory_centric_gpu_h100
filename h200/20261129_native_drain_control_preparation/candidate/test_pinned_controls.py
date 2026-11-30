"""Execute exact pinned control methods with CPU stubs, never native CUDA/NCCL."""
import ast
from collections import deque
import hashlib
import logging
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest

SOURCE=Path(__file__).resolve().parents[1]/'inputs/p2p_nccl_engine.py'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='bcbb73c586bc82d51c84e89e6b0dca9dc2354fa7a48856c1ae3a9f7dc45fd17a'
original=next(node for node in ast.parse(SOURCE.read_text()).body if isinstance(node,ast.ClassDef) and node.name=='P2pNcclEngine')
names={'send_async','wait_for_sent','get_finished','have_sent_tensor_id','have_received_tensor_id'}
methods=[node for node in original.body if isinstance(node,ast.FunctionDef) and node.name in names]
assert len(methods)==len(names)
module=ast.Module(body=[ast.ClassDef(name='PinnedControls',bases=[],keywords=[],body=methods,decorator_list=[])],type_ignores=[])
namespace={'time':time,'logger':logging.getLogger('CPU_native_control_fixture')}
exec(compile(ast.fix_missing_locations(module),str(SOURCE),'exec'),namespace)
Controls=namespace['PinnedControls']


class StopFixture(Exception):pass


class PinnedControlTests(unittest.TestCase):
    def instance(self):
        native=Controls();native.rank=0;native.send_type='PUT_ASYNC';native.send_queue=deque();native.send_queue_cv=threading.Condition()
        native.recv_store={};native.recv_store_cv=threading.Condition();native.send_request_id_to_tensor_ids={};native.recv_request_id_to_tensor_ids={}
        native.pool=SimpleNamespace(free=lambda address:None)
        return native

    def test_actual_empty_queue_wait_returns_while_last_stub_send_is_inflight(self):
        native=self.instance();native.send_queue.append(SimpleNamespace(tensor_id='r0#layer0'))
        entered=threading.Event();release=threading.Event();finished=threading.Event()
        def stub_send(item):
            entered.set()
            if not release.wait(2):raise RuntimeError('CPU fixture release deadline')
            native.have_sent_tensor_id(item.tensor_id);finished.set();raise StopFixture()
        native.send_sync=stub_send;errors=[]
        def runner():
            try:native.send_async()
            except StopFixture:pass
            except BaseException as error:errors.append(repr(error))
        thread=threading.Thread(target=runner);thread.start()
        try:
            self.assertTrue(entered.wait(1));native.wait_for_sent()
            self.assertFalse(native.send_queue);self.assertFalse(finished.is_set())
            self.assertNotIn('r0',native.send_request_id_to_tensor_ids)
        finally:release.set();thread.join(2)
        self.assertFalse(thread.is_alive());self.assertEqual(errors,[])
        self.assertEqual(native.send_request_id_to_tensor_ids,{'r0':{'r0#layer0'}})

    def test_none_notifications_do_not_establish_send_completion_or_clear_producer_records(self):
        native=self.instance();native.have_sent_tensor_id('r0#layer0')
        self.assertEqual(native.get_finished({'r0'},['layer0','layer1']),(None,None))
        self.assertEqual(native.send_request_id_to_tensor_ids,{'r0':{'r0#layer0'}})
        self.assertNotIn('r0#layer1',native.send_request_id_to_tensor_ids['r0'])

    def test_real_cleanup_method_releases_each_received_host_pool_address(self):
        native=self.instance();freed=[];native.pool.free=freed.append
        for layer,address in [('layer0',4096),('layer1',8192)]:
            native.recv_store['r0#'+layer]=(address,'BF16',(2,2));native.have_received_tensor_id('r0#'+layer)
        self.assertEqual(native.get_finished({'r0'},['layer0','layer1']),(None,None))
        self.assertEqual(freed,[4096,8192]);self.assertEqual(native.recv_store,{})
        self.assertEqual(native.recv_request_id_to_tensor_ids,{})

    def test_unfinished_request_pool_state_is_preserved(self):
        native=self.instance();freed=[];native.pool.free=freed.append
        native.recv_store['pending#layer0']=(4096,'BF16',(2,2));native.have_received_tensor_id('pending#layer0')
        native.get_finished({'other'},['layer0'])
        self.assertEqual(freed,[]);self.assertIn('pending#layer0',native.recv_store)
        self.assertEqual(native.recv_request_id_to_tensor_ids,{'pending':{'pending#layer0'}})


if __name__=='__main__':unittest.main(verbosity=2)
