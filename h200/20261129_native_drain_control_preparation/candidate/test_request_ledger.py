import ast
import hashlib
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from native_request_ledger import RequestLedger


def record(identifier,tensor,payload):
    row=dict(tensor_id=identifier,shape=[1,2,16,8,128],fixture_value=tensor.value)
    if payload:row['sha256']=hashlib.sha256(tensor.value.encode()).hexdigest()
    return row


class Native:
    def __init__(self,barrier=None):self.barrier=barrier;self.callbacks=[];self.sent=[]
    def send_tensor(self,identifier,tensor,remote=None):self.sent.append(identifier);return True
    def recv_tensor(self,identifier,remote=None):
        if self.barrier:self.barrier.wait(1)
        self.have_received_tensor_id(identifier)
        return SimpleNamespace(value=identifier.split('#')[0])
    def have_received_tensor_id(self,identifier):self.callbacks.append(identifier)


class Connector:
    def __init__(self,native,producer=False):self.p2p_nccl_engine=native;self.is_producer=producer;self.metadata=None
    def _get_connector_metadata(self):return self.metadata
    def start_load_kv(self,context,**kwargs):return 'native_return'


class Cache:
    shape=[20,2,16,8,128]
    def __init__(self,bad=False):self.bad=bad
    def __getitem__(self,key):return SimpleNamespace(value='a' if key[0][0]==0 else ('wrong' if self.bad else 'b'))


class LedgerTests(unittest.TestCase):
    def test_concurrent_callbacks_and_receives_stay_with_their_request(self):
        native=Native(threading.Barrier(2));connector=Connector(native);ledger=RequestLedger(connector,{'a':False,'b':False},record);errors=[]
        def receive(rid):
            try:self.assertEqual(native.recv_tensor(rid+'#layer0').value,rid)
            except BaseException as error:errors.append(repr(error))
        threads=[threading.Thread(target=receive,args=(rid,)) for rid in ('a','b')]
        try:
            for thread in threads:thread.start()
            for thread in threads:thread.join(2)
            self.assertTrue(all(not thread.is_alive() for thread in threads));self.assertEqual(errors,[])
            snapshot=ledger.snapshot();self.assertEqual(snapshot['observer_errors'],[])
            for rid in ('a','b'):
                row=snapshot['requests'][rid];self.assertEqual(row['received'][0]['fixture_value'],rid)
                self.assertEqual(row['native_receive_completions'],[rid+'#layer0'])
            self.assertFalse(snapshot['actual_GPU_validation']);self.assertFalse(snapshot['payload_correctness_qualified'])
        finally:ledger.close()

    def test_payload_injection_routes_each_request_to_its_own_cache_blocks(self):
        native=Native();connector=Connector(native);ledger=RequestLedger(connector,{'a':True,'b':True},record)
        connector.metadata=SimpleNamespace(requests=[SimpleNamespace(request_id='b',block_ids=[1]),SimpleNamespace(request_id='a',block_ids=[0])])
        context=SimpleNamespace(attn_metadata=object(),no_compile_layers={'layer0':SimpleNamespace(kv_cache=Cache())})
        try:
            for rid in ('a','b'):native.recv_tensor(rid+'#layer0')
            self.assertEqual(connector.start_load_kv(context),'native_return')
            for rid,row in ledger.snapshot()['requests'].items():
                self.assertEqual(row['injected'][0]['fixture_value'],rid)
                self.assertEqual(row['injected'][0]['sha256'],row['received'][0]['sha256'])
        finally:ledger.close()

    def test_wrong_injected_payload_is_preserved_before_failure(self):
        native=Native();connector=Connector(native);ledger=RequestLedger(connector,{'b':True},record)
        connector.metadata=SimpleNamespace(requests=[SimpleNamespace(request_id='b',block_ids=[1])])
        context=SimpleNamespace(attn_metadata=object(),no_compile_layers={'layer0':SimpleNamespace(kv_cache=Cache(bad=True))})
        try:
            native.recv_tensor('b#layer0')
            with self.assertRaisesRegex(AssertionError,'received/injected mismatch'):connector.start_load_kv(context)
            snapshot=ledger.snapshot();self.assertEqual(snapshot['requests']['b']['injected'][0]['fixture_value'],'wrong')
            self.assertEqual(snapshot['unassigned_API_calls'][-1]['status'],'failed')
        finally:ledger.close()

    def test_metadata_only_load_never_requires_private_metadata_and_unknown_ids_are_retained(self):
        native=Native();connector=Connector(native);connector._get_connector_metadata=lambda:(_ for _ in ()).throw(RuntimeError('must not query metadata'))
        ledger=RequestLedger(connector,{'a':False},record)
        try:
            self.assertEqual(connector.start_load_kv(SimpleNamespace()),'native_return')
            self.assertTrue(native.send_tensor('foreign#layer0',SimpleNamespace(value='foreign')))
            snapshot=ledger.snapshot();self.assertTrue(snapshot['observer_errors']);self.assertEqual(native.sent,['foreign#layer0'])
            self.assertTrue(any(row['tensor_id']=='foreign#layer0' for row in snapshot['unassigned_API_calls']))
        finally:ledger.close()

    def test_actual_pinned_no_attention_branch_never_queries_metadata_in_payload_mode(self):
        source=Path(__file__).resolve().parents[1]/'inputs/p2p_nccl_connector.py'
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),'13e2e1b5baa8cd503c68a0729fe50124ee36d41320b63c94335bd7d0e04266a9')
        original=next(node for node in ast.parse(source.read_text()).body if isinstance(node,ast.ClassDef) and node.name=='P2pNcclConnector')
        method=next(node for node in original.body if isinstance(node,ast.FunctionDef) and node.name=='start_load_kv')
        module=ast.Module(body=[ast.ClassDef(name='Pinned',bases=[],keywords=[],body=[method],decorator_list=[])],type_ignores=[])
        namespace={'Any':object};exec(compile(ast.fix_missing_locations(module),str(source),'exec'),namespace)
        connector=namespace['Pinned']();connector.is_producer=False;connector.p2p_nccl_engine=Native()
        connector._get_connector_metadata=lambda:(_ for _ in ()).throw(RuntimeError('native early return must not query metadata'))
        context=SimpleNamespace(attn_metadata=None)
        self.assertIsNone(connector.start_load_kv(context))
        ledger=RequestLedger(connector,{'a':True},record)
        try:
            self.assertIsNone(connector.start_load_kv(context))
            self.assertEqual(ledger.snapshot()['observer_errors'],[])
            self.assertEqual(ledger.snapshot()['requests']['a']['injected'],[])
        finally:ledger.close()


if __name__=='__main__':unittest.main(verbosity=2)
