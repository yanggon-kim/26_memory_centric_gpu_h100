import copy
from types import SimpleNamespace
import unittest
import test_pinned_controls as pinned
from native_role_finish import finish
from test_native_offered_loop import Clock


class FinishTests(unittest.TestCase):
    def setup_case(self,complete=True):
        clock=Clock();requests=[dict(id=rid,offered_s=0.) for rid in ('a','b')];layers=['layer0','layer1']
        native=pinned.PinnedControlTests().instance();native.pool.max_block_size=32*1024**3;native.pool.allocated_blocks={}
        native.send_request_id_to_tensor_ids={'previous':{'previous#layer0'}}
        rows={rid:dict(sent=[{'tensor_id':rid+'#'+layer} for layer in layers],received=[{'tensor_id':rid+'#'+layer} for layer in layers],native_receive_completions=[rid+'#'+layer for layer in layers]) for rid in ('a','b')}
        ledger=SimpleNamespace(snapshot=lambda:dict(observer_errors=[],requests=copy.deepcopy(rows),in_flight_API_calls=0))
        completions={rid:dict(request_id=rid,output_ids=list(range(64))) for rid in ('a','b')}
        channel=SimpleNamespace(completion=lambda rid:completions.get(rid) if complete else None)
        return clock,requests,layers,native,ledger,completions,channel

    def test_consumer_post_client_cleanup_uses_actual_pinned_method(self):
        clock,requests,layers,native,ledger,completions,channel=self.setup_case();freed=[]
        def free(address):freed.append(address);native.pool.allocated_blocks.pop(address)
        native.pool.free=free
        for index,rid in enumerate(('a','b')):
            for layer_index,layer in enumerate(layers):
                address=(index*2+layer_index+1)*4096;native.pool.allocated_blocks[address]=SimpleNamespace(size=4096)
                native.recv_store[rid+'#'+layer]=(address,'BF16',(2,2));native.have_received_tensor_id(rid+'#'+layer)
        result=finish('consumer',native,requests,[7],list(range(64)),layers,channel,ledger,1_000_000_000,1.,lambda state:None,clock=clock)
        self.assertEqual(len(freed),4);self.assertEqual(result['native_buffers']['allocated_host_tensor_blocks'],0)
        self.assertEqual(result['native_buffers']['configured_pinned_host_pool_bytes'],32*1024**3)
        self.assertEqual(result['native_buffers']['retained_send_completion_requests'],1)
        self.assertFalse(result['actual_GPU_validation']);self.assertFalse(result['transfer_drain_qualified'])

    def test_wrong_consumer_ack_is_retained_and_does_not_free_buffers(self):
        clock,requests,layers,native,ledger,completions,channel=self.setup_case();saved=[]
        completions['a']['output_ids']=[999];native.pool.allocated_blocks[4096]=SimpleNamespace(size=4096)
        with self.assertRaisesRegex(AssertionError,'mismatch retained'):
            finish('consumer',native,requests,[7],list(range(64)),layers,channel,ledger,1_000_000_000,1.,lambda value:saved.append(copy.deepcopy(value)),clock=clock)
        self.assertEqual(saved[-1]['consumer_completions']['a']['output_ids'],[999]);self.assertIsNone(saved[-1]['cleanup'])
        self.assertIn(4096,native.pool.allocated_blocks);self.assertEqual(saved[-1]['offered_count'],2)

    def test_producer_keeps_original_deadline_and_all_offered_ids_when_send_never_completes(self):
        clock,requests,layers,native,ledger,completions,channel=self.setup_case();saved=[]
        sender=SimpleNamespace(snapshot=lambda:dict(expected_tensor_ids=[rid+'#'+layer for rid in ('a','b') for layer in layers],errors=[],mechanical_send_conditions_satisfied=False))
        with self.assertRaisesRegex(AssertionError,'original offered-trace deadline'):
            finish('producer',native,requests,[7],list(range(64)),layers,channel,ledger,1_000_000_000,.003,lambda value:saved.append(copy.deepcopy(value)),send_observer=sender,clock=clock)
        self.assertEqual(saved[-1]['offered_count'],2);self.assertEqual(set(saved[-1]['consumer_completions']),{'a','b'})
        self.assertEqual(saved[-1]['status'],'post_client_partial_or_failed');self.assertFalse(saved[-1]['transfer_drain_qualified'])


if __name__=='__main__':unittest.main(verbosity=2)
