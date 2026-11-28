"""CPU interleaving/ownership failures, no GPU connector integration."""
import threading
import unittest
from h200_pool_request_ownership import Ownership


class OwnershipTests(unittest.TestCase):
    def test_background_store_backfills_from_explicit_receive_load(self):
        ledger=Ownership(['a','b']);ledger.event('store',10)
        with ledger.request('a#model.layers.0.attn'):ledger.event('load',10)
        ledger.event('free',10);out=ledger.snapshot()
        self.assertEqual([r['explicit_request_id'] for r in out['events']],[None,'a',None])
        self.assertEqual([r['resolved_request_id'] for r in out['events']],['a']*3)
        self.assertEqual(out['live_generation_count'],0)

    def test_reused_address_starts_independent_owner_generation(self):
        ledger=Ownership(['a','b'])
        for owner in ('a','b'):
            ledger.event('store',10)
            with ledger.request(owner+'#layer'):ledger.event('load',10)
            ledger.event('free',10)
        out=ledger.snapshot()
        self.assertEqual([r['resolved_request_id'] for r in out['events']],['a']*3+['b']*3)
        self.assertEqual(len(out['generations']),2)

    def test_conflicting_owners_do_not_keep_prior_inferred_assignment(self):
        ledger=Ownership(['a','b']);ledger.event('store',10)
        with ledger.request('a#layer'):ledger.event('load',10)
        with ledger.request('b#layer'):ledger.event('load',10)
        out=ledger.snapshot();self.assertTrue(out['anomalies'])
        self.assertTrue(all(r['resolved_request_id'] is None for r in out['events']))
        self.assertEqual(out['events'][1]['explicit_request_id'],'a')

    def test_unobserved_generation_and_unconsumed_store_remain_unassigned(self):
        ledger=Ownership(['a']);ledger.event('store',10);ledger.event('load',20)
        out=ledger.snapshot();self.assertTrue(all(r['resolved_request_id'] is None for r in out['events']))
        self.assertEqual(out['live_generation_count'],1)

    def test_failed_free_does_not_permit_silent_address_reuse(self):
        ledger=Ownership(['a']);ledger.event('store',10);ledger.event('free',10,'failed');ledger.event('store',10)
        with ledger.request('a#layer'):ledger.event('load',10)
        out=ledger.snapshot();self.assertTrue(all(g['ambiguous'] for g in out['generations']))
        self.assertTrue(all(r['resolved_request_id'] is None for r in out['events']))

    def test_failed_store_never_claims_or_rebinds_an_existing_generation(self):
        ledger=Ownership(['a','b']);ledger.event('store',10)
        with ledger.request('a#layer'):ledger.event('load',10)
        with ledger.request('b#layer'):
            ledger.event('store',10,'failed');ledger.event('store',None,'failed')
        out=ledger.snapshot();self.assertEqual(len(out['generations']),1)
        self.assertEqual(out['generations'][0]['owner'],'a');self.assertFalse(out['generations'][0]['ambiguous'])
        self.assertTrue(all(r['resolved_request_id'] is None for r in out['events'][2:]))

    def test_unknown_request_and_malformed_identifier_never_enter_context(self):
        ledger=Ownership(['a'])
        for identifier in ('b#layer','a','a#','a##layer'):
            with self.subTest(identifier=identifier),self.assertRaises(AssertionError):
                with ledger.request(identifier):pass
        ledger.event('store',10);self.assertIsNone(ledger.snapshot()['events'][0]['explicit_request_id'])

    def test_nested_context_is_restored_after_exception(self):
        ledger=Ownership(['a','b']);ledger.event('store',10)
        with ledger.request('a#layer'):
            try:
                with ledger.request('b#layer'):raise ValueError('CPU fixture')
            except ValueError:pass
            ledger.event('load',10)
        ledger.event('free',10);self.assertEqual(ledger.snapshot()['events'][1]['explicit_request_id'],'a')
        self.assertIsNone(ledger.snapshot()['events'][2]['explicit_request_id'])

    def test_parallel_receivers_do_not_share_active_request(self):
        ledger=Ownership(['a','b']);ledger.event('store',10);ledger.event('store',20)
        barrier=threading.Barrier(2);errors=[]
        def receive(owner,address):
            try:
                with ledger.request(owner+'#layer'):
                    barrier.wait(timeout=3);ledger.event('load',address)
            except BaseException as error:errors.append(error)
        threads=[threading.Thread(target=receive,args=args) for args in [('a',10),('b',20)]]
        for thread in threads:thread.start()
        for thread in threads:thread.join(timeout=5)
        self.assertFalse(errors);self.assertTrue(all(not t.is_alive() for t in threads))
        out=ledger.snapshot();self.assertEqual([g['owner'] for g in out['generations']],['a','b'])
        self.assertFalse(out['anomalies']);self.assertFalse(out['GPU_execution'])


if __name__=='__main__':unittest.main()
