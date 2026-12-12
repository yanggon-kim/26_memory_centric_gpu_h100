"""CPU lifecycle tests; no installed CUDA/vLLM imports or GPU evidence."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

spec = importlib.util.spec_from_file_location('capture_candidate', Path(__file__).parent.parent/'eager_output_repair_17002482/candidate/h200_eager_native_capture.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Lifecycle(unittest.TestCase):
    def scenario(self, fail=None):
        events, receipts = [], []
        def event(name):
            events.append(name)
            if fail == name:
                raise RuntimeError(name)
        cuda = NS(profiler=NS(start=lambda:event('start'), stop=lambda:event('stop')),
            nvtx=NS(range_push=lambda name:event('push'), range_pop=lambda:event('pop')))
        offered = NS(capture=lambda *a, **kw:event('client'))
        finishing = NS(finish=lambda *a, **kw:event('drain'))
        before = offered.capture, finishing.finish
        def actor_main(args):
            try:
                offered.capture('consumer', object(), [1, 2])
                finishing.finish()
                return 7
            finally:
                events.append('owned_cleanup')
        args = NS(role='consumer', output=Path('/unused'))
        def execute():
            return module.run_wrapped(args, NS(main=actor_main), offered, finishing,
                cuda, lambda engine:dict(enforce_eager=True), lambda path,data:receipts.append(data))
        return execute, events, receipts, offered, finishing, before

    def test_success_captures_drain_and_restores(self):
        execute, events, receipts, offered, finishing, before = self.scenario()
        self.assertEqual(execute(), 7)
        self.assertEqual(events, ['start','push','client','drain','pop','stop','owned_cleanup'])
        self.assertEqual((offered.capture, finishing.finish), before)
        self.assertTrue(receipts[0]['post_client_finish_completed'])
        self.assertFalse(receipts[0]['actual_kernel_placement_qualified'])
        self.assertFalse(receipts[0]['clean_timing_qualified'])

    def test_client_failure_closes_after_owned_cleanup(self):
        execute, events, receipts, offered, finishing, before = self.scenario('client')
        with self.assertRaisesRegex(RuntimeError, 'client'): execute()
        self.assertEqual(events[-3:], ['owned_cleanup','pop','stop'])
        self.assertEqual((offered.capture, finishing.finish), before)
        self.assertFalse(receipts[0]['actor_returned_without_exception'])

    def test_finish_failure_preserves_original_error_and_closes(self):
        execute, events, receipts, *_ = self.scenario('drain')
        with self.assertRaisesRegex(RuntimeError, 'drain'): execute()
        self.assertEqual(events[-3:], ['pop','stop','owned_cleanup'])
        self.assertFalse(receipts[0]['post_client_finish_completed'])

    def test_pop_failure_still_stops_and_fails_after_cleanup(self):
        execute, events, receipts, *_ = self.scenario('pop')
        with self.assertRaises(AssertionError): execute()
        self.assertEqual(events[-3:], ['pop','stop','owned_cleanup'])
        self.assertEqual(receipts[0]['errors'][0]['operation'], 'range_pop')

    def test_push_failure_stops_after_owned_cleanup(self):
        execute, events, receipts, *_ = self.scenario('push')
        with self.assertRaisesRegex(RuntimeError, 'push'): execute()
        self.assertEqual(events, ['start','push','owned_cleanup','stop'])
        self.assertEqual(receipts[0]['capture_count'], 1)

    def test_scope_rejects_optimized_or_wrong_input(self):
        pair = dict(protocol='native_distinct_finite_functional_v1', eager_worker_profile=module.PROTOCOL, payload_proof=True)
        inputs = dict(engine_settings=dict(enforce_eager=True,dtype='bfloat16',max_num_seqs=1),
            requests=[dict(prompt_token_ids=[i]*4096,expected_output_ids=[1]*64) for i in (1,2)])
        module.scope(pair, inputs)
        inputs['engine_settings']['enforce_eager'] = False
        with self.assertRaises(AssertionError): module.scope(pair, inputs)
        inputs['engine_settings']['enforce_eager'] = True
        inputs['requests'][1]['prompt_token_ids'] = [1]*4096
        with self.assertRaises(AssertionError): module.scope(pair, inputs)


if __name__ == '__main__': unittest.main()
