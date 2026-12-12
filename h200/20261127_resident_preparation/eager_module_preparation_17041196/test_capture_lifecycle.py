"""CPU capture/semantic teardown ordering with no GPU or profiler calls."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('semantic_capture_candidate', HERE / 'candidate/h200_eager_native_capture.py')
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)


class CaptureLifecycle(unittest.TestCase):
    def scenario(self, mode):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            events = []
            engine = NS(alive=True)
            args = NS(role='consumer', output=output)
            failures = {name:RuntimeError('fixture ' + name) for name in
                        ('client', 'drain', 'between', 'semantic_close', 'prepare')}
            def client(*unused):
                events.append('client')
                if mode in ('client', 'client_and_semantic_close'):
                    raise failures['client']
            def drain(*unused):
                events.append('drain')
                if mode == 'drain':
                    raise failures['drain']
            offered, finishing = NS(capture=client), NS(finish=drain)
            class Modules:
                finished = False
                closes = 0
                def start(self):
                    assert engine.alive
                    events.append('semantic_start')
                def close(self):
                    assert engine.alive, 'semantic RPC after teardown'
                    self.closes += 1
                    events.append('semantic_close')
                    if mode != 'missing_receipt':
                        (output / 'finite_semantic_modules.json').write_text(json.dumps({'scope':'CPU fixture only'}))
                    if mode in ('semantic_close', 'client_and_semantic_close'):
                        raise failures['semantic_close']
                    self.finished = True
            modules = Modules()
            def factory(value):
                self.assertIs(value, engine)
                events.append('semantic_prepare')
                if mode == 'prepare':
                    raise failures['prepare']
                return modules
            def actor_main(arguments):
                try:
                    offered.capture('consumer', engine, [1, 2])
                    if mode == 'between':
                        raise failures['between']
                    finishing.finish()
                    return 7
                finally:
                    events.append('actor_cleanup')
                    engine.alive = False
            cuda = NS(profiler=NS(start=lambda:events.append('profiler_start'),
                                 stop=lambda:events.append('profiler_stop')),
                      nvtx=NS(range_push=lambda name:events.append('range_push'),
                              range_pop=lambda:events.append('range_pop')))
            def persist(path, value):
                path.write_text(json.dumps(value))
            call = lambda: capture.run_wrapped(args, NS(main=actor_main), offered, finishing,
                cuda, lambda engine:dict(enforce_eager=True), persist, semantic_factory=factory)
            if mode == 'success':
                self.assertEqual(call(), 7)
            elif mode == 'missing_receipt':
                with self.assertRaises(AssertionError):
                    call()
            else:
                expected = failures['client' if mode == 'client_and_semantic_close' else mode]
                with self.assertRaises(RuntimeError) as caught:
                    call()
                self.assertIs(caught.exception, expected)
            self.assertIs(offered.capture, client)
            self.assertIs(finishing.finish, drain)
            result = json.loads((output / 'eager_worker_capture_gate.json').read_text())
            self.assertTrue(result['hooks_restored'])
            if mode != 'prepare':
                self.assertEqual(modules.closes, 1)
                self.assertLess(events.index('semantic_close'), events.index('actor_cleanup'))
            if mode in ('success', 'drain', 'between'):
                self.assertTrue(result['semantic_collector_closed'])
                self.assertEqual(result['semantic_receipt_sha256'],
                    hashlib.sha256((output / 'finite_semantic_modules.json').read_bytes()).hexdigest())
            if mode == 'success':
                self.assertLess(events.index('semantic_close'), events.index('drain'))
                self.assertLess(events.index('drain'), events.index('profiler_stop'))
                self.assertTrue(result['post_client_finish_completed'])
                self.assertEqual(result['errors'], [])
            if mode == 'missing_receipt':
                self.assertIsNone(result['semantic_receipt_sha256'])
                self.assertTrue(result['errors'])

    def test_success_closes_callbacks_before_drain_and_keeps_profile_through_drain(self): self.scenario('success')
    def test_client_failure_closes_callbacks_before_engine_cleanup(self): self.scenario('client')
    def test_drain_failure_preserves_original_exception(self): self.scenario('drain')
    def test_actor_failure_between_client_and_drain_has_no_live_hooks(self): self.scenario('between')
    def test_semantic_failure_rejects_positive_completion(self): self.scenario('semantic_close')
    def test_cleanup_error_does_not_replace_original_client_error(self): self.scenario('client_and_semantic_close')
    def test_prepare_failure_preserves_original_error(self): self.scenario('prepare')
    def test_missing_semantic_receipt_rejects_positive_completion(self): self.scenario('missing_receipt')


if __name__ == '__main__':
    unittest.main()
