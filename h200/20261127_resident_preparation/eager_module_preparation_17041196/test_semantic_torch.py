"""Actual CPU PyTorch callbacks and RPC lifecycle; never GPU evidence."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.insert(0, str(HERE / 'candidate'))
import torch
from test_h200_native_semantic_torch import Model
from h200_native_semantic_ranges import ModuleRanges
import h200_finite_eager_semantics as semantic


def requests():
    return [dict(id='request_' + str(i), prompt_token_ids=[i] * 4096,
                 expected_output_ids=[1] * 64) for i in (0, 1)]


class Engine:
    def __init__(self, model):
        self.alive = True
        self.worker = NS(model_runner=NS(model=model),
            vllm_config=NS(model_config=NS(enforce_eager=True, dtype=torch.bfloat16, quantization=None),
                          scheduler_config=NS(max_num_seqs=1)))

    def collective_rpc(self, method, timeout, args):
        assert self.alive and timeout == 30, 'RPC after engine teardown'
        return [method(self.worker, *args)]


class TorchCollector(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_full_consumer_126_calls_cover_64_layers_and_preserve_tensor(self):
        model = Model()
        stack = []
        ranges = semantic.FiniteRanges(model, stack.append, stack.pop)
        ranges.activate_capture(semantic.descriptor('consumer', requests()))
        tensor = torch.ones(1)
        for _ in range(126):
            self.assertIs(model(tensor), tensor)
        result = ranges.finish_capture()
        observed = semantic.coverage(result, 'consumer')
        self.assertEqual(len(result['events']), 385 * 126)
        self.assertTrue(observed['all_expected_callbacks_observed'])
        self.assertEqual(observed['count_mismatches'], [])
        self.assertTrue(result['hooks_removed'])
        self.assertEqual(result['open_range_count'], 0)
        self.assertEqual(stack, [])
        self.assertEqual(result['capture_descriptor']['mode'], 'finite_eager_payload_proof')

    def test_old_metadata_protocol_still_rejects_finite_mode(self):
        ranges = ModuleRanges(Model(), lambda value: None, lambda: None)
        try:
            with self.assertRaises(AssertionError):
                ranges.activate(dict(request_id='finite', role='consumer',
                                     mode='finite_eager_payload_proof', trial=0))
        finally:
            ranges.finish()

    def test_missing_layer_module_rejects_before_installing_hooks(self):
        model = Model()
        del model.model.layers[0].mlp.down_proj
        with self.assertRaisesRegex(AssertionError, 'complete exact module map'):
            semantic.FiniteRanges(model, lambda value: None, lambda: None)
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()))

    def test_failed_prehook_balances_stack_and_retains_partial_event(self):
        def fail(label):
            raise RuntimeError('fixture NVTX push failure')
        model = Model()
        pops = []
        ranges = semantic.FiniteRanges(model, fail, lambda: pops.append(True))
        ranges.activate_capture(semantic.descriptor('producer', requests()))
        with self.assertRaisesRegex(RuntimeError, 'fixture NVTX push failure'):
            model(torch.ones(1))
        result = ranges.finish_capture()
        self.assertEqual(result['open_range_count'], 0)
        self.assertTrue(result['hooks_removed'])
        self.assertEqual(pops, [])
        self.assertEqual(result['events'][0]['status'], 'push_failed')
        self.assertFalse(semantic.coverage(result, 'producer')['all_expected_callbacks_observed'])

    def test_failed_forward_keeps_closed_partial_callbacks(self):
        model = Model()
        stack = []
        def fail(*unused):
            raise RuntimeError('fixture forward failure')
        model.model.layers[0].self_attn.qkv_proj.forward = fail
        ranges = semantic.FiniteRanges(model, stack.append, stack.pop)
        ranges.activate_capture(semantic.descriptor('producer', requests()))
        with self.assertRaisesRegex(RuntimeError, 'fixture forward failure'):
            model(torch.ones(1))
        result = ranges.finish_capture()
        self.assertEqual(stack, [])
        self.assertEqual(result['open_range_count'], 0)
        self.assertTrue(result['hooks_removed'])
        self.assertFalse(semantic.coverage(result, 'producer')['all_expected_callbacks_observed'])

    def test_controller_flushes_real_module_sources_and_removes_hooks(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            model = Model()
            engine = Engine(model)
            stack = []
            with patch.object(torch.cuda.nvtx, 'range_push', stack.append), \
                 patch.object(torch.cuda.nvtx, 'range_pop', stack.pop):
                capture = semantic.CaptureModules(engine, output, 'producer', requests())
                capture.start()
                tensor = torch.ones(1)
                for _ in range(2):
                    self.assertIs(model(tensor), tensor)
                capture.close()
                capture.close()
            result = json.loads((output / 'finite_semantic_modules.json').read_text())
            self.assertTrue(capture.finished)
            self.assertTrue(result['coverage']['all_expected_callbacks_observed'])
            self.assertTrue(result['collector']['hooks_removed'])
            self.assertTrue(result['class_source_snapshots'])
            self.assertEqual(stack, [])
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()))

    def test_source_copy_failure_removes_installed_hooks_before_raise(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            model = Model()
            engine = Engine(model)
            with patch.object(torch.cuda.nvtx, 'range_push', lambda name: None), \
                 patch.object(torch.cuda.nvtx, 'range_pop', lambda: None), \
                 patch.object(semantic, 'preserve_class_sources', side_effect=RuntimeError('fixture source copy')):
                with self.assertRaisesRegex(RuntimeError, 'fixture source copy'):
                    semantic.CaptureModules(engine, output, 'producer', requests())
            result = json.loads((output / 'finite_semantic_modules.json').read_text())
            self.assertEqual(result['status'], 'preparation_failed')
            self.assertTrue(result['collector']['hooks_removed'])
            self.assertFalse(hasattr(engine.worker, '_h200_finite_eager_semantics'))

    def test_non_eager_worker_rejects_before_hooks(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = Engine(Model())
            engine.worker.vllm_config.model_config.enforce_eager = False
            with self.assertRaises(AssertionError):
                semantic.CaptureModules(engine, Path(directory), 'producer', requests())
            self.assertFalse(hasattr(engine.worker, '_h200_finite_eager_semantics'))


if __name__ == '__main__':
    unittest.main()
