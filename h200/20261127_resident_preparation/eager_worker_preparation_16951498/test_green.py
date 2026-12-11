"""CPU contracts and exception cleanup; fake streams are never CUDA proof."""
import contextlib
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
path = HERE / 'candidate/native_finite_actor.py'
spec = importlib.util.spec_from_file_location('candidate_eager_actor', path)
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)


class Contracts(unittest.TestCase):
    def fixture(self):
        pair = dict(payload_proof=True, eager_decoder_allocation=dict(
            protocol='native_eager_B1C4096_green_v1', requested_sm_count=112))
        inputs = dict(engine_settings=dict(enforce_eager=True, dtype='bfloat16', max_num_seqs=1),
            requests=[dict(prompt_token_ids=[value] * 4096, expected_output_ids=[42] * 64) for value in (7, 8)])
        return pair, inputs

    def test_legacy_unchanged_and_producer_stays_full(self):
        self.assertIsNone(candidate.eager_decoder_plan({}, {}, 'producer'))
        pair, inputs = self.fixture()
        self.assertIsNone(candidate.eager_decoder_plan(pair, inputs, 'producer'))
        self.assertEqual(candidate.eager_decoder_plan(pair, inputs, 'consumer')['requested_sm_count'], 112)
        pair['eager_decoder_allocation']['requested_sm_count'] = 132
        self.assertEqual(candidate.eager_decoder_plan(pair, inputs, 'consumer')['requested_sm_count'], 132)

    def test_unknown_protocol_role_and_unapproved_counts_rejected(self):
        pair, inputs = self.fixture()
        for count in (0, 40, 80, 131, True, '112'):
            bad = copy.deepcopy(pair); bad['eager_decoder_allocation']['requested_sm_count'] = count
            with self.assertRaises(AssertionError): candidate.eager_decoder_plan(bad, inputs, 'consumer')
        bad = copy.deepcopy(pair); bad['eager_decoder_allocation']['protocol'] = 'optimized'
        with self.assertRaises(AssertionError): candidate.eager_decoder_plan(bad, inputs, 'consumer')
        with self.assertRaises(AssertionError): candidate.eager_decoder_plan(pair, inputs, 'other')

    def test_mode_precision_and_seat_mismatch_rejected(self):
        pair, inputs = self.fixture()
        for change in (dict(enforce_eager=False), dict(dtype='float16'), dict(max_num_seqs=2), dict(max_num_seqs=True)):
            bad = copy.deepcopy(inputs); bad['engine_settings'].update(change)
            for role in ('producer', 'consumer'):
                with self.assertRaises(AssertionError): candidate.eager_decoder_plan(pair, bad, role)

    def test_real_payload_and_complete_shape_required(self):
        pair, inputs = self.fixture()
        with self.assertRaises(AssertionError): candidate.eager_decoder_plan(dict(pair, payload_proof=False), inputs, 'consumer')
        for kind in ('missing', 'context', 'output'):
            bad = copy.deepcopy(inputs)
            if kind == 'missing': bad['requests'].pop()
            elif kind == 'context': bad['requests'][0]['prompt_token_ids'].pop()
            else: bad['requests'][0]['expected_output_ids'].pop()
            with self.assertRaises(AssertionError): candidate.eager_decoder_plan(pair, bad, 'consumer')

    def simulated(self, output, actual=112):
        green = Obj(pushes=0, pops=0)
        def push(): green.pushes += 1
        def pop(): green.pops += 1
        green.set_context, green.pop_context = push, pop
        stream = Obj(actual_sm_count=actual)
        cuda = Obj(current=Obj(actual_sm_count=132), pushes=0, pops=0)
        primary = cuda.current
        @contextlib.contextmanager
        def select(s):
            before = cuda.current; cuda.current = s
            try: yield
            finally: cuda.current = before
        def range_push(label): cuda.pushes += 1
        def range_pop(): cuda.pops += 1
        cuda.stream = select
        cuda.current_stream = lambda: cuda.current
        cuda.set_stream = lambda s: setattr(cuda, 'current', s)
        cuda.get_device_properties = lambda _: Obj(name='NVIDIA H200 CPU fixture', multi_processor_count=132)
        cuda.nvtx = Obj(range_push=range_push, range_pop=range_pop)
        library = Obj(create=lambda *a, **kw: (green, stream, dict(device_sm_count=132, actual_sm_count=actual)),
            stream_proof=lambda s: dict(actual_sm_count=s.actual_sm_count))
        with patch.dict(sys.modules, shoreline_green=library):
            instance = candidate.EagerDecoderGreen(dict(protocol='native_eager_B1C4096_green_v1',
                requested_sm_count=112), Obj(cuda=cuda), output, 'GPU-CPU-fixture')
        return instance, green, cuda, primary

    def engine(self, fail=False, eager=True):
        def step():
            if fail: raise RuntimeError('synthetic model failure')
            return [Obj(request_id='fixture', outputs=[Obj(token_ids=[42])])]
        return Obj(step=step, vllm_config=Obj(model_config=Obj(enforce_eager=eager,
            dtype='torch.bfloat16', quantization=None), scheduler_config=Obj(max_num_seqs=1)))

    def test_step_exception_restores_wrapper_and_balances_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            wrapper, green, cuda, primary = self.simulated(Path(tmp))
            engine = self.engine(fail=True); original = engine.step
            wrapper.attach(engine)
            with self.assertRaises(RuntimeError): engine.step()
            wrapper.close('partial_or_failed')
            self.assertIs(engine.step, original)
            self.assertIs(cuda.current, primary)
            self.assertEqual(green.pushes, green.pops)
            self.assertEqual(cuda.pushes, cuda.pops)
            result = json.loads((Path(tmp) / 'eager_decoder_green.json').read_text())
            self.assertIn('synthetic model failure', result['failure'])
            self.assertEqual(result['actor_status'], 'partial_or_failed')

    def test_cpu_stream_success_never_qualifies_kernels_or_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            wrapper, green, cuda, primary = self.simulated(Path(tmp))
            engine = self.engine(); wrapper.attach(engine); engine.step(); wrapper.close('fixture_only')
            self.assertEqual(len(wrapper.data['steps']), 1)
            self.assertFalse(wrapper.data['actual_kernel_placement_qualified'])
            self.assertFalse(wrapper.data['clean_timing_qualified'])
            self.assertFalse(wrapper.data['serving_qualified'])

    def test_actual_mode_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            wrapper, *_ = self.simulated(Path(tmp))
            with self.assertRaises(AssertionError): wrapper.attach(self.engine(eager=False))
            wrapper.close('mode_rejected')

    def test_wrong_stream_grant_is_preserved_before_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(AssertionError): self.simulated(Path(tmp), actual=80)
            result = json.loads((Path(tmp) / 'eager_decoder_green.json').read_text())
            self.assertEqual(result['allocation']['actual_sm_count'], 80)
            self.assertFalse(result['actual_kernel_placement_qualified'])

    def test_actual_precision_and_quantization_mismatch_rejected(self):
        self.assertEqual(candidate.observed_eager_worker_settings(self.engine())['dtype'], 'torch.bfloat16')
        for change in (dict(dtype='torch.float16'), dict(quantization='fp8')):
            engine = self.engine()
            for key, value in change.items(): setattr(engine.vllm_config.model_config, key, value)
            with self.assertRaises(AssertionError): candidate.observed_eager_worker_settings(engine)


if __name__ == '__main__':
    unittest.main()
