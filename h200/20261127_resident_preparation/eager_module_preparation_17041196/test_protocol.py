"""CPU checks for explicit semantic scope and source-bound dispatch."""
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.insert(0, str(HERE / 'candidate'))
import h200_eager_native_capture as capture
import native_finite_campaign as campaign
import h200_native_functional_campaign as functional

PROTOCOL = 'native_finite_eager_module_NVTX_v1'


class Protocol(unittest.TestCase):
    def args(self, **changes):
        value = dict(eager_control_arm='green112', reuse_eager_reference_root=None,
                     contexts=[4096, 4096], generated_tokens=64)
        value.update(changes)
        return NS(**value)

    def test_explicit_protocol_is_bound_into_pair(self):
        plan = campaign.eager_arm(self.args(finite_semantic_protocol=PROTOCOL))
        pair = campaign.apply_eager_arm({'protocol':'native_distinct_finite_functional_v1'}, plan)
        self.assertEqual(pair['finite_semantic_protocol'], PROTOCOL)
        self.assertEqual(pair['eager_decoder_allocation']['requested_sm_count'], 112)

    def test_legacy_arm_does_not_silently_enable_hooks(self):
        plan = campaign.eager_arm(self.args())
        self.assertNotIn('finite_semantic_protocol', plan)
        self.assertNotIn('finite_semantic_protocol', campaign.apply_eager_arm({}, plan))

    def test_unknown_or_unscoped_semantic_request_rejected(self):
        for changes in (dict(finite_semantic_protocol='unknown'),
                        dict(finite_semantic_protocol=PROTOCOL, eager_control_arm=None)):
            with self.subTest(changes=changes), self.assertRaises(AssertionError):
                campaign.eager_arm(self.args(**changes))

    def test_unknown_pair_protocol_rejects_before_allocation_or_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'session.json'; source.write_text('{}')
            pair = root / 'pair.json'
            pair.write_text(json.dumps(dict(protocol='native_distinct_finite_functional_v1',
                eager_worker_profile=capture.PROTOCOL, payload_proof=True,
                finite_completion_protocol='native_eager_finite_v1', finite_semantic_protocol='unknown')))
            args = NS(pair_config=pair, role='consumer', gpu_uuid='CPU-fixture', output=root / 'run')
            inputs = dict(engine_settings=dict(enforce_eager=True, dtype='bfloat16', max_num_seqs=1),
                          requests=[dict(prompt_token_ids=[i] * 4096, expected_output_ids=[1] * 64) for i in (0, 1)])
            allocation = Mock()
            actor = NS(frozen_guard=Mock(), main=Mock())
            with patch.dict(sys.modules, dict(native_finite_actor=actor,
                    native_actor_inputs=NS(validate=lambda *unused:inputs),
                    h200_session=NS(verify_allocation=allocation),
                    software_decode_experiments=NS(dump=Mock()))), \
                 patch.dict(os.environ, H200_SESSION_CONFIG=str(source), SLURM_JOB_ID='CPU-fixture'):
                with self.assertRaises(AssertionError):
                    capture.main(args)
            allocation.assert_not_called()
            actor.main.assert_not_called()
            self.assertFalse(args.output.exists())

    def test_parent_semantics_requires_explicit_profiler_before_runtime_check(self):
        with patch.object(functional.signal, 'signal'), \
             patch.object(functional, 'monitor_options', return_value={}), \
             patch.object(functional, 'stage') as stage:
            with self.assertRaises(AssertionError):
                functional.main(NS(finite_eager_module_semantics=True, finite_eager_workers=True))
        stage.assert_not_called()

    def test_parent_partial_profiler_binding_rejects_before_runtime_check(self):
        with patch.object(functional.signal, 'signal'), \
             patch.object(functional, 'monitor_options', return_value={}), \
             patch.object(functional, 'stage') as stage:
            with self.assertRaisesRegex(AssertionError, 'supplied together'):
                functional.main(NS(nsight_toolchain_plan=Path('/unused')))
        stage.assert_not_called()


if __name__ == '__main__':
    unittest.main()
