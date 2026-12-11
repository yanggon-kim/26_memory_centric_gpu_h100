"""Regression for the actual Path-valued vLLM configuration seen in R44."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from h200_compiler_artifacts import (
    actual_settings, compilation_settings, observed_compilation_settings,
)


class ObservedConfig(unittest.TestCase):
    def config(self):
        requested = compilation_settings(Path('/tmp/debug'), Path('/tmp/cache'))
        actual = SimpleNamespace(**requested, mode=3,
            cudagraph_mode='FULL_AND_PIECEWISE')
        actual.inductor_compile_config = dict(requested['inductor_compile_config'])
        actual.debug_dump_path = Path(actual.debug_dump_path)
        actual.cache_dir = Path(actual.cache_dir)
        return actual, requested

    def test_real_path_shape_reproduces_failure_and_repaired_ledger_roundtrips(self):
        actual, requested = self.config()
        with self.assertRaises(TypeError):
            json.dumps({'actual_compilation': vars(actual)})
        observed = observed_compilation_settings(actual)
        ledger = json.loads(json.dumps({'actual_compilation': observed}))
        self.assertTrue(actual_settings(ledger['actual_compilation'], requested))
        self.assertEqual(ledger['actual_compilation']['mode'], 3)
        self.assertIs(ledger['actual_compilation']['inductor_compile_config']['trace.save_real_tensors'], False)
        self.assertIsInstance(actual.debug_dump_path, Path)

    def test_normalization_does_not_accept_wrong_location_or_missing_flag(self):
        actual, requested = self.config()
        actual.debug_dump_path = Path('/tmp/wrong')
        with self.assertRaises(AssertionError):
            actual_settings(observed_compilation_settings(actual), requested)
        actual.debug_dump_path = Path(requested['debug_dump_path'])
        actual.inductor_compile_config.pop('trace.provenance_tracking_level')
        with self.assertRaises(AssertionError):
            actual_settings(observed_compilation_settings(actual), requested)

    def test_unknown_values_are_not_silently_stringified(self):
        actual, _ = self.config()
        actual.cache_dir = object()
        with self.assertRaises(TypeError):
            json.dumps(observed_compilation_settings(actual))


if __name__ == '__main__':
    unittest.main()
