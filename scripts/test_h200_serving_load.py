import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import controlled_vllm_experiments as baseline
from h200_serving_load import main, hardware_snapshot


class CaptureLabels(unittest.TestCase):
    def test_clock_sensor_failure_is_preserved_for_rejection_without_losing_ledger(self):
        ledger = {'requests': {'offered': {'status': 'partial'}}}
        def failed(): raise RuntimeError('fixture sensor failure')
        hardware_snapshot(ledger, 'hardware_after', failed)
        self.assertIsNone(ledger['hardware_after'])
        self.assertEqual(ledger['hardware_after_error']['type'], 'RuntimeError')
        self.assertEqual(ledger['requests']['offered']['status'], 'partial')

    def test_clock_endpoints_retain_exact_unscaled_values(self):
        ledger = {}
        hardware_snapshot(ledger, 'hardware_before', lambda: {'sm_clock_mhz': 810})
        self.assertEqual(ledger['hardware_before'], {'sm_clock_mhz': 810})

    def test_instrumented_label_is_present_even_if_producer_stops_early(self):
        original_trial,original_dump=baseline.run_trial,baseline.dump
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)
            def stopped(args, *, record_validator):
                self.assertIs(record_validator, baseline.validate_instrumented_serving)
                baseline.dump(args.output/'run.json',{'status':'running','baseline_comparison_eligible':True})
                raise RuntimeError('CPU-only early-stop fixture')
            with patch.object(baseline,'main',stopped):
                with self.assertRaisesRegex(RuntimeError,'CPU-only early-stop'):
                    main(types.SimpleNamespace(output=output))
            record=json.loads((output/'run.json').read_text())
            self.assertFalse(record['baseline_comparison_eligible'])
            self.assertEqual(record['classification'],'measured-real-GPU-instrumented')
            self.assertIs(baseline.run_trial,original_trial)
            self.assertIs(baseline.dump,original_dump)


if __name__=='__main__':unittest.main()
