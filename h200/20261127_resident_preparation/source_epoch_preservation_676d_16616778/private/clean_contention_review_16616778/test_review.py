import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('clean_reader',Path(__file__).with_name('review.py'))
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)


class ReviewContracts(unittest.TestCase):
    def rows(self):return [dict(acquisition=a,treatment=t,step_ms=[20.0*(1 if t=='idle' else 1.1)]*10) for a in range(3) for t in ('idle','memory100')]

    def test_complete_pairs(self): self.assertTrue(reader.pairs(self.rows()))
    def test_partial_pairs(self): self.assertFalse(reader.pairs(self.rows()[:-1]))

    def test_duplicates_and_extra_acquisitions_rejected(self):
        rows=self.rows()
        with self.assertRaises(AssertionError): reader.pairs(rows+[rows[0]])
        rows[0]['acquisition']=3
        with self.assertRaises(AssertionError): reader.pairs(rows)

    def test_summary_pairs_acquisition_means(self):
        result=reader.summarize(self.rows())
        self.assertAlmostEqual(result['geometric_mean_latency_ratio'],1.1)
        self.assertEqual(result['independent_acquisitions'],3)
        for value in result['paired_log_t_95CI']:self.assertAlmostEqual(value,1.1)

    def test_no_timing_summary_for_shortened_trial_count(self):
        rows=self.rows();rows[0]['step_ms'].pop()
        with self.assertRaises(AssertionError):reader.summarize(rows)

    def test_terminal_gate_before_measurement_reads(self):
        def reject(_):raise AssertionError('live parent')
        with patch.object(reader,'helper',return_value=SimpleNamespace(terminal_rows=reject)),patch.object(reader.subprocess,'check_output',return_value='16616778|RUNNING|0:0\n'),patch.object(reader,'load',side_effect=RuntimeError('measurement read too early')):
            with self.assertRaisesRegex(AssertionError,'live parent'):reader.verify(Path('/unused'))

    def test_profiled_command_rejected(self):
        session=dict(python='/python',frozen_source_root='/frozen',gpu_uuid='GPU-owned')
        command=['nsys','profile','/python']
        with self.assertRaises(AssertionError):reader.clean_command(dict(command=command),session,Path('/root'),'arm','idle')

    def test_wrong_device_command_rejected(self):
        session=dict(python='/python',frozen_source_root='/frozen',gpu_uuid='GPU-owned')
        command=['/python','/frozen/scripts/shoreline_competition_v3.py','--gpu-uuid','GPU-other','--output','/root/runs/arm','--decoder-sms','80','--config','/root/configs/qwen32b_eager_b1_c4096_t10_memory_settle_v3.json','--treatment','idle','--generated-tokens','64']
        with self.assertRaises(AssertionError):reader.clean_command(dict(command=command),session,Path('/root'),'arm','idle')


if __name__=='__main__':unittest.main()
