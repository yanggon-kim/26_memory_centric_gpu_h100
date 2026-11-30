from pathlib import Path
import unittest
from unittest.mock import patch
from review_longoutput import review,terminal,Reader,signature,REPO


class Review(unittest.TestCase):
    def test_live_parent_refused(self):
        with patch('review_longoutput.subprocess.check_output',return_value='16378164|RUNNING|0:0|Unknown\n'):
            with self.assertRaisesRegex(AssertionError,'terminal'):review(Path('/never-read'),'16378164',2048)

    def test_other_terminal_job_refused(self):
        with patch('review_longoutput.subprocess.check_output',return_value='123|COMPLETED|0:0|today\n'):
            with self.assertRaisesRegex(AssertionError,'terminal'):terminal('16378164')

    def test_preempted_parent_is_terminal_but_not_scientific_acceptance(self):
        with patch('review_longoutput.subprocess.check_output',return_value='16378164|PREEMPTED|0:15|today\n'):
            self.assertEqual(terminal('16378164')[1],'PREEMPTED')

    def test_actual_partial_is_preserved_without_aggregate(self):
        root=REPO/'h200/20261127_resident_preparation/longoutput2048_case_16374593'
        result=review(root,'16374593',2048)
        self.assertEqual(result['status'],'retained_partial_or_unqualified')
        self.assertFalse(result['qualified_timing_baseline'])
        self.assertEqual(result['outcome']['acquisitions'],2)

    def test_workload_signature_excludes_uuid_but_keeps_capacity_and_outputs_length(self):
        import copy
        r=Reader();data=r.load(REPO/'h200/20261127_resident_preparation/longoutput2048_case_16374593/runs/P4b_eager2048_pilot/run.json')
        changed=copy.deepcopy(data);changed['hardware']['uuid']='another'
        self.assertEqual(signature(data),signature(changed))
        changed['engine_settings']['max_model_len']+=16
        self.assertNotEqual(signature(data),signature(changed))
        changed=copy.deepcopy(data);changed['cases'][0]['generated_tokens']=512
        self.assertNotEqual(signature(data),signature(changed))


if __name__=='__main__':unittest.main(verbosity=2)
