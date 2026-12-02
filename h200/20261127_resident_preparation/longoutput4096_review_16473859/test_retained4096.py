from pathlib import Path
import unittest
from review_longoutput import retained_hf_origin

class RetainedShape(unittest.TestCase):
    def admission(self,tokens):
        return dict(status=f'exact_full{tokens}_retained_HF_output_agreement',original_HF_reference=f'/sealed/results/P4b_eager{tokens}_pilot_hf.json')
    def test_both_complete_output_lengths(self):
        for tokens in (2048,4096):
            hf,root,label=retained_hf_origin(self.admission(tokens),tokens)
            self.assertEqual(root,Path('/sealed'))
            self.assertEqual(label,f'P4b_eager{tokens}_pilot')
            self.assertEqual(hf.name,label+'_hf.json')
    def test_status_cannot_transfer_other_shape(self):
        with self.assertRaisesRegex(AssertionError,'length mismatch'):
            retained_hf_origin(self.admission(2048),4096)
    def test_filename_cannot_rebind_other_shape(self):
        admission=self.admission(4096)
        admission['original_HF_reference']='/sealed/results/P4b_eager2048_pilot_hf.json'
        with self.assertRaisesRegex(AssertionError,'path mismatch'):
            retained_hf_origin(admission,4096)
    def test_unsupported_shape_rejected(self):
        with self.assertRaisesRegex(AssertionError,'unsupported'):
            retained_hf_origin(self.admission(512),512)
