import copy
from pathlib import Path
import unittest
from retained_reference import original,admit,load,OutputMismatch,REPO


class Retained(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=REPO/'h200/20261127_resident_preparation/longoutput2048_case_16374593'
        cls.reference=original(cls.root)

    def inputs(self):
        return load(self.root/'runs/P4b_eager2048_a0/run.json'),load(self.root/'session.json')

    def test_actual_independent_acquisition_matches_full_retained_HF_without_timing_transfer(self):
        current,session=self.inputs();result=admit(self.reference,current,session)
        self.assertTrue(result['current_full_outputs_match'])
        self.assertFalse(result['new_current_GPU_HF_execution'])
        self.assertFalse(result['timing_transfer_authorized'])

    def test_changed_shape_capacity_precision_source_or_driver_is_ineligible(self):
        for mode in ('length','capacity','precision','source','driver'):
            with self.subTest(mode=mode):
                current,session=self.inputs()
                if mode=='length':current['cases'][0]['generated_tokens']=512
                if mode=='capacity':current['engine_settings']['max_model_len']+=16
                if mode=='precision':current['config']['precision']='FP16'
                if mode=='source':session['frozen_source_identity']='different'
                if mode=='driver':current['hardware']['driver']='different'
                with self.assertRaises(AssertionError):admit(self.reference,current,session)

    def test_eligible_current_output_mismatch_is_hard_failure(self):
        current,session=self.inputs();current['cases'][0]['trials'][0]['output_ids'][0][-1]+=1
        with self.assertRaises(OutputMismatch):admit(self.reference,current,session)

    def test_warmup_mismatch_is_not_silently_accepted(self):
        current,session=self.inputs();current['cases'][0]['warmup_output_ids'][0][0][-1]+=1
        with self.assertRaises(OutputMismatch):admit(self.reference,current,session)


if __name__=='__main__':unittest.main(verbosity=2)
