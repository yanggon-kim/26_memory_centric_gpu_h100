"""Read-only checks against archived full-length references, not new GPU evidence."""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch
from retained_reference import original,admit,load,OutputMismatch,REPO
import retained_reference


class RetainedReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference=original(REPO/'h200/20261130_job16378164_longoutput_first_longoutput4096_reference',4096)
        cls.data=load(cls.reference['original_source'])

    def test_full4096_original_hashes_and_static_capacity(self):
        reference=self.reference
        self.assertEqual(reference['generated_tokens'],4096)
        self.assertEqual(len(reference['expected'][0]),4096)
        admission=admit(reference,self.data,reference['session'])
        self.assertEqual(admission['status'],'exact_full4096_retained_HF_output_agreement')
        self.assertFalse(admission['timing_transfer_authorized'])
        self.assertFalse(admission['new_current_GPU_HF_execution'])

    def test_source_change_and_wrong_outputs_rejected(self):
        session=copy.deepcopy(self.reference['session']);session['frozen_source_identity']='other_epoch'
        with self.assertRaises(AssertionError):admit(self.reference,self.data,session)
        data=copy.deepcopy(self.data);data['cases'][0]['trials'][0]['output_ids'][0][0]+=1
        with self.assertRaises(OutputMismatch):admit(self.reference,data,self.reference['session'])

    def test_original2048_behavior_retained(self):
        reference=original(REPO/'h200/20261127_resident_preparation/longoutput2048_case_16374593')
        self.assertEqual(reference['generated_tokens'],2048)
        self.assertEqual(len(reference['expected'][0]),2048)
        admission=admit(reference,load(reference['original_source']),reference['session'])
        self.assertEqual(admission['status'],'exact_full2048_retained_HF_output_agreement')

    def test_changed_manifest_or_archive_rejected(self):
        root=Path(self.reference['root'])
        receipt=load(next((root/'results').glob('archive_transfer_*.json')))
        actual_sha=retained_reference.sha
        for key in ('source_manifest','archive'):
            bad=Path(receipt[key])
            with self.subTest(key=key),patch('retained_reference.sha',side_effect=
                lambda path: 'corrupt_fixture_digest' if Path(path)==bad else actual_sha(path)):
                with self.assertRaises(AssertionError):original(root,4096)


if __name__=='__main__':unittest.main()
