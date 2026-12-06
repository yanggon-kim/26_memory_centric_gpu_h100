import copy
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('R38_submit',Path(__file__).with_name('submit.py'))
submit=importlib.util.module_from_spec(spec);spec.loader.exec_module(submit)

class PreviousCloseout(unittest.TestCase):
    def fixture(self):
        return dict(status='reviewed_closed',job_id='16710860',qualified_16K_contention=True,
            qualified_32K_physical_prefill=True,all_six_archives_verified=True,source_epoch_sealed=True,
            archives=[{'root':str(i)} for i in range(3)],completed_unit_archives=[{'root':str(i)} for i in range(3,6)])
    def test_complete_reviewed_sealed_predecessor_accepted(self):self.assertEqual(len(submit.previous_closeout_gate(self.fixture())),6)
    def test_missing_qualification_or_unsealed_source_rejected(self):
        for key in ('qualified_16K_contention','qualified_32K_physical_prefill','all_six_archives_verified','source_epoch_sealed'):
            d=self.fixture();d[key]=False
            with self.subTest(key=key),self.assertRaises(AssertionError):submit.previous_closeout_gate(d)
    def test_duplicate_or_missing_archive_rejected(self):
        for records in ([{'root':'0'}]*3,[{'root':'3'}]):
            d=self.fixture();d['completed_unit_archives']=records
            with self.assertRaises(AssertionError):submit.previous_closeout_gate(d)

if __name__=='__main__':unittest.main()
