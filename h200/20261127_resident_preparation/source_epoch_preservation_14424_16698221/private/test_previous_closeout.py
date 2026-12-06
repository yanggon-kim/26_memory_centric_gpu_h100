"""Reject a successor if the preceding evidence boundary is incomplete."""
import copy
import unittest
from submit import previous_closeout_gate


class PreviousCloseout(unittest.TestCase):
    def fixture(self):
        return dict(status='reviewed_closed',job_id='16673999',
            qualified_16K_physical_prefill_totals=True,qualified_32B_contention_contrast=False,
            source_epoch_sealed=True,all_nine_run_and_evidence_archives_verified=True,
            verified_run_archives={str(i):dict(root=str(i)) for i in range(3)},
            completed_unit_archives=[dict(root=str(i)) for i in range(3,9)])

    def test_accepts_complete_preceding_boundary_without_qualifying_rejected_contrast(self):
        self.assertEqual(len(previous_closeout_gate(self.fixture())),9)

    def test_rejects_unsealed_or_unreviewed_or_wrong_scientific_disposition(self):
        for key,value in [('source_epoch_sealed',False),('status','pending'),
                          ('qualified_16K_physical_prefill_totals',False),
                          ('qualified_32B_contention_contrast',True),
                          ('all_nine_run_and_evidence_archives_verified',False)]:
            row=self.fixture();row[key]=value
            with self.subTest(key=key),self.assertRaises(AssertionError):
                previous_closeout_gate(row)

    def test_missing_or_duplicate_archive_does_not_satisfy_boundary(self):
        row=self.fixture();row['completed_unit_archives'].pop()
        with self.assertRaises(AssertionError):previous_closeout_gate(row)
        row=self.fixture();row['completed_unit_archives'][-1]=copy.deepcopy(row['completed_unit_archives'][0])
        with self.assertRaises(AssertionError):previous_closeout_gate(row)


if __name__=='__main__':unittest.main()
