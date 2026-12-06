"""Reject a successor if the preceding evidence boundary is incomplete."""
import copy
import unittest
from submit import previous_closeout_gate,previous_accounting_gate


class PreviousCloseout(unittest.TestCase):
    def test_exact_terminal_parent_and_steps(self):
        raw='16698221|PREEMPTED|0:0\n16698221.batch|FAILED|143:0\n16698221.extern|COMPLETED|0:0\n16698221.0|FAILED|143:0\n'
        previous_accounting_gate(raw)
        with self.assertRaises(AssertionError):previous_accounting_gate(raw.replace('FAILED|143:0','RUNNING|0:0',1))

    def test_missing_step_or_wrong_parent_rejected(self):
        with self.assertRaises(AssertionError):previous_accounting_gate('16698221|PREEMPTED|0:0\n')
        with self.assertRaises(AssertionError):previous_accounting_gate('other|PREEMPTED|0:0\n')

    def fixture(self):
        return dict(status='reviewed_closed',job_id='16698221',
            qualified_4K_contention=True,qualified_32K_prefill=False,
            source_epoch_sealed=True,all_six_archives_verified=True,
            verified_run_archives=[dict(root=str(i)) for i in range(3)],
            completed_unit_archives=[dict(root=str(i)) for i in range(3,6)])

    def test_accepts_complete_preceding_boundary_without_qualifying_rejected_contrast(self):
        self.assertEqual(len(previous_closeout_gate(self.fixture())),6)

    def test_rejects_unsealed_or_unreviewed_or_wrong_scientific_disposition(self):
        for key,value in [('source_epoch_sealed',False),('status','pending'),
                          ('qualified_4K_contention',False),
                          ('qualified_32K_prefill',True),
                          ('all_six_archives_verified',False)]:
            row=self.fixture();row[key]=value
            with self.subTest(key=key),self.assertRaises(AssertionError):
                previous_closeout_gate(row)

    def test_missing_or_duplicate_archive_does_not_satisfy_boundary(self):
        row=self.fixture();row['completed_unit_archives'].pop()
        with self.assertRaises(AssertionError):previous_closeout_gate(row)
        row=self.fixture();row['completed_unit_archives'][-1]=copy.deepcopy(row['completed_unit_archives'][0])
        with self.assertRaises(AssertionError):previous_closeout_gate(row)


if __name__=='__main__':unittest.main()
