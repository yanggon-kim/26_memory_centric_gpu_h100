"""A successful pilot does not substitute for terminal sealed previous evidence."""
import copy
import json
from pathlib import Path
import unittest
from submit import previous_closeout_gate

HERE=Path(__file__).resolve().parent
PREP=HERE.parent.parent

class Previous(unittest.TestCase):
    def fixture(self):
        root=PREP/'allocation_closeout_16775102/results'
        return json.loads((root/'closeout.json').read_text()),json.loads((root/'partial_terminal_check.json').read_text())
    def test_actual_R40_partial_scope_has_six_closed_archives(self):
        closed,terminal=self.fixture();self.assertEqual(len(previous_closeout_gate(closed,terminal)),6)
        self.assertFalse(closed['full_campaign_complete'])
    def test_missing_or_duplicate_archive_and_unsealed_source_rejected(self):
        for change in [lambda d:d.update(source_epoch_sealed=False),
                       lambda d:d.update(all_six_archives_verified=False),
                       lambda d:d.update(completed_unit_archives=d['completed_unit_archives'][:2]),
                       lambda d:d['completed_unit_archives'].__setitem__(0,d['completed_unit_archives'][1])]:
            closed,terminal=self.fixture();change(closed)
            with self.assertRaises(AssertionError):previous_closeout_gate(closed,terminal)
    def test_wrong_previous_job_or_nonterminal_proof_rejected(self):
        closed,terminal=self.fixture()
        for changed in [dict(terminal,job_id='16710860'),dict(terminal,status='RUNNING')]:
            with self.assertRaises(AssertionError):previous_closeout_gate(closed,changed)

class Promoted(unittest.TestCase):
    def test_all_six_numeric_modules_match_candidate_bytes(self):
        repo=next(p for p in HERE.parents if (p/'.git').is_dir())
        for name in ('model_prefill_condition.py','h200_model_prefill_clock.py','model_clock_case.py',
                     'h200_prefill_budget_resident.py','h200_prefill_budget_replay.py','h200_prefill_budget_replay_review.py','h200_process_group.py','h200_startup_diagnostic.py'):
            self.assertEqual((HERE/name).read_bytes(),(repo/'scripts'/name).read_bytes())

if __name__=='__main__':unittest.main()
