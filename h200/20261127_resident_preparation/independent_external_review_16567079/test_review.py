"""Terminal/source refusal contracts; no GPU or current-run writes."""
import hashlib
import json
import unittest
from unittest.mock import patch
import review


class Parent(unittest.TestCase):
    def test_requires_exact_terminal_parent(self):
        self.assertEqual(review.terminal_rows('16567079|COMPLETED|0:0\n')[1], 'COMPLETED')
        for raw in ['16567079|RUNNING|0:0\n', '16567079.batch|COMPLETED|0:0\n',
                    '16530714|COMPLETED|0:0\n', '', '16567079|FAILED|1:0\n16567079|COMPLETED|0:0\n']:
            with self.assertRaises(AssertionError): review.terminal_rows(raw)

    def test_running_parent_refuses_before_run_file_access(self):
        with patch.object(review.subprocess, 'check_output', return_value='16567079|RUNNING|0:0\n'):
            with patch.object(review, 'load', side_effect=RuntimeError('run must not be read')):
                with self.assertRaises(AssertionError): review.verify(review.Path('/missing'), 'serving')


class Source(unittest.TestCase):
    def test_exact_complete_map_required(self):
        files = {'scripts/fixture.py': 'a'}
        identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        declaration = dict(numerical_identity=identity, numerical_files=files)
        with patch.object(review, 'NUM', identity):
            self.assertEqual(review.verify_declaration(declaration, files), files)
            for changed in [{}, {'scripts/fixture.py':'b'}, dict(files, extra='c')]:
                with self.assertRaises(AssertionError): review.verify_declaration(declaration, changed)
            with self.assertRaises(AssertionError):
                review.verify_declaration(dict(declaration, numerical_identity='wrong'), files)


class Thermal(unittest.TestCase):
    def test_requires_completed_own_case_and_own_positive_thermal_guard(self):
        row = dict(gpu_uuid='own', passed=True, blocked=None)
        outcome = dict(children=[dict(kind='serving', exit_code=0)],
                       thermal_qualification=[row], safe_to_archive=True)
        self.assertEqual(review.thermal_parent(outcome, 'serving', 'own'), row)
        for changed in [dict(outcome, safe_to_archive=False),
                        dict(outcome, children=[dict(kind='serving', exit_code=1)]),
                        dict(outcome, thermal_qualification=[dict(row, passed=False)]),
                        dict(outcome, thermal_qualification=[dict(row, gpu_uuid='other')])]:
            with self.assertRaises(AssertionError): review.thermal_parent(changed, 'serving', 'own')


if __name__ == '__main__': unittest.main()
