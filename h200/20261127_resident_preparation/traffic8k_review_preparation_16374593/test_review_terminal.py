from pathlib import Path
import json
import unittest
from unittest.mock import patch
from review_terminal import review,REPO,parse_csv


class TerminalReader(unittest.TestCase):
    def test_live_step_is_refused_before_reading_any_case(self):
        with patch('review_terminal.subprocess.check_output',return_value='16374593.2|RUNNING|0:0|Unknown\n'):
            with self.assertRaisesRegex(AssertionError,'terminal0:0'):review(Path('/never_read'),'16374593.2')

    def test_another_completed_step_cannot_authorize_this_review(self):
        with patch('review_terminal.subprocess.check_output',return_value='16374593.1|COMPLETED|0:0|2026-11-30T06:00:00\n'):
            with self.assertRaisesRegex(AssertionError,'terminal0:0'):review(Path('/never_read'),'16374593.2')

    def test_retained8Kraw_base_units_reproduce_original_physical_counts(self):
        root=REPO/'h200/20261127_resident_preparation/traffic8k_capture_16364945'
        counter=json.loads((root/'results/P2a_graph_b1_c8192_a0.json').read_text())
        parsed=parse_csv((root/'logs/P2a_graph_b1_c8192_a0_import.log').read_text(),include_l2=True)
        self.assertEqual(parsed,counter['ranges'])
        metrics=next(iter(parsed.values()))
        self.assertEqual(metrics['dram__bytes_read.sum'],198465770240)
        self.assertEqual(metrics['dram__bytes_write.sum'],154538496)
        self.assertEqual(metrics['lts__t_bytes.sum'],305841713472)


if __name__=='__main__':unittest.main(verbosity=2)
