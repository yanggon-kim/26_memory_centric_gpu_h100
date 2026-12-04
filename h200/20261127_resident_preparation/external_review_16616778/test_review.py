"""CPU terminal/source/completeness rejection contracts, no GPU evidence."""
import copy,importlib.util,json
from pathlib import Path
import unittest
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('R33_external_review',HERE/'review.py');review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)
class ReviewContracts(unittest.TestCase):
    def test_live_job_rejected_before_input_reads(self):
        with patch.object(review.subprocess,'check_output',return_value='16616778|RUNNING|0:0\n'),patch.object(review,'load',side_effect=RuntimeError('input read before terminal')) as load:
            with self.assertRaises(AssertionError):review.verify(Path('/unused'),'prefill_traffic')
            load.assert_not_called()
    def test_exact_single_terminal_parent_required(self):
        self.assertEqual(review.terminal_rows('16616778|COMPLETED|0:0\n')[1],'COMPLETED')
        for raw in ('16616778.batch|COMPLETED|0:0\n','16616778|PENDING|0:0\n','16616778|COMPLETED|0:0\n16616778|COMPLETED|0:0\n'):
            with self.assertRaises(AssertionError):review.terminal_rows(raw)
    def test_missing_pair_stays_partial_and_duplicate_rejected(self):
        rows=[dict(acquisition=a,condition=c) for a in range(3) for c in ('whole','chunk256')]
        self.assertTrue(review.complete_pairs(rows));self.assertFalse(review.complete_pairs(rows[:-1]))
        with self.assertRaises(AssertionError):review.complete_pairs(rows[:-1]+[rows[0]])
        with self.assertRaises(AssertionError):review.complete_pairs([dict(acquisition=0,condition='chunk1024')])
    def test_modified_source_epoch_rejected(self):
        declaration=review.load(review.PREP/'results/activation.json');actual=declaration['numerical_files'].copy()
        self.assertEqual(len(review.verify_declaration(declaration,actual)),322)
        actual[next(iter(actual))]='0'*64
        with self.assertRaises(AssertionError):review.verify_declaration(declaration,actual)
    def test_live_numerical_and_private_launch_files_remain_pinned(self):
        declaration=review.load(review.PREP/'results/activation.json')
        actual={str(p.relative_to(review.REPO)):review.digest(p) for folder in ('scripts','configs','patches') for p in (review.REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
        review.verify_declaration(declaration,actual)
        for name,expected in declaration['orchestration_files'].items():self.assertEqual(review.digest(review.PREP/name),expected)
if __name__=='__main__':unittest.main()
