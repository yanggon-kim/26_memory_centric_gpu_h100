"""CPU score semantics and request alignment; no GPU correctness claim."""
import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
import unittest

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
sys.path.insert(0, str(REPO / 'scripts'))
path = HERE / 'candidate/controlled_vllm_experiments.py'
spec = importlib.util.spec_from_file_location('score_candidate', path)
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)


class Scores(unittest.TestCase):
    def test_bounded_explicit_request_and_no_ordinary_change(self):
        self.assertIsNone(candidate.selected_raw_score_ids({}))
        ids = [8903, 101129]
        self.assertEqual(candidate.selected_raw_score_ids({'diagnostic_selected_token_logits': ids}), ids)
        for bad in ([], [True], [-1], [1, 1], list(range(17)), '8903'):
            with self.assertRaises(AssertionError):
                candidate.selected_raw_score_ids({'diagnostic_selected_token_logits': bad})
        for other in ({'diagnostic_logprobs': 2}, {'engine': {'logprobs_mode': 'raw_logprobs'}}):
            with self.assertRaises(AssertionError):
                candidate.selected_raw_score_ids(dict(other, diagnostic_selected_token_logits=ids))

    def fixture(self):
        sampling = Obj(logprob_token_ids=[8903, 101129])
        def request(token, score):
            return Obj(outputs=[Obj(token_ids=[token], logprobs=[{
                8903: Obj(logprob=score, rank=1), 101129: Obj(logprob=23.875, rank=1)}])])
        return sampling, {'a': request(8903, 23.875), 'b': request(101129, 24.0)}

    def test_raw_values_and_explicit_external_request_order(self):
        sampling, completed = self.fixture()
        result = candidate.selected_raw_score_records(sampling, completed, ['b', 'a'])
        self.assertEqual(result['score_semantics'], 'raw_logits')
        self.assertEqual(result['per_request_per_step'][0][0]['8903']['score'], 24.0)
        self.assertEqual(result['per_request_per_step'][1][0]['8903']['score'], 23.875)
        self.assertTrue(result['all_finite'])
        self.assertFalse(result['clean_timing_qualified'])

    def test_missing_selected_score_and_token_history_rejected(self):
        for wrong_length in (False, True):
            sampling, completed = self.fixture()
            if wrong_length:
                completed['a'].outputs[0].token_ids.append(8903)
            else:
                del completed['a'].outputs[0].logprobs[0][101129]
            with self.assertRaises(AssertionError):
                candidate.selected_raw_score_records(sampling, completed, ['a', 'b'])
        sampling, completed = self.fixture()
        with self.assertRaises(AssertionError):
            candidate.selected_raw_score_records(sampling, completed, ['a', 'a'])

    def test_nonfinite_score_is_retained_and_flagged(self):
        sampling, completed = self.fixture()
        completed['a'].outputs[0].logprobs[0][8903].logprob = float('nan')
        result = candidate.selected_raw_score_records(sampling, completed, ['a'])
        self.assertFalse(result['all_finite'])
        self.assertTrue(math.isnan(result['per_request_per_step'][0][0]['8903']['score']))


if __name__ == '__main__':
    unittest.main()
