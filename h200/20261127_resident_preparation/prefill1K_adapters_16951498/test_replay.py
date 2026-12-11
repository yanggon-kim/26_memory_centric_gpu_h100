"""CPU protocol rejection cases; never a GPU correctness certificate."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
sys.path.insert(0, str(REPO / 'scripts'))
from h200_priority_campaign import write


def module(name):
    path = HERE / 'candidate' / (name + '.py')
    spec = importlib.util.spec_from_file_location('candidate_' + name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    assert Path(result.__file__).resolve() == path.resolve()
    return result


class OneKReplay(unittest.TestCase):
    def fixture(self, base, budget):
        condition = 'chunk' + str(budget)
        protocol = 'resident_prefill_budget' + ('4096' if budget == 4096 else '') + '_selected_v1'
        out = base / 'pass000'
        p = out / condition
        prefill = dict(input_prompt_tokens=1024, first_selected_tokens=1,
            actual_prefill_steps=1, whole=False, token_budget=budget,
            scheduler_rows=[dict(composition='prefill_only', any_preempted_request=False,
                post_prompt_input_queries=0, requests=[dict(computed_tokens_before_step=0,
                    original_prompt_tokens=1024, prompt_input_queries=1024)])])
        trial = dict(output_ids=[[42] * 64], decode_iterations=63,
            prefill_barrier={'passed': True}, prefill_and_first_token=prefill)
        native = dict(status='complete', hardware={'uuid': 'GPU-CPU-fixture'},
            config=dict(model_id='fixture', model_revision='fixture', precision='BF16',
                seed=20261013, generated_tokens=64), prefill_protocol={'version': protocol},
            cases=[dict(batch_size=1, context_length=1024, generated_tokens=64,
                prompt_ids=[[7] * 1024], prompt_sha256='fixture',
                warmup_output_ids=[[[42] * 64]] * 3,
                trials=[copy.deepcopy(trial) for _ in range(3)], output_digests_identical=True)])
        manifest = dict(status='complete', protocol=protocol, selected_condition_only=True,
            profile_condition=condition, condition_order=[condition],
            conditions={condition: dict(status='complete', budget=budget, whole=False,
                warmups=[1] * 3, trials=[1] * 3)})
        write(base / 'pass000.json', dict(status='complete', output=str(out),
            profile_condition=condition, selected_condition_only=True))
        write(out / 'prefill_resident.json', manifest)
        write(p / 'run.json', native)
        write(p / 'prefill_interval_output.json', dict(prefix=condition + '_measured0',
            prefill=prefill, first_selected_ids=[[42]]))
        return native, out, condition

    def reader(self, budget):
        stem = 'h200_prefill_budget' + ('4096' if budget == 4096 else '')
        return module(stem + '_replay_review').qualify

    def test_selected_1K_controls_require_declared_profiler_history(self):
        for budget in (1024, 4096):
            native = module('h200_prefill_budget' + ('4096' if budget == 4096 else '') + '_resident')
            condition = 'chunk' + str(budget)
            with self.subTest(budget=budget):
                self.assertEqual(native.condition_plan(1024, True, condition, True, True),
                    [(condition, budget, False)])
                with self.assertRaises(AssertionError):
                    native.condition_plan(1024, True, condition, True, False)
                with self.assertRaises(AssertionError):
                    native.condition_plan(32768, True, condition, True, True)

    def test_one_step_equal_or_larger_budget_accepts_full64_fixture(self):
        for budget in (1024, 4096):
            with self.subTest(budget=budget), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                native, out, condition = self.fixture(base, budget)
                self.assertTrue(self.reader(budget)(base, native, condition, 'GPU-CPU-fixture')['passed'])

    def test_incomplete_prefix_and_duplicate_scheduling_rejected(self):
        for budget in (1024, 4096):
            for duplicate in (False, True):
                with self.subTest(budget=budget, duplicate=duplicate), tempfile.TemporaryDirectory() as tmp:
                    base = Path(tmp)
                    native, out, condition = self.fixture(base, budget)
                    expected = copy.deepcopy(native)
                    prefill = native['cases'][0]['trials'][0]['prefill_and_first_token']
                    if duplicate:
                        prefill['actual_prefill_steps'] = 2
                        prefill['scheduler_rows'] *= 2
                    else:
                        prefill['scheduler_rows'][0]['requests'][0]['prompt_input_queries'] = 512
                    write(out / condition / 'run.json', native)
                    write(out / condition / 'prefill_interval_output.json',
                        dict(prefix=condition + '_measured0', prefill=prefill, first_selected_ids=[[42]]))
                    self.assertFalse(self.reader(budget)(base, expected, condition, 'GPU-CPU-fixture')['passed'])

    def test_wrong_first_token_and_missing_repetitions_rejected(self):
        for budget in (1024, 4096):
            for wrong_token in (False, True):
                with self.subTest(budget=budget, wrong_token=wrong_token), tempfile.TemporaryDirectory() as tmp:
                    base = Path(tmp)
                    native, out, condition = self.fixture(base, budget)
                    if wrong_token:
                        p = out / condition / 'prefill_interval_output.json'
                        d = json.loads(p.read_text()); d['first_selected_ids'] = [[43]]
                    else:
                        p = out / 'prefill_resident.json'
                        d = json.loads(p.read_text()); d['conditions'][condition]['trials'] = [1]
                    write(p, d)
                    self.assertFalse(self.reader(budget)(base, native, condition, 'GPU-CPU-fixture')['passed'])

    def test_unknown_replay_directory_rejected(self):
        for budget in (1024, 4096):
            with self.subTest(budget=budget), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                native, out, condition = self.fixture(base, budget)
                (base / 'pass001').mkdir()
                proof = self.reader(budget)(base, native, condition, 'GPU-CPU-fixture')
                self.assertFalse(proof['passed'])
                self.assertEqual(proof['unpublished_directories'], ['pass001'])


if __name__ == '__main__':
    unittest.main()
