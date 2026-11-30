"""CPU adversarial contracts for the deferred classification repair."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]/'scripts'))
spec = importlib.util.spec_from_file_location('candidate_controlled', ROOT/'candidate/controlled_vllm_experiments.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
from software_decode_experiments import digest


class Validation(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        outputs = [[3, 4]]
        trial = {'output_ids': outputs, 'output_sha256': digest(outputs),
                 'prefill_barrier': {'passed': True, 'request_count': 1,
                     'output_token_counts': {'rid': 1}, 'cache_hits': {'rid': 0},
                     'finished': {'rid': False}},
                 'decode_iterations': 1, 'timed_generated_tokens': 1,
                 'cuda_event_ms': 1., 'wall_ms': 1000., 'tokens_per_s': 1.}
        case = {'batch_size': 1, 'context_length': 1, 'generated_tokens': 2,
                'prompt_ids': [[2]], 'prompt_sha256': digest([[2]]),
                'output_digests_identical': True,
                'warmup_output_sha256': [digest(outputs)]*3,
                'trials': [copy.deepcopy(trial) for _ in range(3)]}
        self.run = {'status': 'complete', 'classification': 'measured-real-GPU-instrumented',
                    'baseline_comparison_eligible': False,
                    'experimental_scope': 'finite open-loop instrumented policy capture; CPU fixture',
                    'engine_client_class': 'InprocClient',
                    'engine_settings': {'async_scheduling': False, 'distributed_executor_backend': 'uni'},
                    'environment': {'VLLM_ENABLE_V1_MULTIPROCESSING': '0'},
                    'config': {'warmup_trials': 3, 'trials': 3}, 'mode': 'timing',
                    'selected_cases': [{k: case[k] for k in ('batch_size','context_length','generated_tokens')}],
                    'cases': [case]}
        rows = []
        for phase in ('warmup', 'functional'):
            for trial_number in range(3):
                for policy in ('whole_separate','chunked_separate','chunked_mixed'):
                    path = self.root/f'{phase}{trial_number}_{policy}.json'
                    record = {'classification': 'measured-real-GPU-instrumented',
                              'clean_serving_qualified': False,
                              'status': 'finite_trace_exact_outputs_and_composition_passed',
                              'trace': {'sha256': f'trace{trial_number}'}}
                    path.write_text(json.dumps(record))
                    rows.append({'phase': phase, 'trial': trial_number, 'policy': policy,
                                 'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                 'status': record['status'], 'trace_sha256': record['trace']['sha256']})
        self.manifest = {'protocol': 'finite_open_loop_policy_v2',
                         'status': 'captured_pending_CPU_and_intrusion_review',
                         'quantitative_qualified': False, 'pilot': True, 'captures': rows}

    def write(self):
        (self.root/'run.json').write_text(json.dumps(self.run))
        (self.root/'serving_load.json').write_text(json.dumps(self.manifest))

    def test_explicit_instrumented_path_passes_but_default_rejects(self):
        self.write()
        self.assertEqual(module.validate_instrumented_serving(self.root), 1)
        with self.assertRaises(AssertionError): module.validate(self.root)

    def test_default_clean_path_stays_valid_and_instrumented_rejects_clean(self):
        self.run['classification'] = 'measured-real-GPU'
        self.write()
        self.assertEqual(module.validate(self.root), 1)
        with self.assertRaises(AssertionError): module.validate_instrumented_serving(self.root)

    def test_rejects_eligibility_or_quantitative_promotion(self):
        self.run['baseline_comparison_eligible'] = True
        self.write()
        with self.assertRaises(AssertionError): module.validate_instrumented_serving(self.root)
        self.run['baseline_comparison_eligible'] = False
        self.manifest['quantitative_qualified'] = True
        self.write()
        with self.assertRaises(AssertionError): module.validate_instrumented_serving(self.root)

    def test_rejects_missing_and_duplicate_policy_trials(self):
        last = self.manifest['captures'].pop()
        self.write()
        with self.assertRaises(AssertionError): module.validate_instrumented_serving(self.root)
        self.manifest['captures'].append(copy.deepcopy(self.manifest['captures'][0]))
        self.write()
        with self.assertRaises(AssertionError): module.validate_instrumented_serving(self.root)

    def test_rejects_modified_trace_bytes(self):
        Path(self.manifest['captures'][0]['path']).write_text('{}')
        self.write()
        with self.assertRaises(AssertionError): module.validate_instrumented_serving(self.root)

    def test_rejects_clean_label_even_with_matching_hash(self):
        row = self.manifest['captures'][0]; path = Path(row['path'])
        data = json.loads(path.read_text()); data['classification'] = 'measured-real-GPU'
        path.write_text(json.dumps(data)); row['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.write()
        with self.assertRaises(AssertionError): module.validate_instrumented_serving(self.root)

    def test_shared_numerical_gates_still_reject_invalid_outputs_and_barrier(self):
        original = copy.deepcopy(self.run)
        for mutation in ('barrier', 'hash', 'shape', 'count', 'prompt', 'duration'):
            with self.subTest(mutation=mutation):
                self.run = copy.deepcopy(original); trial = self.run['cases'][0]['trials'][0]
                if mutation == 'barrier': trial['prefill_barrier']['cache_hits']['rid'] = 1
                elif mutation == 'hash': trial['output_sha256'] = 'bad'
                elif mutation == 'shape': trial['output_ids'] = [[3]]
                elif mutation == 'count': trial['timed_generated_tokens'] = 99
                elif mutation == 'prompt': self.run['cases'][0]['prompt_sha256'] = 'bad'
                else: trial['wall_ms'] = float('nan')
                self.write()
                with self.assertRaises(AssertionError): module.validate_instrumented_serving(self.root)


if __name__ == '__main__': unittest.main()
