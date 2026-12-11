"""CPU exact-input contracts; tokenizer fixtures do not validate model outputs."""
import copy
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
sys.path.insert(0, str(REPO / 'scripts'))
spec = importlib.util.spec_from_file_location('candidate_finite_refs', HERE / 'candidate/native_finite_references.py')
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)
from native_actor_inputs import MODEL, REVISION, CONFIG


class References(unittest.TestCase):
    def test_fixed_documents_pass_actual_stock_workload_parser(self):
        tree=ast.parse((REPO/'scripts/controlled_vllm_experiments.py').read_text())
        guards=[node for node in ast.walk(tree) if isinstance(node,ast.If) and ast.unparse(node.test)=="config.get('workload_file')"]
        self.assertEqual(len(guards),1)
        statements=guards[0].body[:4]
        self.assertIsInstance(statements[-1],ast.Assert)
        fragment=ast.fix_missing_locations(ast.Module(body=statements,type_ignores=[]))
        for i in (0,1):
            path=HERE/'inputs'/f'request{i}.json'
            namespace=dict(Path=Path,json=json,__file__=str(REPO/'scripts/controlled_vllm_experiments.py'),
                config=dict(workload_file=str(path)),pairs=[(1,4096)])
            exec(compile(fragment,'actual_stock_workload_parser','exec'),namespace)
            historical=HERE/'historical_inputs/version_before_stock_parser_repair'/f'request{i}.json'
            namespace['config']['workload_file']=str(historical)
            with self.assertRaises(AssertionError):exec(compile(fragment,'actual_stock_workload_parser','exec'),namespace)
            self.assertEqual(json.loads(path.read_text())['texts'],json.loads(historical.read_text())['texts'])

    def fixture(self, root):
        template = dict(model_id=MODEL, model_revision=REVISION, config_sha256=CONFIG,
            precision='BF16', seed=20261013, model_path='/CPU-fixture/' + REVISION,
            engine={})
        paths = []
        for i, text in enumerate(('alpha ' * 4096, 'bravo ' * 4096)):
            path = root / f'input{i}.json'
            path.write_text(json.dumps(dict(version='representative_text_v1', texts=[text])))
            paths.append(path)
        return template, paths

    def configs(self, template, paths):
        return candidate.eager_control_configs(template, [4096, 4096], 64, paths)

    def tokenizer(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens):
                assert add_special_tokens is False
                return [ord(c) for c in text]
        return Tokenizer()

    def test_same_context_complete_references_keep_legacy_configuration_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            template, paths = self.fixture(Path(tmp)); original = copy.deepcopy(template)
            configs = self.configs(template, paths)
            self.assertEqual(template, original)
            self.assertEqual(configs[0]['engine'], configs[1]['engine'])
            for config in configs:
                self.assertEqual(config['context_lengths'], [4096])
                self.assertEqual(config['generated_tokens'], 64)
                self.assertEqual(config['seed'], 20261013)
                self.assertEqual(config['precision'], 'BF16')
                self.assertTrue(config['engine']['enforce_eager'])
                self.assertEqual(config['engine']['max_num_seqs'], 1)
                self.assertEqual((config['warmup_trials'], config['trials']), (3, 3))
            self.assertEqual(candidate.reference_config(template, 4032)['engine']['max_num_seqs'], 8)

    def test_wrong_context_count_and_instrumented_reference_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            template, paths = self.fixture(Path(tmp))
            for contexts, count in (([4032, 4096], 64), ([4096, 4096], 63)):
                with self.assertRaises(AssertionError): candidate.eager_control_configs(template, contexts, count, paths)
            for extra in (dict(diagnostic_logprobs=0), dict(diagnostic_selected_token_logits=[42])):
                with self.assertRaises(AssertionError): self.configs(dict(template, **extra), paths)

    def test_duplicate_documents_and_wrong_version_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            template, paths = self.fixture(Path(tmp))
            with self.assertRaises(AssertionError): self.configs(template, [paths[0], paths[0]])
            paths[1].write_bytes(paths[0].read_bytes())
            with self.assertRaises(AssertionError): self.configs(template, paths)
            paths[1].write_text(json.dumps(dict(version='other', texts=['bravo ' * 4096])))
            with self.assertRaises(AssertionError): self.configs(template, paths)

    def test_complete_distinct_token_prefixes_are_materialized(self):
        with tempfile.TemporaryDirectory() as tmp:
            template, paths = self.fixture(Path(tmp))
            rows = candidate.preflight_eager_workloads(self.configs(template, paths), self.tokenizer())
            self.assertTrue(all(len(r['prompt_ids'][0]) == 4096 for r in rows))
            self.assertNotEqual(rows[0]['prompt_ids'], rows[1]['prompt_ids'])

    def test_short_or_identical_tokenized_prefixes_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); template, paths = self.fixture(root)
            paths[0].write_text(json.dumps(dict(version='representative_text_v1', texts=['short'])))
            with self.assertRaises(AssertionError): candidate.preflight_eager_workloads(self.configs(template, paths), self.tokenizer())
            for i, path in enumerate(paths):
                path.write_text(json.dumps(dict(version='representative_text_v1', texts=['same ' * 4096 + str(i)])))
            with self.assertRaises(AssertionError): candidate.preflight_eager_workloads(self.configs(template, paths), self.tokenizer())

    def test_changed_workload_rejected_after_config_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            template, paths = self.fixture(Path(tmp)); configs = self.configs(template, paths)
            paths[0].write_text(paths[0].read_text() + '\n')
            with self.assertRaises(AssertionError): candidate.preflight_eager_workloads(configs, self.tokenizer())

    def test_preflight_timeout_is_hidden_gpu_and_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); template, paths = self.fixture(root)
            def timed_out(command, **kwargs):
                self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
                self.assertEqual(kwargs['timeout'], 90)
                raise subprocess.TimeoutExpired(command, 90)
            with patch.object(subprocess, 'run', side_effect=timed_out):
                with self.assertRaises(subprocess.TimeoutExpired):
                    candidate.run_eager_preflight(root, self.configs(template, paths), '/CPU/python')
            receipt = json.loads((root / 'eager_preflight_process.json').read_text())
            self.assertFalse(receipt['GPU_execution'])
            self.assertIn('TimeoutExpired', receipt['error'])

    def test_preflight_nonzero_exit_is_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); template, paths = self.fixture(root)
            with patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess(['fixture'], 1)):
                with self.assertRaises(AssertionError): candidate.run_eager_preflight(root, self.configs(template, paths), '/CPU/python')
            receipt = json.loads((root / 'eager_preflight_process.json').read_text())
            self.assertEqual(receipt['returncode'], 1)


if __name__ == '__main__':
    unittest.main()
