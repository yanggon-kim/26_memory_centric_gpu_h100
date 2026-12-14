"""CPU rejection checks; historical records are fixtures, not new GPU evidence."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('new_independent1K_reader', HERE / 'read_physical.py')
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


class Contracts(unittest.TestCase):
    def test_terminal_gate_runs_before_any_case_read(self):
        names = [R.JOB, R.JOB + '.batch', R.JOB + '.extern', R.JOB + '.0']
        terminal = '\n'.join(n + '|COMPLETED|0:0' for n in names)
        with patch.object(R.contracts.subprocess, 'check_output', return_value=terminal), patch.object(
                R, 'review_terminal', return_value='admitted') as read:
            self.assertEqual(R.review(Path('/not-read-in-this-test'), 1024), 'admitted')
            read.assert_called_once()
        for raw in [terminal.replace('COMPLETED', 'RUNNING', 1), terminal.rsplit('\n', 1)[0],
                    terminal + '\n' + terminal.splitlines()[0], R.JOB + '|PENDING|0:0']:
            with self.subTest(raw=raw), patch.object(R.contracts.subprocess, 'check_output', return_value=raw), patch.object(
                    R, 'review_terminal', side_effect=AssertionError('case must not be read')) as read:
                with self.assertRaises(AssertionError):
                    R.review(Path('/not-a-run'), 4096)
                read.assert_not_called()

    def test_all_three_pairs_and_only_declared_conditions(self):
        for budget in (1024, 4096):
            rows = [dict(acquisition=a, condition=c) for a in range(3) for c in R.conditions(budget)]
            self.assertTrue(R.complete_pairs(rows, budget))
            self.assertFalse(R.complete_pairs(rows[:-1], budget))
            for bad in [rows + [rows[0]], [dict(acquisition=True, condition='whole')],
                        [dict(acquisition=3, condition='whole')], [dict(acquisition=0, condition='chunk256')]]:
                with self.assertRaises(AssertionError):
                    R.complete_pairs(bad, budget)
        with self.assertRaises(AssertionError):
            R.conditions(256)

    def test_exact_source_and_private_epoch(self):
        declaration = json.loads(R.DECLARATION.read_text())
        self.assertEqual(R.source_contract(declaration, declaration['numerical_files'], declaration['orchestration_files']), R.NUM)
        for key, value in [('preceding_job', 'other'), ('status', 'proposal_only'), ('numerical_identity', 'other')]:
            bad = dict(declaration, **{key: value})
            with self.assertRaises(AssertionError):
                R.source_contract(bad, bad['numerical_files'], bad['orchestration_files'])
        for field in ('numerical_files', 'orchestration_files'):
            bad = copy.deepcopy(declaration)
            bad[field][next(iter(bad[field]))] = 'forged'
            with self.assertRaises(AssertionError):
                R.source_contract(bad, bad['numerical_files'], bad['orchestration_files'])

    def test_counter_command_scope(self):
        session = dict(cuda_home='/cuda', python='/python', frozen_source_root='/frozen', gpu_uuid='GPU-owned')
        for budget, stem in [(1024, 'budget'), (4096, 'budget4096')]:
            command = R.counter_command(session, Path('/root'), 'label', '/config', 2, 'chunk' + str(budget), budget)
            self.assertIn('/frozen/scripts/h200_prefill_' + stem + '_replay.py', command)
            self.assertEqual(command[command.index('--gpu-uuid') + 1], 'GPU-owned')
            self.assertEqual(command[command.index('--replay-mode') + 1], 'app-range')
            self.assertEqual(command[command.index('--clock-control') + 1], 'none')
            self.assertEqual(command[command.index('--cache-control') + 1], 'none')
            self.assertIn('--selected-condition-only', command)
            with self.assertRaises(AssertionError):
                R.counter_command(session, Path('/root'), 'label', '/config', 0, 'chunk256', budget)

    def historical_reference(self):
        root = R.REPO / 'h200/20261213_job17073275_native_functional_c4096_eagerref_finite_eager_workers_prefill1K256'
        source = json.loads((root / 'runs/P4a_prefill_c1024_smoke/run.json').read_text())
        hf = json.loads((root / 'results/P4a_prefill_c1024_smoke_hf.json').read_text())
        files = json.loads(R.DECLARATION.read_text())['numerical_files']
        return source, hf, files

    def test_full64_reference_uses_real_closed_record_as_fixture(self):
        self.assertTrue(R.reference_outputs(*self.historical_reference()))

    def test_short_outputs_or_repetitions_or_wrong_layer_count_rejected(self):
        source, hf, files = self.historical_reference()
        for mutate in [lambda d: d['cases'][0]['trials'].pop(),
                       lambda d: d['cases'][0]['trials'][0]['output_ids'][0].pop(),
                       lambda d: d['config']['layout'].update(num_hidden_layers=63),
                       lambda d: d['config'].update(seed=1)]:
            bad = copy.deepcopy(source)
            mutate(bad)
            with self.assertRaises(AssertionError):
                R.reference_outputs(bad, hf, files)

    def test_unchanged_static_cache_and_exact_outputs_required(self):
        source, hf, files = self.historical_reference()
        for mutate in [lambda d: d['static_cache_gate'].update(adapter_sha256='other'),
                       lambda d: d['static_cache_gate']['trials'].pop(),
                       lambda d: d['static_cache_gate']['trials'][0].update(cache_length=1086),
                       lambda d: d['trials'][0]['output_ids'][0].__setitem__(0, 999)]:
            bad = copy.deepcopy(hf)
            mutate(bad)
            with self.assertRaises(AssertionError):
                R.reference_outputs(source, bad, files)

    def test_finite_positive_physical_values_only(self):
        values = {'range': {'dram__bytes_read.sum': 100, 'dram__bytes_write.sum': 10,
                            'lts__t_bytes.sum': 200, 'gpu__time_duration.sum': 1000}}
        self.assertTrue(R.shared.positive_metrics(values))
        for key, value in [('dram__bytes_read.sum', 0), ('dram__bytes_write.sum', -1),
                           ('lts__t_bytes.sum', float('nan')), ('gpu__time_duration.sum', 0)]:
            bad = copy.deepcopy(values)
            bad['range'][key] = value
            with self.assertRaises(AssertionError):
                R.shared.positive_metrics(bad)

    def test_cpu_import_must_be_closed_source_bound_and_cpu_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / 'import.log'
            log.write_text('retained CPU report output\n')
            command = ['/ncu', '--import', '/report', '--csv']
            record = dict(status='complete', returncode=0, GPU_execution=False, command=command,
                          private_driver_sha256='driver', cleanup=dict(cleanup_complete=True, remaining_live_pids=[]),
                          log_sha256=R.sha(log))
            self.assertTrue(R.shared.private_import(record, command, log, 'driver'))
            for change in [dict(GPU_execution=True), dict(returncode=1), dict(private_driver_sha256='other'),
                           dict(cleanup=dict(cleanup_complete=False, remaining_live_pids=[123]))]:
                with self.assertRaises(AssertionError):
                    R.shared.private_import(dict(record, **change), command, log, 'driver')

    def test_closed_publisher_prefix_and_final_receipt_with_real_fixture(self):
        coordinator = R.REPO / 'h200/20261213_job17073275_native_functional_c4096_eagerref_finite_eager_workers_prefill1K256'
        outcome = json.loads((coordinator / 'results/worker_outcome.json').read_text())
        seen = []
        result = R.publication_closure(coordinator, outcome, R.retained.Inputs(), seen.append,
                                       'closed_publication_evidence', None)
        self.assertTrue(result['later_final_publisher'])
        self.assertEqual(len(seen), result['publishers'] + 1)

    def test_registered_dependencies_unchanged(self):
        self.assertTrue(R.dependencies())
        self.assertTrue(R.contracts.closed_monitor.__code__.co_filename.endswith('outer_forward_review_preparation_17061439/contracts.py'))


if __name__ == '__main__':
    unittest.main()
