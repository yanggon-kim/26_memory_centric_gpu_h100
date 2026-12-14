"""CPU guards for the next private owner; no activation, submission or CUDA."""
import copy
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
sys.path.insert(0, str(HERE / 'candidate'))
sys.path.insert(0, str(REPO / 'scripts'))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


owner = module('next_physical_owner', HERE / 'candidate/allocation_entrypoint.py')


class OwnerGuards(unittest.TestCase):
    def fields(self):
        return dict(JobId='1234', JobState='RUNNING', UserId='jkim4112(3449576)', NodeList='node',
                    AllocTRES='cpu=16,gres/gpu=2,gres/gpu:h200=2', EndTime='2030-01-01T02:00:00')

    def now(self):
        return dt.datetime.fromisoformat('2030-01-01T00:00:00').timestamp()

    def test_owned_two_gpu_allocation_with_twenty_minute_reserve(self):
        self.assertEqual(owner.allocation_gate(self.fields(), '1234', 'node.domain', 3449576, self.now()),
                         dt.datetime.fromisoformat('2030-01-01T02:00:00').timestamp())

    def test_foreign_job_node_uid_or_state_rejected(self):
        for key, value in [('JobId', 'other'), ('NodeList', 'other'), ('UserId', 'other(1)'), ('JobState', 'PENDING')]:
            with self.subTest(key=key):
                fields = self.fields()
                fields[key] = value
                with self.assertRaises(AssertionError):
                    owner.allocation_gate(fields, '1234', 'node.domain', 3449576, self.now())

    def test_wrong_gpu_counts_and_short_budget_rejected(self):
        for tres in ['gres/gpu=1,gres/gpu:h200=1', 'gres/gpu=4,gres/gpu:h200=4', 'gres/gpu=2,gres/gpu:h200=1']:
            fields = self.fields()
            fields['AllocTRES'] = tres
            with self.assertRaises(AssertionError):
                owner.allocation_gate(fields, '1234', 'node.domain', 3449576, self.now())
        fields = self.fields()
        fields['EndTime'] = '2030-01-01T01:19:59'
        with self.assertRaises(AssertionError):
            owner.allocation_gate(fields, '1234', 'node.domain', 3449576, self.now())

    def test_fixed_two_independent_three_pair_controls(self):
        plan = owner.case_plan(['GPU-A', 'GPU-B'])
        self.assertEqual([(p['context'], p['budget'], p['gpu_uuid'], p['acquisitions']) for p in plan],
                         [(1024, 1024, 'GPU-A', 3), (1024, 4096, 'GPU-B', 3)])
        self.assertEqual([p['conditions'] for p in plan], [['whole', 'chunk1024'], ['whole', 'chunk4096']])
        for uuids in [[], ['GPU-A'], ['GPU-A', 'GPU-A'], ['GPU-A', 'GPU-B', 'GPU-C']]:
            with self.assertRaises(AssertionError):
                owner.case_plan(uuids)

    def test_exact_selected_counter_commands_and_reader_routes(self):
        worker = SimpleNamespace(cuda=Path('/cuda'), py='/python', script=Path('/frozen/scripts'), uuid='GPU-A')
        for budget, stem in [(1024, 'budget'), (4096, 'budget4096')]:
            driver = module('next_physical_case_' + str(budget), HERE / ('candidate/prefill' + str(budget) + '.py'))
            command = list(map(str, driver.counter_command(worker, 'config', 'output', 'report', 2, 'chunk' + str(budget))))
            self.assertIn('/frozen/scripts/h200_prefill_' + stem + '_replay.py', command)
            self.assertEqual(command[command.index('--replay-mode') + 1], 'app-range')
            self.assertEqual(command[command.index('--clock-control') + 1], 'none')
            self.assertEqual(command[command.index('--cache-control') + 1], 'none')
            self.assertIn('--selected-condition-only', command)
            self.assertEqual(command[command.index('--metrics') + 1],
                             'dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,lts__t_bytes.sum')
            self.assertEqual(driver.qualify.__module__, 'h200_prefill_' + stem + '_replay_review')
            with self.assertRaises(AssertionError):
                driver.counter_command(worker, 'config', 'output', 'report', 3, 'whole')
            with self.assertRaises(AssertionError):
                driver.counter_command(worker, 'config', 'output', 'report', 0, 'chunk256')

    def test_actual_four_extension_source_shadow_and_mutations(self):
        declaration = json.loads((REPO / 'h200/20261127_resident_preparation/source_epoch_preservation_aa7f_17093091/results/activation.json').read_text())
        private = {str(p.relative_to(HERE / 'candidate')): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (HERE / 'candidate').glob('*') if p.suffix in ('.py', '.sh')}
        self.assertEqual(len(private), 6)
        with tempfile.TemporaryDirectory() as temporary:
            shadow = Path(temporary)
            files = {}
            for name in declaration['numerical_files']:
                candidate = HERE / 'numerical' / Path(name).name
                source = candidate if candidate.exists() else REPO / name
                target = shadow / name
                target.parent.mkdir(parents=True, exist_ok=True)
                data = source.read_bytes()
                target.write_bytes(data)
                files[name] = hashlib.sha256(data).hexdigest()
            identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
            proposed = dict(status='activated_for_future_submission', preceding_job='17123781', numerical_files=files,
                            numerical_identity=identity, orchestration_files=private)
            with patch.object(owner, 'REPO', shadow):
                self.assertEqual(owner.source_gate(proposed), identity)
                for field in ('numerical_files', 'orchestration_files'):
                    bad = copy.deepcopy(proposed)
                    key = next(iter(bad[field]))
                    bad[field][key] = 'changed'
                    with self.assertRaises(AssertionError):
                        owner.source_gate(bad)
                for field, value in [('status', 'proposal_only'), ('preceding_job', 'other'), ('numerical_identity', 'other')]:
                    bad = dict(proposed, **{field: value})
                    with self.assertRaises(AssertionError):
                        owner.source_gate(bad)
                (shadow / next(iter(files))).write_text('mutation')
                with self.assertRaises(AssertionError):
                    owner.source_gate(proposed)


if __name__ == '__main__':
    unittest.main()
