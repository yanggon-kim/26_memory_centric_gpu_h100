"""Exercise the actual private main on a fresh directory, without CUDA execution."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.insert(0, str(HERE / 'candidate'))


def driver(budget):
    spec = importlib.util.spec_from_file_location('fresh_entry_' + str(budget), HERE / 'candidate' / f'prefill{budget}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FreshEntry(unittest.TestCase):
    def setUp(self):
        # Early-rejection tests import NVML but must never invoke it.
        self.nvml_import = patch.dict(sys.modules, {'pynvml': SimpleNamespace()})
        self.nvml_import.start()
        self.addCleanup(self.nvml_import.stop)

    def exercise(self, budget, inventory_status='complete', lifecycle='idle', capture_expected=True, preflight_ok=True):
        module = driver(budget)
        events = []
        with tempfile.TemporaryDirectory(prefix='h200_prefill_cache_recovery_', dir='/tmp') as temporary:
            root = Path(temporary)
            for folder in ['results/processes', 'logs', 'environment', 'analysis']:
                (root / folder).mkdir(parents=True, exist_ok=True)
            settings = dict(frozen_source_root=str(REPO), python='/cpu-fixture-python', cuda_home='/cuda',
                            gpu_uuid='GPU-owned', workspace=str(root),
                            flashinfer_cache_protocol='per_worker_node_local_flashinfer_v1',
                            flashinfer_workspace_base=str(root/'cache/flashinfer_base'), private_driver_sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest())
            (root / 'session.json').write_text(json.dumps(settings))
            self.assertFalse((root / 'results/current_process.json').exists())

            def verify():
                events.append('allocation')
                return dict(effective_launch_cutoff_unix_s=time.time() + 10000)

            def supervised_run(actual_root, label, command, timeout, gpu, env):
                self.assertEqual(actual_root, root)
                self.assertEqual(label, 'inventory')
                self.assertTrue(gpu)
                self.assertIn('--check-cuda', command)
                self.assertEqual(command[command.index('--gpu-uuid') + 1], 'GPU-owned')
                self.assertFalse((root / 'results/current_process.json').exists())
                events.append('supervised_inventory')
                (root / 'results/current_process.json').write_text(json.dumps(dict(status=lifecycle, last_attempt=label)))
                return dict(status=inventory_status)

            hs = SimpleNamespace(verify_allocation=verify, environment=lambda: {}, run=supervised_run)

            class Guard:
                def __init__(self, settings, output):
                    self.blocked = None
                def start(self):
                    events.append('guard_start')
                def close(self):
                    events.append('guard_close')

            class Publications:
                def __init__(self, repo, output):
                    pass
                def assert_stopped(self):
                    pass
                def snapshot_closed(self, output):
                    output.mkdir()
                    return output
                def publish(self, output, message):
                    events.append('publication')

            def build(worker):
                events.append('build_environment')
                self.assertFalse((root / 'results/current_process.json').exists())

            def preflight(worker):
                events.append('compiler_preflight')
                self.assertTrue(list((root/'results').glob('own_idle_*.json')))
                if not preflight_ok:
                    raise AssertionError('bounded compiler preflight rejected')

            def capture(worker, context):
                self.assertEqual(context, 1024)
                self.assertTrue(list((root / 'results').glob('own_idle_*.json')))
                events.append('capture')
                return dict(status='CPU_fixture_capture_entry_only', performance_qualified=False)

            nv = SimpleNamespace(nvmlInit=lambda: events.append('nvml_init'), nvmlShutdown=lambda: events.append('nvml_close'),
                                 nvmlDeviceGetHandleByUUID=lambda uuid: uuid,
                                 nvmlDeviceGetComputeRunningProcesses=lambda handle: [])
            with patch.dict(sys.modules, {'h200_session': hs, 'pynvml': nv}), \
                 patch('publication.Publications', Publications), patch('thermal_guard.Guard', Guard), \
                 patch('h200_resident_campaign.build_environment', build), patch.object(module, 'capture', capture), patch.object(module, 'compiler_preflight', preflight), \
                 patch.object(module, 'limitation', lambda *args: events.append('limitation')):
                if capture_expected:
                    module.main(root)
                else:
                    with self.assertRaises(AssertionError):
                        module.main(root)
            self.assertEqual('capture' in events, capture_expected)
            self.assertLess(events.index('guard_start'), events.index('supervised_inventory'))
            if capture_expected:
                self.assertLess(events.index('supervised_inventory'), events.index('nvml_init'))
                self.assertLess(events.index('nvml_close'), events.index('compiler_preflight'))
                self.assertLess(events.index('compiler_preflight'), events.index('capture'))
            self.assertIn('guard_close', events)
            return events

    def test_fresh_4096_main_establishes_lifecycle_through_inventory(self):
        self.exercise(4096)

    def test_failed_preflight_prevents_model_capture(self):
        events=self.exercise(4096, preflight_ok=False, capture_expected=False)
        self.assertIn('compiler_preflight', events)
        self.assertNotIn('capture', events)

    def test_inventory_failure_prevents_capture_both_drivers(self):
        for budget in [4096]:
            with self.subTest(budget=budget):
                events = self.exercise(budget, inventory_status='failed', capture_expected=False)
                self.assertNotIn('nvml_init', events)

    def test_nonidle_inventory_record_prevents_capture_both_drivers(self):
        # Test the unchanged predicate directly, without cleanup of a fake pid.
        for budget in [4096]:
            module = driver(budget)
            with tempfile.TemporaryDirectory(prefix='h200_prefill_cache_recovery_', dir='/tmp') as temporary:
                root = Path(temporary)
                (root / 'results').mkdir()
                (root / 'results/current_process.json').write_text('{"status":"running"}')
                with self.assertRaises(AssertionError):
                    module.own_idle(SimpleNamespace(root=root, uuid='GPU-owned'))

    def test_missing_record_is_still_rejected(self):
        for budget in [4096]:
            module = driver(budget)
            with tempfile.TemporaryDirectory(prefix='h200_prefill_cache_recovery_', dir='/tmp') as temporary:
                with self.assertRaises(FileNotFoundError):
                    module.own_idle(SimpleNamespace(root=Path(temporary), uuid='GPU-owned'))

    def test_live_prior_group_and_device_process_are_still_rejected(self):
        for budget in [4096]:
            module = driver(budget)
            with tempfile.TemporaryDirectory(prefix='h200_prefill_cache_recovery_', dir='/tmp') as temporary:
                root = Path(temporary)
                (root / 'results/processes').mkdir(parents=True)
                (root / 'results/current_process.json').write_text('{"status":"idle"}')
                record = root / 'results/processes/prior.json'
                record.write_text('{"pid":12345}')
                with patch('h200_process_group.members', return_value=[12345]):
                    with self.assertRaises(AssertionError):
                        module.own_idle(SimpleNamespace(root=root, uuid='GPU-owned'))
                record.unlink()
                shutdown = []
                nv = SimpleNamespace(nvmlInit=lambda: None, nvmlShutdown=lambda: shutdown.append(True),
                                     nvmlDeviceGetHandleByUUID=lambda uuid: uuid,
                                     nvmlDeviceGetComputeRunningProcesses=lambda handle: [SimpleNamespace(pid=321)])
                with patch.dict(sys.modules, {'pynvml': nv}):
                    with self.assertRaises(AssertionError):
                        module.own_idle(SimpleNamespace(root=root, uuid='GPU-owned'))
                self.assertEqual(shutdown, [True])
                self.assertFalse(list((root / 'results').glob('own_idle_*.json')))


if __name__ == '__main__':
    unittest.main(verbosity=2)
