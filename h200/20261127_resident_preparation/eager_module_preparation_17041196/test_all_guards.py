"""Retained CPU guards against the assembled unactivated source candidates."""
import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.insert(0, str(HERE / 'candidate'))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


if __name__ == '__main__':
    import native_finite_pair as pair
    import native_finite_campaign as campaign
    import h200_eager_native_capture as capture
    import h200_finite_dispatch as dispatch
    import h200_native_functional_campaign as functional
    import h200_nsight_toolchain as toolchain
    for value in (pair, campaign, capture, dispatch, functional, toolchain):
        assert Path(value.__file__).resolve().parent == HERE / 'candidate'
    profile = module('retained_profile', PREP / 'eager_worker_launcher_preparation_16951498/test_pair_profile.py')
    profile.module = pair
    lifecycle = module('retained_functional_lifecycle', REPO / 'scripts/test_h200_native_functional_campaign.py')
    tools = module('retained_toolchain', PREP / 'profiler_2026_preparation_17041196/test_toolchain.py')
    assert tools.pair is pair and tools.toolchain is toolchain
    callback_capture = module('retained_callback_capture', PREP / 'eager_worker_launcher_preparation_16951498/test_capture.py')
    callback_capture.module = capture
    with patch.dict(os.environ, CAPTURE_MODULE=str(HERE / 'candidate/h200_eager_native_capture.py')):
        entrypoint = module('retained_actual_entrypoint', PREP / 'eager_output_repair_17002482/test_entrypoint.py')
    assert Path(entrypoint.capture.__file__).resolve() == HERE / 'candidate/h200_eager_native_capture.py'
    reuse = module('retained_reference_and_publication', PREP / 'eager_worker_launcher_preparation_16951498/test_campaign.py')
    reuse.module = campaign
    ownership = module('retained_owner_dispatch', PREP / 'eager_owner_preparation_16951498/test_dispatch.py')
    ownership.module = dispatch
    original_frozen_files = ownership.Dispatch.frozen_files
    def complete_frozen_files(self):
        original_frozen_files(self)
        # Only fixture extension: the newly declared frozen profiler dependency.
        for folder in [self.repo / 'scripts'] + [Path(s['frozen_source_root']) / 'scripts' for s in self.sessions]:
            for name in ('h200_nsight_toolchain', 'h200_native_semantic_ranges', 'h200_finite_eager_semantics'):
                (folder / (name + '.py')).write_text('# CPU declared-helper fixture\n')
    ownership.Dispatch.frozen_files = complete_frozen_files

    class ExplicitDispatch(ownership.Dispatch):
        def test_semantic_scope_reaches_every_arm(self):
            with patch.dict(sys.modules, {'h200_priority_campaign':self.priority}):
                dispatch.execute_eager(self.root, self.bases, self.component, 10000, self.entry,
                    now=lambda:self.clock, semantic_protocol='native_finite_eager_module_NVTX_v1')
            self.assertEqual(len(self.calls), 3)
            self.assertTrue(all(a.finite_semantic_protocol == 'native_finite_eager_module_NVTX_v1' for a in self.calls))

        def test_profiler_snapshot_mismatch_rejects_before_entry(self):
            self.frozen_files()
            (Path(self.sessions[1]['frozen_source_root']) / 'scripts/h200_nsight_toolchain.py').write_text('# changed profiler source\n')
            with self.assertRaises(AssertionError):
                with dispatch.frozen_eager_entry(self.repo, self.bases, self.component):
                    self.fail('entered mismatched profiler snapshot')

        def test_profiler_import_state_restored(self):
            self.frozen_files()
            sentinel = object()
            with patch.dict(sys.modules, {'h200_nsight_toolchain':sentinel}):
                with dispatch.frozen_eager_entry(self.repo, self.bases, self.component):
                    self.assertIsNot(sys.modules['h200_nsight_toolchain'], sentinel)
                self.assertIs(sys.modules['h200_nsight_toolchain'], sentinel)

    semantic_lifecycle = module('semantic_capture_lifecycle', HERE / 'test_capture_lifecycle.py')
    protocol = module('semantic_protocol_guards', HERE / 'test_protocol.py')
    diagnostics = module('semantic_diagnostic_guards', HERE / 'test_diagnostics.py')
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(value) for value in
        (profile, lifecycle, tools, callback_capture, entrypoint, reuse, semantic_lifecycle, protocol, diagnostics))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(ExplicitDispatch))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
