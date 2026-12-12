"""Run retained failure/cleanup fixtures against the actual caller candidates."""
import importlib.util
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.insert(0, str(HERE / 'candidate'))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


if __name__ == '__main__':
    import native_finite_pair
    import h200_native_functional_campaign
    assert Path(native_finite_pair.__file__).resolve().parent == HERE / 'candidate'
    assert Path(h200_native_functional_campaign.__file__).resolve().parent == HERE / 'candidate'
    profile = module('retained_profile_tests', HERE.parent / 'eager_worker_launcher_preparation_16951498/test_pair_profile.py')
    profile.module = native_finite_pair
    lifecycle = module('retained_lifecycle_tests', REPO / 'scripts/test_h200_native_functional_campaign.py')
    admission = module('new_toolchain_tests', HERE / 'test_toolchain.py')
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(value)
                               for value in (profile, lifecycle, admission))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
