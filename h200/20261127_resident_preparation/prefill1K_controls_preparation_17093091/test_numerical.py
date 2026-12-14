"""Reuse the original rejection fixtures against the exact new numerical copies."""
import hashlib
import importlib.util
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / 'prefill1K_adapters_16951498/test_replay.py'


def module(name):
    path = HERE / 'numerical' / (name + '.py')
    assert path.name in {'h200_prefill_budget_resident.py', 'h200_prefill_budget_replay_review.py',
                         'h200_prefill_budget4096_resident.py', 'h200_prefill_budget4096_replay_review.py'}
    original = HERE.parent / 'prefill1K_adapters_16951498/candidate' / path.name
    assert hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(original.read_bytes()).digest()
    spec = importlib.util.spec_from_file_location('new_numerical_' + name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


spec = importlib.util.spec_from_file_location('registered_1K_replay_fixtures', ORIGINAL)
fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures)
fixtures.module = module


class NewSourceReplayFixtures(fixtures.OneKReplay):
    pass


if __name__ == '__main__':
    unittest.main()
