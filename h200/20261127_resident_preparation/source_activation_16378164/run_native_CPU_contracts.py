"""Check the actual promoted modules against retained CPU contracts."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
OLD=REPO/'h200/20261129_native_drain_control_preparation'
sys.path.insert(0,str(REPO/'scripts'))
plan=json.loads((OLD/'results/safe_boundary_integration_plan.json').read_text())
paths=[REPO/row['destination'] for row in plan['promotion_modules']]
paths += [REPO/'scripts'/name for name in ('native_metadata_certificate.py','native_metadata_review.py','native_finite_actor.py','native_finite_pair.py')]
for path in paths:
    spec=importlib.util.spec_from_file_location(path.stem,path);module=importlib.util.module_from_spec(spec)
    sys.modules[path.stem]=module;spec.loader.exec_module(module)
suite=unittest.defaultTestLoader.discover(str(OLD/'candidate'),pattern='test_*.py')
result=unittest.TextTestRunner(verbosity=2).run(suite)
(HERE/'results/native_CPU_contracts.json').write_text(json.dumps(dict(tests=result.testsRun,
    failures=len(result.failures),errors=len(result.errors),passed=result.wasSuccessful(),
    actual_canonical_modules=True,GPU_validated=False),indent=2)+'\n')
raise SystemExit(not result.wasSuccessful())
