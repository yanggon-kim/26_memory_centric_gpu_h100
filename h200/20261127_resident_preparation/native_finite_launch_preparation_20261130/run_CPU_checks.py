"""Exercise promoted canonical modules using the retained preparation fixtures."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest

repo=next(path for path in Path(__file__).resolve().parents if (path/'.git').is_dir())
prep=repo/'h200/20261129_native_drain_control_preparation'
sys.path.insert(0,str(repo/'scripts'))
plan=json.loads((prep/'results/safe_boundary_integration_plan.json').read_text())
modules={}
for row in plan['promotion_modules']:
    path=repo/row['destination'];digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==row['sha256']
    spec=importlib.util.spec_from_file_location(path.stem,path)
    module=importlib.util.module_from_spec(spec);sys.modules[path.stem]=module
    spec.loader.exec_module(module)
    modules[str(path.relative_to(repo))]=digest
suite=unittest.TestSuite([unittest.defaultTestLoader.discover(str(prep/'candidate'),pattern='test_*.py')])
for name in ('test_h200_finite_dispatch','test_h200_native_functional_campaign',
             'test_h200_native_transport_pair','test_h200_review_native_transport',
             'test_h200_native_model_pilot','test_h200_connector_entrypoint','test_h200_connector_continuation'):
    suite.addTests(unittest.defaultTestLoader.loadTestsFromName(name))
result=unittest.TextTestRunner(verbosity=2).run(suite)
summary=dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
             passed=result.wasSuccessful(),canonical_promoted_modules=modules,GPU_validated=False,
             scope='CPU contracts and pinned-backend method fixtures only; no actual native actor GPU execution.')
(Path(__file__).parent/'results/CPU_checks.json').write_text(json.dumps(summary,indent=2)+'\n')
raise SystemExit(not result.wasSuccessful())
