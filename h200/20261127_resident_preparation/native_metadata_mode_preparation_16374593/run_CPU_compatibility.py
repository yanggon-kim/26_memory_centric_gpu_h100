"""Load prospective actor/pair with retained finite fixtures; never initialize GPU."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest
repo=next(p for p in Path(__file__).resolve().parents if (p/'.git').is_dir())
prep=Path(__file__).resolve().parent
old=repo/'h200/20261129_native_drain_control_preparation'
sys.path.insert(0,str(repo/'scripts'))
plan=json.loads((old/'results/safe_boundary_integration_plan.json').read_text())
paths=[repo/row['destination'] for row in plan['promotion_modules']]
paths += [prep/'candidate'/name for name in ('native_metadata_certificate.py','native_metadata_review.py','native_finite_actor.py','native_finite_pair.py')]
for path in paths:
    spec=importlib.util.spec_from_file_location(path.stem,path);module=importlib.util.module_from_spec(spec)
    sys.modules[path.stem]=module;spec.loader.exec_module(module)
suite=unittest.defaultTestLoader.discover(str(old/'candidate'),pattern='test_*.py')
result=unittest.TextTestRunner(verbosity=2).run(suite)
(prep/'results/CPU_compatibility.json').write_text(json.dumps(dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),passed=result.wasSuccessful(),GPU_validated=False,scope='Retained finite actor/pair CPU contracts with prospective metadata branches loaded. No on-device metadata capture or performance qualification.'),indent=2)+'\n')
raise SystemExit(not result.wasSuccessful())
