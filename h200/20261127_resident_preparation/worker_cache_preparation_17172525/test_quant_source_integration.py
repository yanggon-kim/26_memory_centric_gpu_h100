"""Exercise actual source guards in a temporary projected repository; no GPU work."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(HERE/'candidate'))
spec=importlib.util.spec_from_file_location('quant_projected_source',HERE/'candidate/h200_consumer_post_prompt_quant.py')
Q=importlib.util.module_from_spec(spec);spec.loader.exec_module(Q)

class ProjectedSource(unittest.TestCase):
    def test_new_entry_accepts_exact_registered358_epoch_and_old_entry_is_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            repo=Path(t)/'repo';frozen=Path(t)/'frozen';(repo/'.git').mkdir(parents=True)
            data={str(p.relative_to(REPO)):p.read_bytes() for folder in ('scripts','configs','patches')
                for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
                and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
            self.assertEqual(len(data),353)
            for path in (HERE/'numerical').glob('*.py'):data['scripts/'+path.name]=path.read_bytes()
            for path in (HERE/'candidate').glob('*.py'):data['scripts/'+path.name]=path.read_bytes()
            self.assertEqual(len(data),358)
            files={name:hashlib.sha256(value).hexdigest() for name,value in data.items()}
            for base in (repo,frozen):
                for name,value in data.items():
                    path=base/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(value)
            identity=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
            proof=dict(status='closed_finite_functional_launch_prerequisites_observed',
                validator_sha256=files['scripts/closed_finite_proof.py'],semantic_qualification_performed=False,
                clean_timing_qualified=False,serving_qualified=False,numerical_files=files,numerical_identity=identity)
            proofs={arm:dict(proof) for arm in ('green132','green112')}
            sessions={role:dict(frozen_source_identity=identity,frozen_source_root=str(frozen)) for role in ('producer','consumer')}
            _,_,admission=Q.setup_source(repo/'scripts/h200_consumer_post_prompt_quant.py',repo,sessions,proofs)
            self.assertEqual(admission['numerical_identity'],identity)
            self.assertEqual(len(admission['numerical_files']),358)
            with self.assertRaises(AssertionError):Q.setup_source(repo/'scripts/h200_eager_worker_host_quant.py',repo,sessions,proofs)
            (frozen/'scripts/h200_consumer_post_prompt_quant.py').write_text('changed')
            with self.assertRaises(AssertionError):Q.setup_source(repo/'scripts/h200_consumer_post_prompt_quant.py',repo,sessions,proofs)

if __name__=='__main__':unittest.main(verbosity=2)
