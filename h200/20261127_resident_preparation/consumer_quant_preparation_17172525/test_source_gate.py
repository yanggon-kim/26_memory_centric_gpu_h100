"""Future controller rejects missing registration or changed canonical/frozen bytes."""
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'candidate'))
spec=importlib.util.spec_from_file_location('consumer_controller_gate',HERE/'candidate/h200_consumer_post_prompt_campaign.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)

class SourceGate(unittest.TestCase):
    def fixture(self,mutate=None):
        with tempfile.TemporaryDirectory() as t:
            repository=Path(t)/'repo';frozen=Path(t)/'frozen'
            for p in [repository/'scripts',frozen/'scripts']:p.mkdir(parents=True)
            files={}
            for name in M.EXTRA:
                source=HERE/'candidate'/name
                for base in [repository,frozen]:shutil.copyfile(source,base/'scripts'/name)
                files['scripts/'+name]=M.sha(source)
            if mutate:mutate(repository,frozen,files)
            return M.extra_source_gate(repository,dict(numerical_files=files),
                {role:dict(frozen_source_root=str(frozen)) for role in ['producer','consumer']})

    def test_registered_unchanged_extra_sources_pass(self):
        self.assertEqual(set(self.fixture()),set(M.EXTRA))

    def test_unregistered_source_rejected_before_any_launch(self):
        with self.assertRaises(KeyError):self.fixture(lambda r,f,d:d.pop('scripts/'+M.EXTRA[0]))

    def test_changed_canonical_or_frozen_source_rejected(self):
        for target in ['canonical','frozen']:
            def change(r,f,d):( (r if target=='canonical' else f)/'scripts'/M.EXTRA[0]).write_text('changed')
            with self.subTest(target=target),self.assertRaises(AssertionError):self.fixture(change)

    def test_changed_driver_registration_rejected(self):
        with self.assertRaises(AssertionError):self.fixture(lambda r,f,d:d.update({'scripts/h200_consumer_post_prompt_campaign.py':'forged'}))

if __name__=='__main__':unittest.main(verbosity=2)
