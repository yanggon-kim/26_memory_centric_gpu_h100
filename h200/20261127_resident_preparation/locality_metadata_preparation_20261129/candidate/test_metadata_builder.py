import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

candidate=Path(__file__).with_name('h200_locality_assets.py')
spec=importlib.util.spec_from_file_location('h200_locality_assets',candidate)
assets=importlib.util.module_from_spec(spec);sys.modules['h200_locality_assets']=assets;spec.loader.exec_module(assets)
from test_h200_locality_assets import Assets

class MetadataBuilder(Assets):
    def test_regular_source_file_does_not_resolve_ancestor_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);source=self.runtime(p);member=source/'lib/python3.10/site-packages/pkg/__init__.py'
            original=Path.resolve;resolved=[]
            def observed(path,*args,**kwargs):
                resolved.append(path);return original(path,*args,**kwargs)
            with patch.object(Path,'resolve',observed):
                result=assets.build(source,p/'runtime.tar','runtime',1024**2)
            self.assertNotIn(member,resolved)
            self.assertEqual(result['status'],'asset_bundle_built')

    def test_source_replacement_between_stat_and_open_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);source=self.runtime(p);member=source/'lib/python3.10/site-packages/pkg/__init__.py'
            original=Path.open
            def observed(path,*args,**kwargs):
                if path==member and args and args[0]=='rb':
                    with original(path,'wb') as stream:stream.write(b'changed before actual descriptor open')
                return original(path,*args,**kwargs)
            with patch.object(Path,'open',observed),self.assertRaisesRegex(AssertionError,'source changed before copy'):
                assets.build(source,p/'changed.tar','runtime',1024**2)
            self.assertFalse((p/'changed.tar').exists())

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(MetadataBuilder)
    from test_h200_locality_bootstrap import Bootstrap
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(Bootstrap))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
