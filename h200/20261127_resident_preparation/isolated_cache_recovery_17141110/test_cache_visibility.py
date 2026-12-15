"""CPU tests of allocation isolation and bounded compiler admission; no CUDA."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
sys.path.insert(0,str(HERE/'candidate'))

def module(name, file):
    spec=importlib.util.spec_from_file_location(name,HERE/'candidate'/file)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value

visibility=module('single_visibility_fixture','visibility.py')
driver=module('cache_preflight_fixture','prefill4096.py')

class Visibility(unittest.TestCase):
    state='JobId=1234 JobState=RUNNING NumNodes=1 NodeList=node UserId=user(3449576) AllocTRES=cpu=8,gres/gpu=1,gres/gpu:h200=1'

    def check(self,state=None,inventory='GPU-owned, NVIDIA H200\n'):
        return visibility.validate(state or self.state,inventory,'1234','node.domain',3449576)

    def test_one_gpu_two_columns_accepted(self):
        self.assertEqual(self.check(),['GPU-owned'])

    def test_foreign_or_nonrunning_allocation_rejected(self):
        for old,new in [('JobId=1234','JobId=other'),('RUNNING','PENDING'),('NumNodes=1','NumNodes=2'),
                        ('NodeList=node','NodeList=foreign'),('user(3449576)','user(1)'),
                        ('gres/gpu=1','gres/gpu=2'),('gres/gpu:h200=1','gres/gpu:h200=2')]:
            with self.subTest(new=new),self.assertRaises(AssertionError):
                self.check(self.state.replace(old,new))

    def test_multiple_duplicate_foreign_and_malformed_driver_rows_rejected(self):
        for inventory in ['', 'GPU-owned\n','GPU-owned,NVIDIA H200,extra\n',
                          'GPU-owned,NVIDIA H100\n','0,NVIDIA H200\n',
                          'GPU-owned,NVIDIA H200\nGPU-owned,NVIDIA H200\n',
                          'GPU-owned,NVIDIA H200\nGPU-other,NVIDIA H200\n']:
            with self.subTest(inventory=inventory),self.assertRaises(AssertionError):
                self.check(inventory=inventory)

class CachePreflight(unittest.TestCase):
    def settings(self,workspace):
        return dict(workspace=str(workspace),flashinfer_cache_protocol='per_worker_node_local_flashinfer_v1',
                    flashinfer_workspace_base=str(workspace/'cache/flashinfer_base'))

    def test_namespace_is_private_and_symlink_escape_rejected(self):
        with tempfile.TemporaryDirectory(prefix='h200_prefill_cache_recovery_',dir='/tmp') as t,patch.dict(os.environ):
            workspace=Path(t);settings=self.settings(workspace)
            expected=driver.cache_namespace(settings)
            self.assertEqual(os.environ['FLASHINFER_WORKSPACE_BASE'],str(expected))
            self.assertTrue(expected.is_dir())
            expected.rmdir()
            with tempfile.TemporaryDirectory() as other:
                expected.symlink_to(other,target_is_directory=True)
                with self.assertRaises(AssertionError):driver.cache_namespace(settings)

    def test_shared_or_malformed_namespace_rejected(self):
        with tempfile.TemporaryDirectory(prefix='h200_prefill_cache_recovery_',dir='/tmp') as t:
            settings=self.settings(Path(t))
            for change in [dict(flashinfer_workspace_base='/tmp/shared'),dict(workspace='relative'),
                           dict(flashinfer_cache_protocol='shared'),dict(workspace='/storage/shared')]:
                with self.subTest(change=change),self.assertRaises(AssertionError):
                    driver.cache_namespace(dict(settings,**change))

    def exercise(self,process='complete',cleanup=True,corrupt=False,outside=False):
        with tempfile.TemporaryDirectory(prefix='h200_prefill_cache_recovery_',dir='/tmp') as t:
            root=Path(t);(root/'results').mkdir();(root/'environment').mkdir()
            settings=self.settings(root);base=Path(settings['flashinfer_workspace_base'])
            base.mkdir(parents=True)
            library=base/'sampling.so';library.write_bytes(b'CPU fixture: not a real extension')
            ninja=base/'build.ninja';ninja.write_text('cc = /fixture/compiler\n')
            manifest=dict(status='isolated_sampling_extension_CPU_compile_passed',base=str(base),
                JIT_directory=str(base),library=str(library),library_bytes=library.stat().st_size,
                library_sha256=driver.sha(library),ninja=str(ninja),ninja_sha256=driver.sha(ninja),
                host_compiler='/fixture/compiler',CUDA_visible_devices='',compiler_arch_list='9.0a',GPU_execution=False)
            if corrupt:manifest['library_sha256']='wrong'
            if outside:manifest['library']=str(root/'outside.so')
            def cpu(worker,label,command,timeout):
                self.assertEqual(timeout,300)
                self.assertEqual(label,'flashinfer_compile_preflight')
                self.assertIn("os.environ['CUDA_VISIBLE_DEVICES']=''",command[2])
                self.assertIn('spec.build(verbose=True)',command[2])
                self.assertNotIn('build_and_load',command[2])
                (root/'results/flashinfer_compile_preflight.json').write_text(json.dumps(manifest))
                return dict(status=process,cleanup=dict(cleanup_complete=cleanup))
            worker=SimpleNamespace(root=root,settings=settings,py='/fixture/python')
            with patch.object(driver,'cpu_import',cpu):
                if process=='complete' and cleanup and not corrupt and not outside:
                    driver.compiler_preflight(worker)
                    self.assertTrue((root/'environment/flashinfer_cache_namespace.json').is_file())
                else:
                    with self.assertRaises(AssertionError):driver.compiler_preflight(worker)
                    self.assertFalse((root/'environment/flashinfer_cache_namespace.json').exists())

    def test_success_requires_closed_compile_and_verified_artifact(self):self.exercise()
    def test_failed_or_live_compile_never_admitted(self):
        self.exercise(process='failed');self.exercise(cleanup=False)
    def test_corrupt_or_escaped_artifact_never_admitted(self):
        self.exercise(corrupt=True);self.exercise(outside=True)

if __name__=='__main__':unittest.main(verbosity=2)
