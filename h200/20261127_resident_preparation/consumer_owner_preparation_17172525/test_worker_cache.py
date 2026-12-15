"""CPU-only environment/cache fixtures; no compiler, model or GPU execution."""
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))

def module(name,path):
    with patch.dict(os.environ,{'H200_SESSION_CONFIG':''}):
        spec=importlib.util.spec_from_file_location(name,path)
        result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result

OLD=module('legacy_session_environment',REPO/'scripts/h200_session.py')
NEW=module('proposed_session_environment',HERE/'numerical/h200_session.py')
OLD_COPY=module('legacy_cache_copy',REPO/'scripts/h200_native_model_followup.py')
NEW_COPY=module('proposed_cache_copy',HERE/'numerical/h200_native_model_followup.py')

def config(workspace,uuid='GPU-owned'):
    return dict(workspace=str(workspace),slurm_job_id='123456',gpu_uuid=uuid,
        flashinfer_cache_protocol='per_worker_node_local_flashinfer_v2')

class Environment(unittest.TestCase):
    def env(self,module,workspace,session):
        with contextlib.ExitStack() as stack:
            for key,value in dict(WORKSPACE=workspace,SESSION=session,UUID=session.get('gpu_uuid','GPU-owned'),
                                 PYTHON=Path('/fixture/runtime/bin/python'),CUDA=Path('/fixture/cuda')).items():
                stack.enter_context(patch.object(module,key,value))
            return module.environment()

    def test_legacy_environment_is_identical_without_opt_in(self):
        with tempfile.TemporaryDirectory(prefix='h200_env_',dir='/tmp') as t,patch.dict(os.environ,{'HF_TOKEN_PATH':'/nonexistent/fixture-token','FLASHINFER_WORKSPACE_BASE':'/fixture/inherited'}):
            workspace=Path(t);session=dict(workspace=t,gpu_uuid='GPU-owned')
            self.assertEqual(self.env(OLD,workspace,session),self.env(NEW,workspace,session))
            self.assertFalse((workspace/'cache/flashinfer_namespace.json').exists())

    def test_opt_in_only_changes_flashinfer_env_and_does_not_mutate_parent(self):
        with tempfile.TemporaryDirectory(prefix='h200_env_',dir='/tmp') as t,patch.dict(os.environ,{'HF_TOKEN_PATH':'/nonexistent/fixture-token','FLASHINFER_WORKSPACE_BASE':'/fixture/shared'}):
            workspace=Path(t);session=config(workspace)
            old=self.env(OLD,workspace,dict(workspace=t,gpu_uuid='GPU-owned'))
            new=self.env(NEW,workspace,session)
            self.assertEqual(new['FLASHINFER_WORKSPACE_BASE'],str(workspace/'cache/flashinfer_base'))
            self.assertEqual({k:v for k,v in old.items() if k!='FLASHINFER_WORKSPACE_BASE'},
                             {k:v for k,v in new.items() if k!='FLASHINFER_WORKSPACE_BASE'})
            self.assertEqual(os.environ['FLASHINFER_WORKSPACE_BASE'],'/fixture/shared')

    def test_two_roles_and_rebound_workspace_get_distinct_private_bases(self):
        with tempfile.TemporaryDirectory(prefix='h200_roleP_',dir='/tmp') as p,tempfile.TemporaryDirectory(prefix='h200_roleC_',dir='/tmp') as c:
            first=NEW.flashinfer_workspace(config(Path(p),'GPU-P'),Path(p))
            second=NEW.flashinfer_workspace(config(Path(c),'GPU-C'),Path(c))
            self.assertNotEqual(first,second)
            record=json.loads((Path(c)/'cache/flashinfer_namespace.json').read_text())
            self.assertEqual(record['gpu_uuid'],'GPU-C');self.assertEqual(record['workspace'],c)
            self.assertIn('not',record['scope'])

    def test_same_mapping_receipt_is_stable_and_unique_temps_are_closed(self):
        with tempfile.TemporaryDirectory(prefix='h200_env_',dir='/tmp') as t:
            workspace=Path(t);session=config(workspace)
            NEW.flashinfer_workspace(session,workspace)
            marker=workspace/'cache/flashinfer_namespace.json';before=marker.read_bytes()
            NEW.flashinfer_workspace(session,workspace)
            self.assertEqual(marker.read_bytes(),before)
            self.assertFalse(list((workspace/'cache').glob('*.tmp')))

    def test_unknown_protocol_stale_absolute_base_and_mismatched_workspace_rejected(self):
        with tempfile.TemporaryDirectory(prefix='h200_env_',dir='/tmp') as t:
            workspace=Path(t)
            for change in [dict(flashinfer_cache_protocol='per_worker_node_local_flashinfer_v1'),
                           dict(flashinfer_workspace_base='/tmp/stale'),dict(workspace='/tmp/foreign')]:
                with self.subTest(change=change),self.assertRaises(AssertionError):NEW.flashinfer_workspace(dict(config(workspace),**change),workspace)

    def test_cache_and_marker_symlink_escape_rejected(self):
        with tempfile.TemporaryDirectory(prefix='h200_env_',dir='/tmp') as t,tempfile.TemporaryDirectory() as other:
            workspace=Path(t);(workspace/'cache').symlink_to(other,target_is_directory=True)
            with self.assertRaises(AssertionError):NEW.flashinfer_workspace(config(workspace),workspace)
            (workspace/'cache').unlink();(workspace/'cache').mkdir()
            (workspace/'cache/flashinfer_namespace.json').symlink_to(Path(other)/'receipt.json')
            with self.assertRaises(AssertionError):NEW.flashinfer_workspace(config(workspace),workspace)

class CacheCopy(unittest.TestCase):
    def fill(self,workspace):
        for relative,value in [('vllm/registry.bin',b'fixture'),('flashinfer_base/.cache/flashinfer/sampling.so',b'not a real GPU library'),('huggingface/token',b'CPU fixture only')]:
            p=workspace/'cache'/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(value)

    def test_legacy_copy_receipt_and_selected_bytes_are_unchanged_without_marker(self):
        with tempfile.TemporaryDirectory(prefix='h200_source_',dir='/tmp') as t,tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            source=Path(t);self.fill(source)
            first=OLD_COPY.copy_runtime_cache(source,Path(a));second=NEW_COPY.copy_runtime_cache(source,Path(b))
            first['destination_workspace']=second['destination_workspace']='CPU-fixture-target'
            self.assertEqual(first,second)
            self.assertFalse((Path(b)/'cache/flashinfer_base').exists())

    def test_opt_in_copies_verified_compiler_bytes_without_credentials_or_stale_marker(self):
        with tempfile.TemporaryDirectory(prefix='h200_source_',dir='/tmp') as t,tempfile.TemporaryDirectory(prefix='h200_target_',dir='/tmp') as d:
            source=Path(t);target=Path(d);self.fill(source)
            NEW.flashinfer_workspace(config(source,'GPU-P'),source)
            receipt=NEW_COPY.copy_runtime_cache(source,target)
            self.assertIn('flashinfer_namespace',receipt)
            self.assertEqual((target/'cache/flashinfer_base/.cache/flashinfer/sampling.so').read_bytes(),b'not a real GPU library')
            self.assertFalse((target/'cache/huggingface').exists())
            self.assertFalse((target/'cache/flashinfer_namespace.json').exists())
            NEW.flashinfer_workspace(config(target,'GPU-C'),target)
            marker=json.loads((target/'cache/flashinfer_namespace.json').read_text())
            self.assertEqual(marker['workspace'],d);self.assertEqual(marker['gpu_uuid'],'GPU-C')

    def test_corrupt_or_foreign_namespace_rejected(self):
        for mutation in [lambda r:r.update(protocol='foreign'),lambda r:r.update(workspace='/tmp/foreign'),lambda r:r.update(base='/tmp/shared')]:
            with tempfile.TemporaryDirectory(prefix='h200_source_',dir='/tmp') as t,tempfile.TemporaryDirectory() as d:
                source=Path(t);self.fill(source);NEW.flashinfer_workspace(config(source),source)
                marker=source/'cache/flashinfer_namespace.json';record=json.loads(marker.read_text());mutation(record);marker.write_text(json.dumps(record))
                with self.assertRaises(AssertionError):NEW_COPY.copy_runtime_cache(source,Path(d))

    def test_symlink_artifacts_or_marker_rejected(self):
        with tempfile.TemporaryDirectory(prefix='h200_source_',dir='/tmp') as t,tempfile.TemporaryDirectory() as d:
            source=Path(t);self.fill(source);NEW.flashinfer_workspace(config(source),source)
            (source/'cache/flashinfer_base/escape').symlink_to(source/'cache/huggingface/token')
            with self.assertRaises(AssertionError):NEW_COPY.copy_runtime_cache(source,Path(d))
            (source/'cache/flashinfer_base/escape').unlink()
            marker=source/'cache/flashinfer_namespace.json';saved=source/'cache/saved.json';marker.rename(saved);marker.symlink_to(saved)
            with self.assertRaises(AssertionError):NEW_COPY.copy_runtime_cache(source,Path(d))

    def test_dangling_namespace_is_rejected_instead_of_legacy_fallback(self):
        with tempfile.TemporaryDirectory(prefix='h200_source_',dir='/tmp') as t,tempfile.TemporaryDirectory() as d:
            source=Path(t);self.fill(source)
            (source/'cache/flashinfer_namespace.json').symlink_to(source/'missing.json')
            with self.assertRaises(AssertionError):NEW_COPY.copy_runtime_cache(source,Path(d))

if __name__=='__main__':unittest.main(verbosity=2)
