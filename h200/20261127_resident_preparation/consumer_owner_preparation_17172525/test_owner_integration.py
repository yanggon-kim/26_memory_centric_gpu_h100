"""CPU fault injection for the newly integrated allocation preflight."""
import importlib.util
import hashlib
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
spec=importlib.util.spec_from_file_location('new_functional_owner',HERE/'numerical/h200_native_functional_campaign.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)


class CacheAdmission(unittest.TestCase):
    def test_legacy_no_flag_and_valid_explicit_scope(self):
        self.assertEqual(M.cache_options(SimpleNamespace()),{})
        self.assertEqual(M.cache_options(SimpleNamespace(flashinfer_cache_protocol=M.CACHE_PROTOCOL,finite_eager_workers=True)),{'flashinfer_cache_protocol':M.CACHE_PROTOCOL})

    def test_unknown_protocol_or_non_eager_scope_rejected(self):
        for args in (SimpleNamespace(flashinfer_cache_protocol='unknown',finite_eager_workers=True),SimpleNamespace(flashinfer_cache_protocol=M.CACHE_PROTOCOL,finite_eager_workers=False)):
            with self.assertRaises(AssertionError):M.cache_options(args)

    def test_inline_preflight_is_valid_code_and_hides_cuda_before_flashinfer(self):
        compile(M.PREFLIGHT_CODE,'preflight_literal','exec')
        self.assertLess(M.PREFLIGHT_CODE.index("os.environ['CUDA_VISIBLE_DEVICES']=''"),M.PREFLIGHT_CODE.index('from flashinfer'))
        self.assertIn('assert not spec.is_aot',M.PREFLIGHT_CODE)
        self.assertIn('spec.build(verbose=True)',M.PREFLIGHT_CODE)

    def exercise(self,code=0,corrupt=False,short=False):
        import h200_process_group as pg
        with tempfile.TemporaryDirectory(prefix='h200_preflight_fixture_',dir='/tmp') as t:
            root=Path(t);(root/'results').mkdir();(root/'logs').mkdir();(root/'environment').mkdir()
            (root/'results/current_process.json').write_text('{"status":"idle"}')
            workspace=root/'workspace';namespace=workspace/'cache/flashinfer_base';namespace.mkdir(parents=True)
            cc='/fixture/frozen/host_cc';library=namespace/'sampling.so';ninja=namespace/'build.ninja'
            library.write_bytes(b'CPU fixture library');ninja.write_text(cc)
            session=dict(workspace=str(workspace),flashinfer_cache_protocol=M.CACHE_PROTOCOL,python=sys.executable,frozen_source_identity='fixture',gpu_uuid='GPU-fixture')
            result=dict(status='isolated_sampling_extension_CPU_compile_passed',base=str(namespace.resolve()),CUDA_visible_devices='',GPU_execution=False,
                compiler_arch_list='9.0a',JIT_directory=str(namespace),library=str(library),ninja=str(ninja),library_bytes=library.stat().st_size,
                library_sha256='incorrect' if corrupt else M.sha(library),ninja_sha256=M.sha(ninja),host_compiler=cc)
            events=[]
            class Child:
                pid=987654321
                returncode=code
                def wait(self,timeout):
                    events.append(('wait',timeout));(root/'results/flashinfer_compile_preflight.json').write_text(json.dumps(result));return code
            def spawn(command,**kwargs):
                self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'],'')
                self.assertEqual(kwargs['env']['FLASHINFER_CUDA_ARCH_LIST'],'9.0a')
                self.assertTrue(kwargs['start_new_session']);compile(command[2],'actual_preflight_command','exec')
                events.append(('spawn',command));return Child()
            def cleanup(*a,**kw):events.append(('closed',));return dict(cleanup_complete=True,remaining_live_pids=[])
            with patch.object(M,'role_environment',return_value=(session,Path('/fixture/frozen/scripts'),{'CC':cc})),patch.object(M,'remaining',return_value=1 if short else 1000),patch.object(M.subprocess,'Popen',side_effect=spawn),patch.object(pg,'members',return_value=[]),patch.object(pg,'stop',side_effect=cleanup):
                if code or corrupt or short:
                    with self.assertRaises(AssertionError):M.cache_compile_preflight(root,99999)
                else:M.cache_compile_preflight(root,99999)
            if short:self.assertEqual(events,[]);return
            receipt=json.loads((root/'results/processes/flashinfer_compile_preflight.json').read_text())
            self.assertEqual(events[-1],('closed',));self.assertTrue(receipt['cleanup']['cleanup_complete'])
            self.assertFalse(receipt['GPU_execution'])
            self.assertEqual(receipt['status'],'partial_or_failed' if code or corrupt else 'complete')
            self.assertEqual((root/'environment/flashinfer_cache_namespace.json').exists(),not(code or corrupt))

    def test_success_closes_compiler_before_namespace_publication(self):self.exercise()
    def test_compiler_failure_is_preserved_and_closed(self):self.exercise(code=1)
    def test_changed_library_rejected_and_compiler_closed(self):self.exercise(corrupt=True)
    def test_insufficient_time_prevents_any_process(self):self.exercise(short=True)


class OwnerAdmission(unittest.TestCase):
    def test_exact_projected_source_and_private_guard_reject_mutations(self):
        spec=importlib.util.spec_from_file_location('private_owner_gate',HERE/'private/allocation_entrypoint.py')
        owner=importlib.util.module_from_spec(spec);spec.loader.exec_module(owner)
        with tempfile.TemporaryDirectory() as t:
            repository=Path(t)/'repository';private=Path(t)/'private'
            private.mkdir()
            data={str(p.relative_to(REPO)):p.read_bytes() for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*')
                if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
            for folder in ('numerical','candidate'):
                for p in (HERE/folder).glob('*.py'):data['scripts/'+p.name]=p.read_bytes()
            self.assertEqual(len(data),358)
            for name,value in data.items():
                p=repository/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(value)
            for p in (HERE/'private').iterdir():
                if p.suffix in ('.py','.sh'):(private/p.name).write_bytes(p.read_bytes())
            sha=lambda value:hashlib.sha256(value).hexdigest()
            files={k:sha(v) for k,v in data.items()};identity=sha(json.dumps(files,sort_keys=True).encode())
            declaration=dict(status='activated_for_future_submission',preceding_job='17172525',numerical_files=files,numerical_identity=identity,
                orchestration_files={p.name:sha(p.read_bytes()) for p in private.iterdir()})
            self.assertEqual(owner.source_gate(repository,private,declaration),identity)
            p=private/'clean_followup.py';p.write_text(p.read_text()+'\n# changed fixture\n')
            with self.assertRaises(AssertionError):owner.source_gate(repository,private,declaration)
            p.write_bytes((HERE/'private/clean_followup.py').read_bytes())
            (repository/'scripts/h200_native_functional_campaign.py').write_text('changed fixture')
            with self.assertRaises(AssertionError):owner.source_gate(repository,private,declaration)

    def test_allocation_gate_rejects_single_gpu_and_insufficient_time(self):
        spec=importlib.util.spec_from_file_location('private_allocation_gate',HERE/'private/allocation_entrypoint.py')
        owner=importlib.util.module_from_spec(spec);spec.loader.exec_module(owner)
        fields=dict(JobId='123',JobState='RUNNING',UserId='fixture(3449576)',NodeList='owned',AllocTRES='gres/gpu=2,gres/gpu:h200=2',EndTime='2026-12-15T12:00:00')
        end=owner.allocation_gate(fields,'123','owned.example',3449576,0)
        with self.assertRaises(AssertionError):owner.allocation_gate(dict(fields,AllocTRES='gres/gpu=1,gres/gpu:h200=1'),'123','owned.example',3449576,0)
        with self.assertRaises(AssertionError):owner.allocation_gate(fields,'123','owned.example',3449576,end-1000)


if __name__=='__main__':unittest.main(verbosity=2)
