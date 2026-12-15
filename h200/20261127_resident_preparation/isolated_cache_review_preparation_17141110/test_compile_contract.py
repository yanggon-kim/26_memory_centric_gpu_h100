"""Synthetic CPU fixtures test compile provenance rejection; no extension/GPU execution."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('compile_contract_reader',HERE/'read_physical.py')
R=importlib.util.module_from_spec(spec);spec.loader.exec_module(R)

class CompileProof(unittest.TestCase):
    def fixture(self,mutation=None):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for directory in ('results/processes','environment','logs'):(root/directory).mkdir(parents=True)
            settings=dict(workspace='/tmp/h200_prefill_cache_recovery_fixture',
                flashinfer_cache_protocol='per_worker_node_local_flashinfer_v1',
                flashinfer_workspace_base='/tmp/h200_prefill_cache_recovery_fixture/cache/flashinfer_base',
                python='/fixture/python',frozen_source_root='/fixture/frozen')
            base=Path(settings['flashinfer_workspace_base'])
            manifest=dict(status='isolated_sampling_extension_CPU_compile_passed',base=str(base),
                CUDA_visible_devices='',GPU_execution=False,compiler_arch_list='9.0a',JIT_directory=str(base/'jit'),
                library=str(base/'jit/sampling.so'),ninja=str(base/'jit/build.ninja'),library_bytes=42,
                library_sha256='a'*64,ninja_sha256='b'*64,host_compiler='/fixture/frozen/scripts/h200_host_cc.sh')
            digest=R.sha(R.PRIVATE/'prefill4096.py')
            tree=ast.parse((R.PRIVATE/'prefill4096.py').read_text())
            function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='compiler_preflight')
            code=next(ast.literal_eval(n.value) for n in function.body if isinstance(n,ast.Assign) and any(isinstance(v,ast.Name) and v.id=='code' for v in n.targets))
            target=root/'results/flashinfer_compile_preflight.json'
            process=dict(status='complete',returncode=0,GPU_execution=False,
                command=[settings['python'],'-c',code,str(target)],private_driver_sha256=digest,
                cleanup=dict(cleanup_complete=True,remaining_live_pids=[]))
            log=root/'logs/flashinfer_compile_preflight.log'
            logged=dict(manifest)
            if mutation:mutation(settings,manifest,process,logged)
            log.write_text('CPU synthetic fixture only\n'+json.dumps(logged)+'\n')
            process['log_sha256']=R.sha(log)
            for path,value in [(target,manifest),(root/'environment/flashinfer_cache_namespace.json',manifest),
                               (root/'results/processes/flashinfer_compile_preflight.json',process)]:
                path.write_text(json.dumps(value))
            return R.compile_contract(root,settings,R.retained.Inputs(),digest)

    def test_closed_cpu_only_fixture_accepted_as_provenance(self):
        result=self.fixture()
        self.assertFalse(result['GPU_repair_qualified'])
        self.assertFalse(result['GPU_execution'])

    def test_process_failure_live_group_wrong_driver_and_command_rejected(self):
        mutations=[lambda s,m,p,l:p.update(returncode=1),
            lambda s,m,p,l:p.update(cleanup=dict(cleanup_complete=False,remaining_live_pids=[123])),
            lambda s,m,p,l:p.update(private_driver_sha256='forged'),
            lambda s,m,p,l:p.update(command=['wrong']),lambda s,m,p,l:p.update(GPU_execution=True)]
        for mutation in mutations:
            with self.subTest(mutation=mutation),self.assertRaises(AssertionError):self.fixture(mutation)

    def test_foreign_shared_namespace_or_artifact_rejected(self):
        mutations=[lambda s,m,p,l:s.update(flashinfer_workspace_base='/tmp/shared'),
            lambda s,m,p,l:m.update(library='/tmp/shared/sampling.so'),
            lambda s,m,p,l:m.update(ninja=m['base']+'/../escape/build.ninja'),
            lambda s,m,p,l:s.update(flashinfer_cache_protocol='shared'),
            lambda s,m,p,l:m.update(host_compiler='/foreign/compiler')]
        for mutation in mutations:
            with self.subTest(mutation=mutation),self.assertRaises(AssertionError):self.fixture(mutation)

    def test_wrong_arch_gpu_visibility_empty_artifact_or_unlogged_result_rejected(self):
        mutations=[lambda s,m,p,l:m.update(compiler_arch_list='8.0'),
            lambda s,m,p,l:m.update(CUDA_visible_devices='GPU-foreign'),
            lambda s,m,p,l:m.update(library_bytes=0),lambda s,m,p,l:m.update(library_sha256='missing'),
            lambda s,m,p,l:l.update(library_bytes=43)]
        for mutation in mutations:
            with self.subTest(mutation=mutation),self.assertRaises(AssertionError):self.fixture(mutation)

if __name__=='__main__':unittest.main(verbosity=2)
