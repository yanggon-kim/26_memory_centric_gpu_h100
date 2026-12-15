"""Installed-source path contract and two CPU-only minimal NVCC compilations."""
import ast
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pathlib
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
PACKAGE = Path('/storage/scratch1/6/jkim4112/envs/h200_priority_20261125/lib/python3.10/site-packages/flashinfer')
CUDA = Path('/usr/local/pace-apps/spack/packages/linux-rhel9-x86_64_v3/none-none/cuda-13.0.1-ne4hey4ce57lmd34nixeikyfribdqln3')
for folder in ('results', 'logs', 'analysis'):
    (HERE / folder).mkdir(exist_ok=True)
assert not (HERE / 'results/diagnosis.json').exists()
workspace = Path(tempfile.mkdtemp(prefix=f'h200_nvcc_cpu_{os.getuid()}_'))
original = REPO / 'scripts/h200_host_cc.sh'
host = workspace / original.name
host.write_bytes(original.read_bytes())
host.chmod(0o700)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(host) == sha(original)
os.environ['FLASHINFER_CUDA_ARCH_LIST'] = '9.0a'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

class ForbiddenCUDA:
    def __getattr__(self, name):
        raise AssertionError('GPU discovery/execution forbidden in this CPU source-contract check: ' + name)

class TorchStub:
    cuda = ForbiddenCUDA()

context_file = PACKAGE / 'compilation_context.py'
context_ast = ast.parse(context_file.read_text())
context_class, = [node for node in context_ast.body if isinstance(node, ast.ClassDef) and node.name == 'CompilationContext']
namespace = dict(os=os, torch=TorchStub())
exec(compile(ast.Module(body=[context_class], type_ignores=[]), str(context_file), 'exec'), namespace)
version_ast = ast.parse((PACKAGE / '_build_meta.py').read_text())
version = next(ast.literal_eval(node.value) for node in version_ast.body if isinstance(node, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == '__version__' for t in node.targets))
assert version == '0.6.11.post2'
env_file = PACKAGE / 'jit/env.py'
env_ast = ast.parse(env_file.read_text())
names = {'FLASHINFER_BASE_DIR', 'FLASHINFER_CACHE_DIR', 'FLASHINFER_WORKSPACE_DIR',
         'FLASHINFER_JIT_DIR', 'FLASHINFER_GEN_SRC_DIR'}
nodes = [node for node in env_ast.body if
         (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in names)
         or (isinstance(node, ast.FunctionDef) and node.name == '_get_workspace_dir_name')]
assert len(nodes) == 6
paths = []
for slot in (0, 1):
    base = workspace / ('slot' + str(slot))
    base.mkdir()
    os.environ['FLASHINFER_WORKSPACE_BASE'] = str(base)
    context = dict(os=os, pathlib=pathlib, CompilationContext=namespace['CompilationContext'], flashinfer_version=version)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(env_file), 'exec'), context)
    expected = base / '.cache/flashinfer/0.6.11.post2/90a/cached_ops'
    assert context['FLASHINFER_JIT_DIR'] == expected
    paths.append(str(expected))
assert paths[0] != paths[1]
spec = importlib.util.spec_from_file_location('bounded_compiler_groups', REPO / 'scripts/h200_process_group.py')
groups = importlib.util.module_from_spec(spec)
spec.loader.exec_module(groups)
probe = workspace / 'probe.cu'
probe.write_text('extern "C" __global__ void cache_probe(unsigned *x) { if (threadIdx.x == 0) x[0] = 1; }\n')
records = []
environment = os.environ.copy()
environment.update(CUDA_VISIBLE_DEVICES='', CUDA_HOME=str(CUDA), CUDA_INSTALL_PATH=str(CUDA), MAX_JOBS='1')
for key in ('LD_PRELOAD', 'CUDA_INJECTION64_PATH', 'NVBIT_INSTRUMENTATION_ENABLED'):
    environment.pop(key, None)
for slot in (0, 1):
    output = workspace / ('slot' + str(slot)) / 'probe.o'
    command = list(map(str, [CUDA / 'bin/nvcc', '-arch=sm_90a', '-ccbin', host, '-c', probe, '-o', output]))
    log = HERE / 'logs' / ('nvcc_' + str(slot) + '.log')
    with log.open('x') as stream:
        process = subprocess.Popen(command, env=environment, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        timed_out = False
        try:
            process.wait(timeout=90)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            cleanup = groups.stop(process, grace_s=5, kill_grace_s=5)
    record = dict(command=command, returncode=process.returncode, timeout=timed_out, cleanup=cleanup,
                  log_sha256=sha(log), output_sha256=sha(output) if output.exists() else None,
                  output_bytes=output.stat().st_size if output.exists() else 0)
    records.append(record)
    (HERE / 'results/processes.json').write_text(json.dumps(records, indent=2) + '\n')
    assert record['returncode'] == 0 and cleanup['cleanup_complete'] and record['output_bytes'] > 0, log.read_text()[-1200:]
summary = dict(status='source_cache_contract_and_two_minimal_sm90a_CPU_compiles_passed',
    observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), workspace=str(workspace),
    source_sha256={str(p): sha(p) for p in (original, context_file, env_file, PACKAGE / '_build_meta.py')},
    isolated_JIT_paths=paths, processes=records, GPU_execution=False, GPU_repair_qualified=False,
    full_FlashInfer_import_qualified=False, original_compute_node_failure_reproduced=False,
    scope='Executes unchanged selected installed-source AST statements and actual pinned NVCC with exact-byte wrapper0700. '
    'No Torch import, GPU discovery, model, shared-cache mutation or original-wrapper chmod. '
    'This is a cache-path contract and minimal compiler check, not complete FlashInfer/runtime or GPU qualification.')
(HERE / 'results/diagnosis.json').write_text(json.dumps(summary, indent=2) + '\n')
(HERE / 'analysis/report.md').write_text('# Narrow CPU compiler/cache diagnostic\n\n' + summary['scope'] +
    '\n\nTwo isolated namespace paths and two nonempty sm90a objects passed. The original failure was not '
    'reproduced. Preserve V1 setup failure and V2 bounded import timeout; on-allocation runtime/GPU pilot remains required.\n')
print(json.dumps({k: summary[k] for k in ('status', 'GPU_execution', 'GPU_repair_qualified')}, indent=2))
