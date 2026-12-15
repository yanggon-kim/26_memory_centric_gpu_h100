"""Bounded CPU-only installed FlashInfer cache and pinned NVCC diagnostics."""
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
PREP = REPO / 'h200/20261127_resident_preparation'
PYTHON = Path('/storage/scratch1/6/jkim4112/envs/h200_priority_20261125/bin/python')
CUDA = Path('/usr/local/pace-apps/spack/packages/linux-rhel9-x86_64_v3/none-none/cuda-13.0.1-ne4hey4ce57lmd34nixeikyfribdqln3')
PACKAGE = PYTHON.parent.parent / 'lib/python3.10/site-packages/flashinfer'
ORIGINAL_HOST = REPO / 'scripts/h200_host_cc.sh'
HOST = ORIGINAL_HOST

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

for folder in ('results', 'logs', 'analysis'):
    (HERE / folder).mkdir(exist_ok=True)
assert not (HERE / 'results/diagnosis.json').exists(), 'one diagnostic acquisition only'
declaration = json.loads((PREP / 'fresh_idle_repair_preparation_17123781/candidate/results/activation.json').read_text())
assert sha(HOST) == declaration['numerical_files']['scripts/h200_host_cc.sh']
spec = importlib.util.spec_from_file_location('cpu_owned_processes', REPO / 'scripts/h200_process_group.py')
groups = importlib.util.module_from_spec(spec)
spec.loader.exec_module(groups)
workspace = Path(tempfile.mkdtemp(prefix=f'h200_cache_diagnostic_{os.getuid()}_'))
HOST = workspace / 'h200_host_cc.sh'
HOST.write_bytes(ORIGINAL_HOST.read_bytes())
HOST.chmod(0o700)
assert sha(HOST) == sha(ORIGINAL_HOST)
environment = os.environ.copy()
environment.update(CUDA_VISIBLE_DEVICES='', CUDA_HOME=str(CUDA), CUDA_INSTALL_PATH=str(CUDA),
                   FLASHINFER_CUDA_ARCH_LIST='9.0a', PYTHONNOUSERSITE='1',
                   HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1', VLLM_NO_USAGE_STATS='1',
                   OMP_NUM_THREADS='1', MAX_JOBS='1', TORCHINDUCTOR_COMPILE_THREADS='1')
for key in ('LD_PRELOAD', 'CUDA_INJECTION64_PATH', 'NVBIT_INSTRUMENTATION_ENABLED', 'PYTHONPATH', 'PYTHONHOME'):
    environment.pop(key, None)
records = []

def run(label, command, env, timeout=90):
    record = dict(label=label, command=list(map(str, command)), timeout_s=timeout, GPU_execution=False)
    log = HERE / 'logs' / (label + '.log')
    with log.open('x') as stream:
        process = subprocess.Popen(record['command'], env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            record['timeout'] = True
        finally:
            record['cleanup'] = groups.stop(process, grace_s=5, kill_grace_s=5)
            record['returncode'] = process.returncode
    record.update(log=str(log.relative_to(REPO)), log_sha256=sha(log))
    records.append(record)
    (HERE / 'results/processes.json').write_text(json.dumps(records, indent=2) + '\n')
    return record, log.read_text(errors='replace')

for label, command in [('nvcc_version', [CUDA / 'bin/nvcc', '--version']),
                       ('host_target', [HOST, '-dumpmachine']),
                       ('host_macros', [HOST, '-dM', '-E', '-x', 'c++', '/dev/null'])]:
    record, _ = run(label, command, environment, timeout=30)
    assert record['returncode'] == 0 and record['cleanup']['cleanup_complete']
assert '__linux__' in (HERE / 'logs/host_macros.log').read_text()
probe = workspace / 'probe.cu'
probe.write_text('extern "C" __global__ void cache_probe(unsigned *x) { if (threadIdx.x == 0) x[0] = 1; }\n')
installed_probe = ('import json, pathlib; import flashinfer.jit.env as e; '
                   'print(json.dumps(dict(base=str(e.FLASHINFER_BASE_DIR), '
                   'cache=str(e.FLASHINFER_CACHE_DIR), workspace=str(e.FLASHINFER_WORKSPACE_DIR))))')
namespaces = []
for slot in (0, 1):
    base = workspace / ('slot' + str(slot))
    base.mkdir()
    env = environment.copy()
    env['FLASHINFER_WORKSPACE_BASE'] = str(base)
    record, output = run('installed_namespace_' + str(slot), [PYTHON, '-B', '-c', installed_probe], env, timeout=120)
    assert record['returncode'] == 0 and record['cleanup']['cleanup_complete'], output[-1500:]
    namespace = json.loads(output.strip().splitlines()[-1])
    assert Path(namespace['base']) == base
    assert Path(namespace['cache']) == base / '.cache/flashinfer'
    assert Path(namespace['workspace']).is_relative_to(base)
    namespaces.append(namespace)
    record, output = run('nvcc_compile_' + str(slot), [CUDA / 'bin/nvcc', '-arch=sm_90a',
                         '-ccbin', HOST, '-c', probe, '-o', base / 'probe.o'], env)
    assert record['returncode'] == 0 and record['cleanup']['cleanup_complete'], output[-1500:]
    assert (base / 'probe.o').stat().st_size > 0
assert namespaces[0]['workspace'] != namespaces[1]['workspace']
shared = Path('/storage/project/r-dmahajan7-0/jkim4112/utils/cache/flashinfer/0.6.11.post2/90a/cached_ops/sampling/build.ninja')
shared_observation = dict(path=str(shared), exists=shared.exists(), modified=False)
if shared.exists():
    shared_observation['sha256'] = sha(shared)
    shared_observation['compiler_lines'] = [line for line in shared.read_text().splitlines()
                                            if any(k in line for k in ('ccbin', 'nvcc =', 'cxx ='))]
summary = dict(status='CPU_compiler_and_installed_cache_namespace_checks_passed',
    observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), workspace=str(workspace),
    source_sha256={str(p): sha(p) for p in (ORIGINAL_HOST, HOST, PACKAGE / 'jit/env.py', PACKAGE / 'compilation_context.py')},
    namespaces=namespaces, shared_cache_observation=shared_observation, processes=records,
    GPU_execution=False, GPU_repair_qualified=False, failure_reproduced=False,
    interpretation='Pinned host compiler targets Linux and two minimal sm90a compilations succeed on this login host. '
    'Installed FlashInfer honors per-process FLASHINFER_WORKSPACE_BASE independently of XDG_CACHE_HOME. '
    'This does not establish the cause of the compute-node failure or qualify a GPU recovery. '
    'Do not mutate shared cache or accepted measurements; version a private isolated-cache pilot before recovery.')
(HERE / 'results/diagnosis.json').write_text(json.dumps(summary, indent=2) + '\n')
(HERE / 'analysis/report.md').write_text('# CPU compiler/cache diagnostic\n\n' + summary['interpretation'] +
    '\n\nCommands, logs, process closure, namespace paths and source hashes: results/diagnosis.json. '
    'No GPU kernels or model runs were executed. The intermittent NVCC host-OS rejection was not reproduced.\n')
print(json.dumps({k: summary[k] for k in ('status', 'GPU_execution', 'GPU_repair_qualified', 'failure_reproduced')}, indent=2))
