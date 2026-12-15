#!/usr/bin/env python3
"""Environment and supervised commands for the separately scoped H200 study."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

SOURCE_AT_IMPORT = Path(__file__).read_bytes()

PACKAGE = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PACKAGE / 'h200/20261016_job14073758'
WORKSPACE = Path('/tmp/h200_research_jkim4112_job14073758')
CUDA = Path('/usr/local/pace-apps/spack/packages/linux-rhel9-x86_64_v3/none-none/cuda-13.0.1-ne4hey4ce57lmd34nixeikyfribdqln3')
UUID = 'GPU-a613c806-89b1-05d1-f71c-3d52ab46d246'
PYTHON = WORKSPACE / 'runtime/bin/python'
LAUNCH_CUTOFF = datetime.datetime.fromisoformat('2026-10-16T15:03:00-04:00').timestamp()
SESSION = {}
if os.environ.get('H200_SESSION_CONFIG'):
    SESSION = json.loads(Path(os.environ['H200_SESSION_CONFIG']).read_text())
    DEFAULT_ROOT = Path(os.environ['H200_SESSION_CONFIG']).resolve().parent
    WORKSPACE = Path(SESSION['workspace'])
    CUDA = Path(SESSION['cuda_home'])
    UUID = SESSION['gpu_uuid']
    PYTHON = Path(SESSION['python'])
    LAUNCH_CUTOFF = datetime.datetime.fromisoformat(SESSION['launch_cutoff']).timestamp()
NUMERICAL_PACKAGE = Path(SESSION.get('frozen_source_root', PACKAGE))


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def flashinfer_workspace(session, workspace):
    """Opt-in per-workspace cache mapping, not allocation or writer-closure proof."""
    protocol=session.get('flashinfer_cache_protocol')
    if protocol is None:return None
    assert protocol=='per_worker_node_local_flashinfer_v2','Unknown session cache protocol'
    assert 'flashinfer_workspace_base' not in session,'v2 derives the base from the current workspace'
    workspace=Path(workspace)
    assert workspace.is_absolute() and workspace.parent.resolve()==Path('/tmp').resolve()
    assert workspace.name.startswith('h200_') and workspace.is_dir() and workspace.stat().st_uid==os.getuid()
    assert Path(session['workspace'])==workspace
    assert session['slurm_job_id'].isdigit() and session['gpu_uuid'].startswith('GPU-')
    base=workspace/'cache/flashinfer_base'
    assert base.resolve().is_relative_to(workspace.resolve()),'Cache mapping escapes its owned workspace'
    base.mkdir(parents=True,exist_ok=True,mode=0o700)
    assert base.stat().st_uid==os.getuid() and base.resolve().is_relative_to(workspace.resolve())
    record=dict(protocol=protocol,workspace=str(workspace.resolve()),base=str(base.resolve()),
        uid=os.getuid(),slurm_job_id=session['slurm_job_id'],gpu_uuid=session['gpu_uuid'],
        supervisor_sha256=hashlib.sha256(SOURCE_AT_IMPORT).hexdigest(),
        scope='Namespace mapping only. This record does not prove allocation, closed writers, GPU correctness or performance.')
    marker=workspace/'cache/flashinfer_namespace.json'
    assert not marker.is_symlink(),'Namespace receipt must be an owned regular file'
    assert not marker.exists() or (marker.is_file() and marker.stat().st_uid==os.getuid())
    if not marker.exists() or json.loads(marker.read_text())!=record:
        import tempfile
        fd,name=tempfile.mkstemp(prefix='flashinfer_namespace_',suffix='.tmp',dir=marker.parent)
        temporary=Path(name)
        try:
            with os.fdopen(fd,'w') as stream:stream.write(json.dumps(record,indent=2)+'\n')
            temporary.replace(marker)
        finally:
            if temporary.exists():temporary.unlink()
    return base.resolve()


def environment():
    env = os.environ.copy()
    # Reuse the user's existing HF authentication without moving or logging it.
    token_path=Path(env.get('HF_TOKEN_PATH',str(Path(env.get('HF_HOME',str(Path.home()/'.cache/huggingface')))/'token')))
    if token_path.is_file():env['HF_TOKEN_PATH']=str(token_path)
    env.update(CUDA_HOME=str(CUDA), CUDA_INSTALL_PATH=str(CUDA), CUDA_DEVICE_ORDER='PCI_BUS_ID',
               CUDA_VISIBLE_DEVICES=UUID, HF_HOME=str(WORKSPACE/'cache/huggingface'),
               HF_HUB_CACHE=str(WORKSPACE/'models/hub'), HF_HUB_DISABLE_TELEMETRY='1',
               PIP_CACHE_DIR=str(WORKSPACE/'cache/pip'), XDG_CACHE_HOME=str(WORKSPACE/'cache'),
               TORCHINDUCTOR_CACHE_DIR=str(WORKSPACE/'cache/torchinductor'),
               TRITON_CACHE_DIR=str(WORKSPACE/'cache/triton'), CUDA_CACHE_PATH=str(WORKSPACE/'cache/cuda'),
               MAX_JOBS='4', TORCHINDUCTOR_COMPILE_THREADS='4', OMP_NUM_THREADS='4',
               DO_NOT_TRACK='1', VLLM_NO_USAGE_STATS='1', TOKENIZERS_PARALLELISM='false')
    flashinfer_base=flashinfer_workspace(SESSION,WORKSPACE)
    if flashinfer_base is not None:
        assert SESSION['gpu_uuid']==UUID
        env['FLASHINFER_WORKSPACE_BASE']=str(flashinfer_base)
    path_prefix = [str(PYTHON.parent), str(CUDA/'bin')]
    if SESSION.get('locality_receipt'):
        from h200_locality_bootstrap import active_receipt
        receipt = active_receipt(env)
        assert receipt is not None and receipt['runtime_python']==str(PYTHON)
        assert env['H200_LOCALITY_RECEIPT']==SESSION['locality_receipt']
        assert env['H200_LOCALITY_RECEIPT_SHA256']==SESSION['locality_receipt_sha256']
        path_prefix.insert(0,receipt['launchers_dir'])
    env['PATH'] = os.pathsep.join(path_prefix+[env['PATH']])
    if SESSION.get('accel_root'):
        env['H200_ACCEL_ROOT']=SESSION['accel_root']
    # Avoid the inherited CUDA 12.9 module overriding wheel CUDA 13 libraries.
    for key in ('LD_LIBRARY_PATH', 'LIBRARY_PATH', 'CPATH'):
        env[key] = os.pathsep.join(p for p in env.get(key, '').split(os.pathsep)
                                   if p and 'cuda-12.' not in p)
    for key in ('LD_PRELOAD', 'CUDA_INJECTION64_PATH', 'NVBIT_INSTRUMENTATION_ENABLED'):
        env.pop(key, None)
    return env


def allocation_cutoff(state, configured, closeout_buffer=1800):
    fields=dict(item.split('=',1) for item in state.split() if '=' in item)
    end=datetime.datetime.fromisoformat(fields['EndTime']).timestamp()
    return min(configured,end-closeout_buffer),end


def verify_allocation():
    if not SESSION:
        return
    import socket
    assert os.environ.get('SLURM_JOB_ID') == SESSION['slurm_job_id'], 'allocation changed'
    assert socket.gethostname() == SESSION['expected_hostname'], 'allocation node changed'
    failures=[]
    for attempt in range(3):
        try:
            state=subprocess.check_output(['scontrol','show','job','-o',SESSION['slurm_job_id']],
                text=True,stderr=subprocess.STDOUT,timeout=15)
            break
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as error:
            failures.append({'attempt':attempt,'type':type(error).__name__})
            if attempt==2:raise RuntimeError('allocation status unavailable after three bounded read-only queries; no GPU launch authorized') from error
            time.sleep(1)
    assert 'JobState=RUNNING' in state and 'NodeList='+socket.gethostname().split('.')[0] in state
    cutoff,end=allocation_cutoff(state,LAUNCH_CUTOFF,SESSION.get('closeout_buffer_s',1800))
    return {'job_id':SESSION['slurm_job_id'],'hostname':socket.gethostname(),'state':'RUNNING',
            'scheduler_end_unix_s':end,'effective_launch_cutoff_unix_s':cutoff,
            'verified_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'transient_query_failures':failures}


class ProcessMonitor:
    """Sample only the selected physical device and reject foreign ancestry."""
    def __init__(self, root, label, process, completion=None):
        import threading
        import pynvml
        self.nvml = pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByUUID(UUID)
        self.process = process
        self.stop = threading.Event()
        self.failure = None
        self.completion = completion
        self.completion_record = None
        self.seen_owned = set()
        self.path = Path(root)/'results/monitors'/(label+'.jsonl')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.spool_protocol = SESSION.get('monitor_spool_protocol')
        self.sample_path = self.path
        if self.spool_protocol is not None:
            assert self.spool_protocol == 'node_local_jsonl_v1', 'unknown monitor spool protocol'
            assert WORKSPACE.resolve().is_relative_to(Path('/tmp')), 'node-local workspace required'
            import tempfile
            spool = WORKSPACE/'monitor_spool'
            spool.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix='samples_', suffix='.jsonl', dir=spool)
            os.close(fd)
            self.sample_path = Path(name)
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()

    def owned(self, pid):
        seen = set()
        while pid > 1 and pid not in seen:
            if pid == self.process.pid:
                return True
            seen.add(pid)
            try:
                # CUDA/NVML may report a thread ID. Resolve its thread group
                # before following process parents; a thread's PPID can skip its own group leader.
                status=Path(f'/proc/{pid}/status').read_text()
                tgid=int(next(line.split()[1] for line in status.splitlines() if line.startswith('Tgid:')))
                if tgid!=pid:
                    pid=tgid
                    continue
                # /proc comm may contain spaces; fields after its final ')' are stable.
                fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
                pid = int(fields[1])
            except (OSError, ValueError):
                return None  # process disappeared between NVML and ancestry lookup
        return False

    def sample(self):
        nv = self.nvml
        with self.sample_path.open('w') as stream:
            while not self.stop.is_set():
                try:
                    pids = [p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(self.handle)]
                    ancestry = {str(p): self.owned(p) for p in pids}
                    identities={}
                    for p in pids:
                        try:
                            status=Path(f'/proc/{p}/status').read_text().splitlines()
                            identities[str(p)]={k:next((s.split(':',1)[1].strip() for s in status if s.startswith(k+':')),None)
                                                for k in ('Name','Tgid','PPid','Uid')}
                            identities[str(p)].update(session_id=os.getsid(p),process_group=os.getpgid(p))
                        except (OSError,ValueError):identities[str(p)]={'unavailable':True}
                    row = {'unix_ns': time.time_ns(), 'gpu_uuid': UUID, 'pids': pids,
                           'owned_ancestry': ancestry,
                           'process_identities':identities,
                           'sm_clock_mhz': nv.nvmlDeviceGetClockInfo(self.handle, nv.NVML_CLOCK_SM),
                           'memory_clock_mhz': nv.nvmlDeviceGetClockInfo(self.handle, nv.NVML_CLOCK_MEM),
                           'temperature_c': nv.nvmlDeviceGetTemperature(self.handle, nv.NVML_TEMPERATURE_GPU),
                           'power_w': nv.nvmlDeviceGetPowerUsage(self.handle)/1000}
                    if any(v is not True for v in ancestry.values()):
                        self.failure = 'foreign GPU process detected' if any(v is False for v in ancestry.values()) else 'GPU process ancestry unavailable'
                        row['rejection'] = self.failure
                        chains={}
                        for candidate,owned in ancestry.items():
                            if owned is True:continue
                            pid=int(candidate);seen=set();chain=[]
                            while pid>1 and pid not in seen and len(chain)<16:
                                seen.add(pid)
                                try:
                                    lines=Path(f'/proc/{pid}/status').read_text().splitlines()
                                    item={k:next((s.split(':',1)[1].strip() for s in lines if s.startswith(k+':')),None)
                                          for k in ('Name','Tgid','PPid','Uid')}
                                    item['pid']=pid;chain.append(item)
                                    tgid=int(item['Tgid']);pid=tgid if tgid!=pid else int(item['PPid'])
                                except (OSError,ValueError):break
                            chains[candidate]=chain
                        row['rejected_process_ancestry']=chains
                    ready = None
                    if self.completion and not self.failure:
                        from h200_actor_completion import inspect_ready,sha
                        self.seen_owned.update(int(p) for p,v in ancestry.items() if v is True)
                        self.seen_owned.update(int(item['Tgid']) for p,item in identities.items()
                            if ancestry[p] is True and item.get('Tgid'))
                        ready=inspect_ready(self.completion[1],row,self.owned,self.seen_owned)
                        if ready:
                            row.update(completion_actor_pid=ready['actor_pid'],completion_actor_owned=True,
                                completion_actor_start_ticks=ready['actor_start_ticks'],
                                completion_ready_sha256=sha(self.completion[1]['ready']))
                    stream.write(json.dumps(row)+'\n')
                    stream.flush()
                    if ready and not self.failure:
                        from h200_actor_completion import acknowledge
                        self.completion_record=acknowledge(*self.completion,ready,row)
                        self.stop.set()
                except Exception as error:
                    self.failure = 'isolation monitor error: '+str(error)
                if self.failure:
                    try:
                        os.killpg(self.process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    break
                self.stop.wait(SESSION.get('monitor_period_s', 0.05))

    def finish(self):
        self.stop.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():self.failure='isolation monitor did not stop within bound'
        publication = None
        if getattr(self, 'spool_protocol', None):
            publication = {'protocol': self.spool_protocol, 'local_source': str(self.sample_path),
                           'status': 'not_published_live_writer' if self.thread.is_alive() else 'pending'}
            if not self.thread.is_alive():
                try:
                    publication.update(publish_closed_monitor(self.sample_path, self.path))
                except Exception as error:
                    publication.update(status='failed', error=repr(error))
                    if not self.failure:self.failure='closed isolation monitor publication failed: '+repr(error)
        if self.completion and not self.completion_record and not self.failure:
            self.failure='synchronized actor completion boundary missing'
        return {'source': str(self.path), 'failure': self.failure,
                'coverage': 'sampled process ancestry and hardware state; arbitrarily short interference cannot be excluded',
                **({'publication':publication} if publication is not None else {}),
                **({'completion_boundary':self.completion_record,
                    'measurement_window':'startup through explicit synchronized actor completion; process teardown separate'}
                    if self.completion else {})}


def publish_closed_monitor(source, destination):
    """Publish immutable stopped-writer bytes; never snapshot a live monitor."""
    import shutil
    source, destination = Path(source), Path(destination)
    assert source != destination and source.is_file() and source.stat().st_size > 0
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    temporary = destination.with_name(destination.name+'.closed.tmp')
    assert not destination.exists(), 'monitor publication already exists'
    with source.open('rb') as original, temporary.open('xb') as target:
        shutil.copyfileobj(original, target)
    actual = hashlib.sha256(temporary.read_bytes()).hexdigest()
    assert expected == actual == hashlib.sha256(source.read_bytes()).hexdigest(), 'monitor bytes changed during publication'
    temporary.replace(destination)
    assert hashlib.sha256(destination.read_bytes()).hexdigest() == expected
    return {'status': 'closed_writer_bytes_verified', 'bytes': destination.stat().st_size,
            'sha256': expected, 'writer_stopped_before_copy': True}


def run(root, label, command, timeout=900, gpu=False, env=None, actor_completion=False, transport_completion=False, finite_completion=False, host_timing_completion=False):
    allocation_proof=verify_allocation()
    cutoff=allocation_proof['effective_launch_cutoff_unix_s'] if allocation_proof else LAUNCH_CUTOFF
    root = Path(root)
    if time.time() >= cutoff:
        return {'label': label, 'status': 'pending', 'reason': 'allocation closeout cutoff reached'}
    limit = min(timeout, max(1, int(cutoff-time.time())))
    log = root/'logs'/(label+'.log')
    if log.exists():
        raise FileExistsError('attempt label already exists: '+str(log))
    if gpu:
        if SESSION:
            import fcntl
            producer_lock=(WORKSPACE/'producer.lock').open('a')
            fcntl.flock(producer_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            import pynvml
            pynvml.nvmlInit();handle=pynvml.nvmlDeviceGetHandleByUUID(UUID)
            required=SESSION.get('idle_required_s',10)
            idle_start=time.monotonic();deadline=time.monotonic()+60;checks=[]
            while time.monotonic()-idle_start<required:
                pids=[p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)]
                checks.append({'unix_ns':time.time_ns(),'pids':pids})
                if pids:idle_start=time.monotonic()
                if time.monotonic()>deadline:
                    dump(root/'results/idle_checks'/(label+'.json'),{'passed':False,'samples':checks})
                    raise RuntimeError('selected GPU did not remain idle; no foreign process terminated')
                time.sleep(.25)
            dump(root/'results/idle_checks'/(label+'.json'),{'passed':True,'required_idle_s':required,'samples':checks})
        else:
            processes = subprocess.check_output(['nvidia-smi', '-i', UUID, '--query-compute-apps=gpu_uuid,pid',
                                                  '--format=csv,noheader'], text=True).strip()
            if processes:
                raise RuntimeError('GPU is not idle before '+label+': '+processes)
    if gpu:
        allocation_proof=verify_allocation()
        if allocation_proof:cutoff=min(cutoff,allocation_proof['effective_launch_cutoff_unix_s'])
    if time.time()>=cutoff:
        return {'label':label,'status':'pending','reason':'allocation closeout cutoff reached after startup guards'}
    limit=min(timeout,max(1,int(cutoff-time.time())))
    started = time.time()
    row = {'label': label, 'command': [str(c) for c in command], 'started_utc':
           datetime.datetime.now(datetime.timezone.utc).isoformat(), 'timeout_s': limit,
           'log': str(log.relative_to(root))}
    row['allocation_verification']=allocation_proof
    row['script_sha256']={}
    snapshots=root/'environment/source_snapshots'
    snapshots.mkdir(parents=True,exist_ok=True)
    from h200_source_snapshots import store as snapshot_source,pool_for_root
    source_pool=pool_for_root(root)
    row['source_snapshot_storage']={'pool':str(source_pool),
        'scope':'verified immutable source bytes; per-run regular-file hardlinks, not shared measurement/model state'}
    supervisor_sha=hashlib.sha256(SOURCE_AT_IMPORT).hexdigest()
    row['actual_loaded_supervisor_source_sha256']=supervisor_sha
    snapshot_source(snapshots,SOURCE_AT_IMPORT,source_pool)
    driver_source=getattr(sys.modules.get('__main__'),'SOURCE_AT_IMPORT',None)
    if isinstance(driver_source,bytes):
        driver_sha=hashlib.sha256(driver_source).hexdigest();row['actual_loaded_driver_source_sha256']=driver_sha
        snapshot_source(snapshots,driver_source,source_pool)
    row['orchestration_source_scope']='workspace files at command start; loaded driver/supervisor hashes separately identify executed imports; numerical tree remains immutable'
    row['numerical_source_root']=str(NUMERICAL_PACKAGE)
    row['source_freeze_identity']=SESSION.get('frozen_source_identity')
    row['orchestration_source_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (PACKAGE/'scripts').glob('shoreline_*.py') if p.name in ('shoreline_jobs.py','shoreline_campaign.py')}
    for name in ('h200_session.py','checkpoint_h200.py','shoreline_queue.py'):
        source=PACKAGE/'scripts'/name
        if source.exists():row['orchestration_source_sha256'][name]=hashlib.sha256(source.read_bytes()).hexdigest()
    for source in (NUMERICAL_PACKAGE/'scripts').glob('*.py'):
        content=source.read_bytes();digest=hashlib.sha256(content).hexdigest()
        row['script_sha256'][source.name]=digest
        snapshot_source(snapshots,content,source_pool)
    for name,digest in row['orchestration_source_sha256'].items():
        content=(PACKAGE/'scripts'/name).read_bytes()
        assert hashlib.sha256(content).hexdigest()==digest
        snapshot_source(snapshots,content,source_pool)
    row['script_snapshot_root']='environment/source_snapshots'
    if time.time()>=cutoff:
        row.update(status='pending',reason='allocation closeout cutoff reached before process spawn')
        dump(root/'results/processes'/(label+'.json'),row)
        return row
    limit=min(timeout,max(1,int(cutoff-time.time())))
    row['timeout_s']=limit
    completion=None
    child_env=env or environment()
    if actor_completion or transport_completion or finite_completion or host_timing_completion:
        assert sum(map(bool,(actor_completion,transport_completion,finite_completion,host_timing_completion)))==1
        entry=('h200_eager_worker_host_role.py' if host_timing_completion else
            'h200_eager_native_capture.py' if finite_completion else
            'h200_native_transport_probe.py' if transport_completion else 'h200_native_connector_capture.py')
        assert gpu and SESSION and any(Path(str(c)).name==entry for c in command)
        from h200_actor_completion import create,VARIABLE
        output=Path(command[command.index('--output')+1])
        kind=('native_eager_host_timing_v1' if host_timing_completion else
            'native_eager_finite_v1' if finite_completion else
            'known_data_transport' if transport_completion else 'connector')
        completion=create(root,label,SESSION,output,started+limit,kind=kind)
        child_env=dict(child_env,**{VARIABLE:str(completion[0])})
        row.update(actor_completion_required=True,actor_completion_spec=str(completion[0]))
        if transport_completion or finite_completion or host_timing_completion:row['actor_completion_kind']=kind
    print('START', label, flush=True)
    with log.open('w') as stream:
        process = subprocess.Popen(row['command'], cwd=PACKAGE, env=child_env,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        row['pid'] = process.pid
        monitor = ProcessMonitor(root, label, process, completion) if gpu and SESSION else None
        dump(root/'results/processes'/(label+'.json'), row)
        if gpu:dump(root/'results/current_process.json', row)
        try:
            deadline=started+limit
            while True:
                try:
                    code=process.wait(timeout=max(.01,min(15,deadline-time.time())))
                    break
                except subprocess.TimeoutExpired:
                    if SESSION:
                        try:
                            proof=verify_allocation()
                            deadline=min(deadline,proof['effective_launch_cutoff_unix_s'])
                            row['latest_allocation_verification']=proof
                        except (AssertionError,RuntimeError,KeyError,ValueError) as error:
                            row['allocation_stop_reason']=type(error).__name__+': '+str(error)
                            raise subprocess.TimeoutExpired(row['command'],limit)
                    if time.time()>=deadline:
                        raise subprocess.TimeoutExpired(row['command'],limit)
            row.update(exit_code=code, status='complete' if code == 0 else 'failed')
        except subprocess.TimeoutExpired:
            from h200_process_group import stop
            row['process_group_cleanup'] = stop(process)
            row.update(status='timeout', exit_code=process.returncode)
        # A launcher can exit while descendants still own its output stream.
        # Such an attempt cannot pass process provenance, even with exit zero.
        from h200_process_group import members, stop
        if members(process.pid):
            row['process_group_cleanup'] = stop(process)
            if row['status'] != 'timeout':
                row.update(status='rejected', reason='launcher exited with live process-group descendants')
        if monitor:
            row['monitor'] = monitor.finish()
            if monitor.failure:
                row.update(status='rejected', reason=monitor.failure)
    row['elapsed_s'] = time.time()-started
    row['log_sha256'] = hashlib.sha256(log.read_bytes()).hexdigest()
    with (root/'results/experiment_log.jsonl').open('a') as stream:
        stream.write(json.dumps(row)+'\n')
    dump(root/'results/processes'/(label+'.json'), row)
    if gpu:dump(root/'results/current_process.json', {'status': 'idle', 'last_attempt': label})
    print('END', label, row['status'], round(row['elapsed_s'], 2), flush=True)
    return row


def python_command(script, *arguments):
    return [PYTHON, NUMERICAL_PACKAGE/'scripts'/script, *arguments]


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--label', required=True)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--actor-completion', action='store_true')
    parser.add_argument('--transport-completion', action='store_true')
    parser.add_argument('--finite-completion', action='store_true')
    parser.add_argument('--host-timing-completion', action='store_true')
    parser.add_argument('--timeout', type=int, default=900)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    assert command
    outcome = run(args.root, args.label, command, args.timeout, args.gpu,
                  actor_completion=args.actor_completion,transport_completion=args.transport_completion,
                  finite_completion=args.finite_completion,host_timing_completion=args.host_timing_completion)
    sys.exit(0 if outcome['status'] == 'complete' else 1)
