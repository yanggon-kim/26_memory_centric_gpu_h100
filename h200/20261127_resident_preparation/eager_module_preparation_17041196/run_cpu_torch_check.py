"""Bounded CPU-only fixture with startup diagnostics and owned process cleanup."""
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import time

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    spec = importlib.util.spec_from_file_location('cpu_fixture_cleanup', REPO / 'scripts/h200_process_group.py')
    groups = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(groups)
    log = HERE / 'logs/CPU_torch_suite_v3.log'
    receipt = HERE / 'results/CPU_torch_suite_v3.json'
    assert not log.exists() and not receipt.exists()
    fixture = HERE / 'test_semantic_torch.py'
    source = HERE / 'candidate/h200_finite_eager_semantics.py'
    hashes = {str(path):sha(path) for path in (fixture, source)}
    code = 'import faulthandler,runpy; faulthandler.dump_traceback_later(60,repeat=True); runpy.run_path(' + repr(str(fixture)) + ',run_name="__main__")'
    command = ['/storage/scratch1/6/jkim4112/envs/h200_priority_20261125/bin/python', '-B', '-c', code]
    environment = os.environ.copy()
    environment.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    state = dict(started_utc=dt.datetime.now(dt.timezone.utc).isoformat(), command=command,
                 timeout_s=600, status='starting_CPU_fixture', source_sha256=hashes,
                 scope='Pinned PyTorch CPU fixtures only; no visible CUDA devices and every test asserts CUDA remains uninitialized.')
    write(receipt, state)
    started = time.monotonic()
    process = None
    try:
        with log.open('x') as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True, env=environment)
            state.update(pid=process.pid, status='running_CPU_fixture')
            write(receipt, state)
            try:
                state['returncode'] = process.wait(timeout=600)
            except subprocess.TimeoutExpired as error:
                state.update(status='CPU_fixture_timeout', error=repr(error))
            finally:
                state['cleanup'] = groups.stop(process, grace_s=5, kill_grace_s=5)
        state['returncode'] = process.returncode
        assert all(sha(path) == value for path, value in hashes.items()), 'fixture/source changed during CPU execution'
        assert state['cleanup']['cleanup_complete'] and not state['cleanup']['remaining_live_pids']
        assert process.returncode == 0
        text = log.read_text(errors='replace')
        match = re.search(r'Ran (\d+) tests', text)
        assert match and int(match[1]) == 8 and re.search(r'\nOK\s*$', text)
        state.update(status='eight_actual_CPU_torch_hook_tests_passed', tests=8)
    except BaseException as error:
        if state['status'] != 'CPU_fixture_timeout':
            state.update(status='CPU_fixture_rejected', error=repr(error))
        raise
    finally:
        state['elapsed_s'] = time.monotonic() - started
        if log.exists():
            state['log_sha256'] = sha(log)
        write(receipt, state)
    print({key:state[key] for key in ('status', 'tests', 'elapsed_s')})


if __name__ == '__main__':
    main()
