"""Unactivated publication recovery: journal arms; bound and reap publishers."""
import datetime as dt
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(data, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def journal(root, message):
    """Results/monitors are already retained; this records deferred publication."""
    path = Path(root) / 'results/publication_journal.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        stream.write(json.dumps(dict(observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            message=message, status='retained_locally_pending_comparison_boundary')) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def group_members(pgid):
    members = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
            if int(fields[2]) == pgid and fields[0] != 'Z':
                members.append(int(path.name))
        except (OSError, ValueError, IndexError):
            continue
    return sorted(members)


def cleanup_group(pgid, grace_s):
    if group_members(pgid):
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + grace_s
    while group_members(pgid) and time.monotonic() < deadline:
        time.sleep(.05)
    if group_members(pgid):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + grace_s
    while group_members(pgid) and time.monotonic() < deadline:
        time.sleep(.05)
    return group_members(pgid)


def run_tree(command, receipt, *, timeout_s, grace_s=5):
    """One attempt, inherited output, explicit orphan evidence, no write retry."""
    if not command or timeout_s <= 0 or grace_s <= 0:
        raise ValueError('nonempty command and positive publication/cleanup budgets required')
    receipt = Path(receipt)
    if receipt.exists():
        raise FileExistsError(receipt)
    state = dict(command=list(map(str, command)), status='starting',
                 timeout_s=timeout_s, grace_s=grace_s, attempts=1)
    write(receipt, state)
    process = subprocess.Popen(state['command'], start_new_session=True)
    state.update(pid=process.pid, pgid=process.pid, status='running')
    previous = {}

    def interrupted(number, frame):
        raise SystemExit(128 + number)

    failure = None
    try:
        for number in (signal.SIGINT, signal.SIGTERM):
            previous[number] = signal.signal(number, interrupted)
        write(receipt, state)
        code = process.wait(timeout=timeout_s)
        if code:
            raise subprocess.CalledProcessError(code, state['command'])
        if group_members(process.pid):
            raise RuntimeError('publisher exited with live descendants')
        state['status'] = 'completed'
    except BaseException as error:
        failure = error
        state.update(status='failed', error=repr(error))
        raise
    finally:
        # Cleanup is also mandatory after interruption and a nonzero exit.
        for number in previous:
            signal.signal(number, signal.SIG_IGN)
        remaining = cleanup_group(process.pid, grace_s)
        try:
            process.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            pass
        state.update(returncode=process.returncode, remaining_pids=remaining,
                     cleanup_complete=not remaining,
                     finished_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        try:
            write(receipt, state)
        finally:
            for number, handler in previous.items():
                signal.signal(number, handler)
        if remaining and failure is None:
            raise RuntimeError('publication cleanup unresolved: ' + repr(remaining))
    return state


def publish(root, message, timeout_s=900):
    root = Path(root).resolve()
    repo = next(p for p in root.parents if (p / '.git').is_dir())
    receipt = root / 'results/publications' / (str(time.time_ns()) + '.json')
    return run_tree([sys.executable, repo / 'scripts/checkpoint_h200.py',
        '--root', root, '--message', message, '--push'], receipt, timeout_s=timeout_s)


def assert_publishers_stopped(roots):
    """Parent gate before any archive; timed-out writers cannot be overlooked."""
    for root in roots:
        for receipt in Path(root).rglob('results/publications/*.json'):
            state = json.loads(receipt.read_text())
            if state.get('pgid'):
                assert not group_members(state['pgid']), 'live publisher: ' + str(receipt)
            assert state.get('cleanup_complete'), 'unresolved publication cleanup: ' + str(receipt)
