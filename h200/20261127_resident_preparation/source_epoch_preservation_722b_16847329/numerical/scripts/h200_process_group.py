"""Bound cleanup of a supervised new-session process group before log sealing."""
import os
from pathlib import Path
import signal
import time


def members(pgid):
    if type(pgid) is not int or pgid <= 1 or pgid == os.getpgrp():
        raise ValueError('cleanup requires a distinct supervised process group')
    found = []
    for path in Path('/proc').glob('[0-9]*'):
        try:
            fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
            if int(fields[2]) != pgid or fields[0] == 'Z':
                continue
            if path.stat().st_uid != os.getuid() or int(fields[3]) != pgid:
                raise RuntimeError('process group ownership/session mismatch')
            found.append(int(path.name))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return sorted(found)


def stop(process, grace_s=15, kill_grace_s=5):
    """Stop every live writer in the Popen(start_new_session=True) group.

    Reaping the launcher does not prove that its children stopped. Zombies are
    retained by their OS parent but cannot write; all live members must vanish.
    Ownership or unresolved cleanup fails closed before the caller hashes logs.
    """
    if grace_s <= 0 or kill_grace_s <= 0:
        raise ValueError('positive cleanup deadlines required')
    pgid = process.pid
    initial = members(pgid)
    signals = []
    for number, budget in ((signal.SIGTERM, grace_s), (signal.SIGKILL, kill_grace_s)):
        if members(pgid):
            try:
                os.killpg(pgid, number)
                signals.append(int(number))
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + budget
        while members(pgid) and time.monotonic() < deadline:
            process.poll()
            time.sleep(.05)
        if not members(pgid):
            break
    process.wait(timeout=kill_grace_s)
    remaining = members(pgid)
    if remaining:
        raise RuntimeError('supervised process group still has live writers: ' + repr(remaining))
    return dict(pgid=pgid, initial_live_pids=initial, signals=signals,
                remaining_live_pids=remaining, cleanup_complete=True,
                launcher_returncode=process.returncode,
                scope='Live owned process group stopped before log hashing; not GPU qualification')
