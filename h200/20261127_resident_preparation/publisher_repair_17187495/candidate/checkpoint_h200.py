#!/usr/bin/env python3
"""Publish compact H200 evidence; keep raw databases and archives outside Git."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

PACKAGE = Path(__file__).resolve().parents[1]
TEXT = {'.py', '.sh', '.json', '.jsonl', '.csv', '.md', '.log', '.txt', '.cmake', '.cu', '.h', '.cpp', '.patch', '.sha256', '.sass', '.ptx', '.config'}
SECRETS = [re.compile(rb'hf_[A-Za-z0-9]{25,}'),
           re.compile(rb'gh[pousr]_[A-Za-z0-9]{25,}'),
           re.compile(rb'github_pat_[A-Za-z0-9_]{30,}'),
           re.compile(rb'(?i)Authorization[\"\s:]+Bearer\s+[A-Za-z0-9._-]{15,}')]


def git(*args):
    # Non-cooperating optional index refreshes can briefly overlap our flock.
    # Retry only Git's explicit index.lock collision, never remove the lock or
    # retry commits/pushes and other failures with uncertain outcomes.
    deadline = time.monotonic() + 60
    while True:
        result = subprocess.run(['git', *args], cwd=PACKAGE, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if result.returncode == 0:
            return result.stdout.strip()
        collision = (args and args[0] == 'add' and
                     "index.lock': File exists" in result.stderr and
                     'fatal: Unable to create ' in result.stderr)
        if not collision or time.monotonic() >= deadline:
            raise subprocess.CalledProcessError(result.returncode, result.args,
                                                result.stdout, result.stderr)
        time.sleep(min(.5, max(0, deadline-time.monotonic())))


def verify_remote_commit(commit, attempts=8, budget_s=60):
    """Require the exact remote SHA within bounded reads; never retry writes.

    R28 observed four stale predecessor reads after a successful push. Retain
    every observation and allow read propagation time, without accepting an
    ancestor, descendant, absent branch or persistent mismatch as success.
    """
    assert attempts > 0 and 0 < budget_s <= 60
    observations=[];deadline=time.monotonic()+budget_s
    for attempt in range(attempts):
        remaining=deadline-time.monotonic()
        if remaining<=0:break
        try:
            result=subprocess.run(['git','ls-remote','origin','refs/heads/codex/h200-phase01'],
                cwd=PACKAGE,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=min(10,remaining))
            remote=result.stdout.split()[0] if result.returncode==0 and result.stdout.split() else None
            observations.append({'attempt':attempt,'returncode':result.returncode,'remote':remote})
            if remote==commit:return observations
        except subprocess.TimeoutExpired:
            observations.append({'attempt':attempt,'error':'TimeoutExpired'})
        if attempt+1<attempts:
            remaining=deadline-time.monotonic()
            if remaining<=0:break
            time.sleep(min(2**attempt,8,remaining))
    raise RuntimeError('remote verification failed: '+json.dumps({'expected':commit,'observations':observations}))


def scan_staged(package=PACKAGE):
    """Inspect immutable index objects with one Git reader, including binary data.

    NUL-delimited raw diff records also preserve unusual path names. Read the
    staged object, rather than the possibly newer working file. Deleted paths
    have no new object and remain excluded as in the previous scanner.
    """
    raw=subprocess.check_output(['git','diff','--cached','--raw','-z','--no-abbrev',
                                 '--no-renames','--diff-filter=d'],cwd=package)
    records=raw.split(b'\0')
    assert records[-1]==b'' and (len(records)-1)%2==0,'malformed staged diff'
    if len(records)==1:return
    reader=subprocess.Popen(['git','cat-file','--batch'],cwd=package,
                            stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        for offset in range(0,len(records)-1,2):
            metadata,name=records[offset:offset+2]
            fields=metadata.split()
            assert len(fields)==5 and fields[0].startswith(b':'),'malformed staged metadata'
            oid=fields[3]
            assert oid and set(oid)!={48},'unresolved staged object'
            reader.stdin.write(oid+b'\n');reader.stdin.flush()
            header=reader.stdout.readline().split()
            assert len(header)==3 and header[0]==oid,'staged object read failed'
            size=int(header[2]);content=reader.stdout.read(size)
            assert len(content)==size and reader.stdout.read(1)==b'\n','truncated staged object'
            if any(pattern.search(content) for pattern in SECRETS):
                raise RuntimeError('Secret pattern in staged file; publication refused: '+name.decode(errors='replace'))
    finally:
        reader.stdin.close();reader.stdout.close()
        if reader.poll() is None:
            try:reader.wait(timeout=10)
            except subprocess.TimeoutExpired:
                reader.terminate();reader.wait(timeout=10)
    assert reader.returncode==0,'Git object reader failed'


def commit_staged_tree(message):
    """Commit only the scanned index without a whole-worktree stat refresh.

    Caller holds h200_checkpoint.lock. No write is retried. update-ref requires
    the exact original parent, so an independent branch advance is preserved.
    Unstaged results are excluded. This opt-in protocol is for large remote
    worktrees; configured post-commit hooks still run. Pre-commit and
    message-editing hooks require the porcelain protocol and fail closed here.
    """
    branch = git('symbolic-ref', '--quiet', 'HEAD')
    assert branch == 'refs/heads/codex/h200-phase01'
    hooks = Path(git('rev-parse', '--git-path', 'hooks'))
    if not hooks.is_absolute():
        hooks = PACKAGE / hooks
    for name in ('pre-commit','prepare-commit-msg','commit-msg'):
        hook = hooks / name
        assert not (hook.is_file() and os.access(hook, os.X_OK)), 'staged-tree protocol cannot bypass ' + name
    parent = git('rev-parse', 'HEAD')
    tree = git('write-tree')
    scan_staged(PACKAGE)
    assert git('write-tree') == tree, 'index changed while staged objects were scanned'
    if tree == git('rev-parse', parent + '^{tree}'):
        return parent
    commit = git('commit-tree', tree, '-p', parent, '-m', message)
    assert git('rev-parse', commit + '^{tree}') == tree
    assert git('rev-list', '--parents', '-n', '1', commit).split() == [commit, parent]
    assert git('symbolic-ref', '--quiet', 'HEAD') == branch, 'branch changed during checkpoint'
    git('update-ref', '-m', message, branch, commit, parent)
    git('hook', 'run', '--ignore-missing', 'post-commit')
    assert git('rev-parse', 'HEAD') == commit
    return commit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, action='append', required=True)
    p.add_argument('--message', required=True)
    p.add_argument('--push', action='store_true')
    p.add_argument('--commit-protocol', choices=('porcelain_v1','staged_tree_v1'), default='porcelain_v1')
    a = p.parse_args()
    lock = (PACKAGE/'.git/h200_checkpoint.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    assert git('branch', '--show-current') == 'codex/h200-phase01'
    cached_raw = {}
    for root in a.root:
        inventory=root/'results/checkpoint_raw_inventory.json'
        if inventory.exists():
            cached_raw.update({x['path']:x for x in json.loads(inventory.read_text()).get('raw_artifacts',[])})
        manifest=root/'results/shoreline_case_manifest.json'
        if manifest.exists():
            data=json.loads(manifest.read_text());attempts=[]
            for source in sorted((root/'results/processes').glob('*.json')):
                row=json.loads(source.read_text())
                attempts.append({'id':row['label'],'status':row.get('status','running'),
                    'source':str(source.relative_to(root)),
                    'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                    'gpu_execution':bool(row.get('monitor')),'exit_code':row.get('exit_code'),
                    'numerical_source_freeze':row.get('source_freeze_identity')})
            data['attempts']=attempts
            manifest.write_text(json.dumps(data,indent=2)+'\n')
    candidates = list((PACKAGE/'scripts').glob('*.py')) + [PACKAGE/'h200/README.md',
        PACKAGE/'docs/h200_measurement_limitations_20261125.md']
    for root in a.root:
        root = root.resolve()
        assert root.is_relative_to(PACKAGE/'h200'), 'H200 root required'
        candidates += [x for x in root.rglob('*') if x.is_file() and not x.is_symlink()]
    selected, omitted = [], []
    for path in sorted(set(candidates)):
        if '__pycache__' in path.parts or '.control' in path.parts or path.name.endswith('.tmp'):
            continue
        if path.suffix not in TEXT | {'.png', '.pdf'} or path.stat().st_size > 8*1024**2:
            name=str(path.relative_to(PACKAGE));stat=path.stat();prior=cached_raw.get(name,{})
            content_hash=prior.get('sha256') if prior.get('bytes')==stat.st_size and prior.get('mtime_ns')==stat.st_mtime_ns else None
            omitted.append({'path':name, 'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns,
                            'sha256':content_hash or hashlib.sha256(path.read_bytes()).hexdigest(),
                            'storage':'persistent workspace; excluded from public Git'})
            continue
        content = path.read_bytes()
        if path.suffix in TEXT and any(s.search(content) for s in SECRETS):
            raise RuntimeError('Secret pattern found; publication refused: '+str(path.relative_to(PACKAGE)))
        selected.append(str(path.relative_to(PACKAGE)))
    for root in a.root:
        inventory = root/'results/checkpoint_raw_inventory.json'
        inventory.parent.mkdir(parents=True, exist_ok=True)
        inventory.write_text(json.dumps({'raw_artifacts':omitted},indent=2)+'\n')
        selected.append(str(inventory.resolve().relative_to(PACKAGE)))
    # Explicit paths permit compact JSON in historically ignored results directories.
    for start in range(0, len(selected), 100):
        git('add', '-f', '--', *selected[start:start+100])
    staged = git('diff', '--cached', '--name-only').splitlines()
    # Removed generated aggregates have no index blob to scan. Their bounded
    # replacement shards still pass the same staged-content secret checks.
    scan_staged(PACKAGE)
    if staged:
        if a.commit_protocol == 'staged_tree_v1':
            commit_staged_tree(a.message)
        else:
            print(git('commit', '-q', '-m', a.message), flush=True)
    commit = git('rev-parse', 'HEAD')
    remote_observations = []
    if a.push:
        subprocess.run(['git', 'push', 'origin', 'HEAD:refs/heads/codex/h200-phase01'], cwd=PACKAGE, check=True)
        remote_observations = verify_remote_commit(commit)
    print(json.dumps({'commit': commit, 'remote_verified': a.push,
                      'remote_verification_observations':remote_observations,
                      'commit_protocol':a.commit_protocol, 'selected_files': len(selected), 'omitted_raw_file_count': len(omitted)}), flush=True)
    for root in a.root:
        pause = root/'.control/pause_after_checkpoint'
        if pause.exists():
            pause.unlink()
            print('Requested safe case boundary reached; checkpoint published before scheduler stop.',flush=True)
            raise SystemExit(75)


if __name__ == '__main__':
    main()
