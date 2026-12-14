"""Explicit user-owned Nsight admission; no fallback when a binding is present."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess

PROTOCOL = 'nsight_cli_user_bundle_v1'


def requested_plan(args):
    path = getattr(args, 'nsight_toolchain_plan', None)
    digest = getattr(args, 'nsight_toolchain_sha256', None)
    assert (path is None) == (digest is None), 'profiler plan and SHA256 must be supplied together'
    if path is None:
        return None
    assert isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest)
    return Path(path), digest


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_plan(path, expected):
    path = Path(path).resolve()
    assert sha(path) == expected, 'profiler plan hash mismatch'
    plan = json.loads(path.read_text())
    assert plan['protocol'] == PROTOCOL
    assert plan['tool_id'] == 'nsight-systems-cli-2026.6.1.251'
    assert len(plan['package_sha256']) == 64 and all(c in '0123456789abcdef' for c in plan['package_sha256'])
    assert plan['version_stdout'].startswith('NVIDIA Nsight Systems version 2026.6.1.251-')
    root = Path(plan['bundle_root'])
    assert root.is_absolute() and root.resolve() == root and root.is_dir()
    entries = plan['files']
    assert 0 < len(entries) < 20000
    assert len({row['path'] for row in entries}) == len(entries)
    for row in entries:
        relative = Path(row['path'])
        assert not relative.is_absolute() and '..' not in relative.parts
        assert row['kind'] in ('file', 'symlink')
    selected = Path(plan['nsys_relative'])
    assert not selected.is_absolute() and '..' not in selected.parts
    selected_rows = [row for row in entries if row['path'] == str(selected)]
    assert len(selected_rows) == 1 and selected_rows[0]['kind'] == 'file'
    assert selected_rows[0]['sha256'] == plan['nsys_sha256']
    return path, plan, root


def verify_bundle(plan, root):
    expected = {row['path']: row for row in plan['files']}
    actual = {str(path.relative_to(root)) for path in root.rglob('*') if path.is_file() or path.is_symlink()}
    assert actual == set(expected), 'profiler bundle file set changed'
    for relative, row in expected.items():
        path = root / relative
        if row['kind'] == 'symlink':
            assert path.is_symlink() and str(path.readlink()) == row['target']
            assert path.resolve().is_relative_to(root), 'profiler symlink escapes bundle'
        else:
            assert not path.is_symlink() and path.is_file()
            assert path.stat().st_size == row['bytes'] and sha(path) == row['sha256'], 'profiler bundle file changed'
    binary = root / plan['nsys_relative']
    assert binary.resolve().is_relative_to(root) and binary.is_file()
    assert sha(binary) == plan['nsys_sha256']
    return binary


def admit(plan_path, expected_sha256, job, hostname):
    assert job.isdigit() and os.environ.get('SLURM_JOB_ID') == job
    assert socket.gethostname() == hostname
    path, plan, root = load_plan(plan_path, expected_sha256)
    binary = verify_bundle(plan, root)
    version = subprocess.run([str(binary), '--version'], capture_output=True, text=True, timeout=30)
    assert version.returncode == 0 and version.stdout == plan['version_stdout'] and not version.stderr
    return dict(protocol=PROTOCOL, job_id=job, hostname=hostname,
        verified_utc=dt.datetime.now(dt.timezone.utc).isoformat(), plan_path=str(path),
        plan_sha256=expected_sha256, bundle_root=str(root), file_count=len(plan['files']),
        nsys=str(binary), nsys_sha256=sha(binary), version_stdout=version.stdout,
        package_sha256=plan['package_sha256'], GPU_execution=False,
        scope='User-owned bundle/source/version admission only. No driver compatibility or trace completeness qualification.')


def resolve(session):
    binding = session.get('nsight_toolchain')
    if binding is None:
        return str(Path(session['cuda_home']) / 'bin/nsys')
    assert binding['protocol'] == PROTOCOL
    assert binding['job_id'] == session['slurm_job_id']
    assert binding['hostname'] == session['expected_hostname']
    _, plan, root = load_plan(binding['plan_path'], binding['plan_sha256'])
    binary = root / plan['nsys_relative']
    assert binary.resolve().is_relative_to(root) and not binary.is_symlink()
    assert binding['bundle_root'] == str(root) and binding['nsys'] == str(binary)
    assert binding['package_sha256'] == plan['package_sha256']
    assert binding['version_stdout'] == plan['version_stdout']
    assert binding['nsys_sha256'] == plan['nsys_sha256'] == sha(binary), 'profiler binary changed'
    assert binding['file_count'] == len(plan['files'])
    return str(binary)
