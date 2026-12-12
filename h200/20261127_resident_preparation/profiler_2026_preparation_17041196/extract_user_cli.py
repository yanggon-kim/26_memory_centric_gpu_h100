"""Exclusive user-owned extraction of a pinned NVIDIA deb; no package scripts."""
import datetime as dt
import hashlib
import json
import posixpath
from pathlib import Path, PurePosixPath
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
ASSET = Path('/storage/scratch1/6/jkim4112/tools/nsight-systems/2026.6.1.251')
EXPECTED = '3455b6832266542fcf3b5a4c60a3abcdd1340444c7307c9ad20731efbeb0686a'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def confined(name):
    normalized = posixpath.normpath(name)
    assert not PurePosixPath(normalized).is_absolute()
    assert normalized != '..' and not normalized.startswith('../')
    return normalized


def main():
    package = ASSET / 'package.deb'
    assert sha(package) == EXPECTED
    members = subprocess.check_output(['ar', 't', str(package)], text=True).splitlines()
    assert members == ['debian-binary', 'control.tar.gz', 'data.tar.gz']
    payload = ASSET / 'data.tar.gz'
    with payload.open('xb') as stream:
        subprocess.run(['ar', 'p', str(package), 'data.tar.gz'], stdout=stream, check=True, timeout=60)
    destination = ASSET / 'user_extract'
    destination.mkdir(exist_ok=False)
    with tarfile.open(payload, 'r:gz') as archive:
        entries = archive.getmembers()
        assert 0 < len(entries) < 20000
        assert sum(entry.size for entry in entries) < 4 * 1024**3
        for entry in entries:
            name = confined(entry.name)
            assert entry.isfile() or entry.isdir() or entry.issym() or entry.islnk()
            if entry.issym():
                assert not PurePosixPath(entry.linkname).is_absolute()
                confined(posixpath.join(posixpath.dirname(name), entry.linkname))
            elif entry.islnk():
                confined(entry.linkname)
            entry.uid = entry.gid = 0
            entry.uname = entry.gname = ''
            entry.mode &= 0o777
        archive.extractall(destination, members=entries, numeric_owner=False)
    files = []
    for path in sorted(destination.rglob('*')):
        if path.is_symlink():
            assert path.resolve().is_relative_to(destination)
            files.append(dict(path=str(path.relative_to(destination)), kind='symlink', target=str(path.readlink())))
        elif path.is_file():
            files.append(dict(path=str(path.relative_to(destination)), kind='file', bytes=path.stat().st_size, sha256=sha(path)))
    binaries = list(destination.glob('opt/nvidia/nsight-systems-cli/*/target-linux-x64/nsys'))
    assert len(binaries) == 1
    version = subprocess.run([str(binaries[0]), '--version'], capture_output=True, text=True, timeout=30)
    assert version.returncode == 0 and '2026.6.1.251' in version.stdout
    result = dict(created_utc=dt.datetime.now(dt.timezone.utc).isoformat(), package_sha256=EXPECTED,
        payload_sha256=sha(payload), root=str(destination), nsys=str(binaries[0]),
        version_stdout=version.stdout, version_stderr=version.stderr, files=files,
        status='user_owned_extraction_and_CPU_version_check_passed',
        scope='No maintainer scripts, system installation, driver change, GPU capture or compatibility qualification.')
    with (HERE / 'results/user_extraction.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print({k: result[k] for k in ('status', 'nsys', 'version_stdout', 'scope')})


if __name__ == '__main__':
    main()
