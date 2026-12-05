"""Immutable source-byte snapshots; share inodes, never measurement state."""
import hashlib
import os
from pathlib import Path
import stat
import tempfile


def pool_for_root(root):
    root=Path(root).resolve()
    for parent in (root,*root.parents):
        if parent.name=='h200':return parent/'.source_snapshot_pool'
    # Isolated CPU fixtures and external scratch roots never touch the repo.
    return root.parent/'.source_snapshot_pool'


def regular_bytes(path,expected):
    info=path.lstat()
    assert stat.S_ISREG(info.st_mode) and info.st_uid==os.getuid(), 'source object must be an owned regular file'
    content=path.read_bytes()
    assert hashlib.sha256(content).hexdigest()==expected, 'source object hash mismatch'
    return content


def store(directory,content,pool):
    """Atomically install one verified, read-only source object and run link.

    Archives already emit independent regular members for every pathname.
    Existing source bytes, timestamps and modes are never rewritten. Link
    counts can grow; no tensor, cache state, outputs or timing is shared.
    """
    assert isinstance(content,bytes)
    directory=Path(directory);pool=Path(pool)
    for folder in (directory,pool):
        assert not folder.is_symlink(), 'source directory cannot be a symlink'
        folder.mkdir(parents=True,exist_ok=True)
        info=folder.lstat();assert stat.S_ISDIR(info.st_mode) and info.st_uid==os.getuid()
    digest=hashlib.sha256(content).hexdigest();target=directory/(digest+'.py');obj=pool/(digest+'.py')
    if obj.exists() or obj.is_symlink():regular_bytes(obj,digest)
    else:
        temporary=None
        try:
            with tempfile.NamedTemporaryFile(prefix='.source_',suffix='.tmp',dir=pool,delete=False) as stream:
                temporary=Path(stream.name);stream.write(content);stream.flush();os.fsync(stream.fileno())
            temporary.chmod(0o444)
            try:os.link(temporary,obj)
            except FileExistsError:regular_bytes(obj,digest)
        finally:
            if temporary is not None:temporary.unlink(missing_ok=True)
    regular_bytes(obj,digest)
    if target.exists() or target.is_symlink():regular_bytes(target,digest)
    else:
        try:os.link(obj,target)
        except FileExistsError:regular_bytes(target,digest)
    assert regular_bytes(target,digest)==content
    return target
