"""Atomic host metadata only; first-token publication is NOT KV readiness."""
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile


class Channel:
    def __init__(self,root,role,descriptor_sha256,request_ids):
        self.root=Path(root);self.role=role;self.descriptor_sha256=descriptor_sha256
        assert role in ('producer','consumer')
        assert len(descriptor_sha256)==64 and all(c in '0123456789abcdef' for c in descriptor_sha256)
        assert not self.root.is_symlink() and self.root.is_dir()
        assert self.root.stat().st_uid==os.getuid()
        self.allowed=frozenset(request_ids)
        assert self.allowed and len(self.allowed)==len(request_ids)
        assert all(type(rid) is str and rid for rid in self.allowed)

    def path(self,kind,rid):
        assert rid in self.allowed and kind in ('first','complete')
        return self.root/(kind+'_'+hashlib.sha256(rid.encode()).hexdigest()+'.json')

    def put(self,kind,rid,value):
        assert self.role==('producer' if kind=='first' else 'consumer')
        assert value['request_id']==rid
        target=self.path(kind,rid)
        encoded=(json.dumps(dict(descriptor_sha256=self.descriptor_sha256,kind=kind,
            payload=value),allow_nan=False,separators=(',',':'))+'\n').encode()
        temporary=None
        try:
            with tempfile.NamedTemporaryFile(prefix='.owned_message_',dir=self.root,delete=False) as stream:
                temporary=Path(stream.name);stream.write(encoded);stream.flush();os.fsync(stream.fileno())
            os.link(temporary,target)  # Never overwrite a previous request event.
        finally:
            if temporary is not None:temporary.unlink(missing_ok=True)

    def read(self,kind,rid):
        path=self.path(kind,rid)
        try:info=path.lstat()
        except FileNotFoundError:return None
        assert stat.S_ISREG(info.st_mode) and info.st_uid==os.getuid(), 'unowned or nonregular message'
        record=json.loads(path.read_text())
        assert record['descriptor_sha256']==self.descriptor_sha256 and record['kind']==kind
        assert record['payload']['request_id']==rid
        return record['payload']

    def put_first(self,rid,value):self.put('first',rid,value)
    def ready(self,rid):return self.read('first',rid)
    def put_complete(self,rid,value):self.put('complete',rid,value)
    def completion(self,rid):return self.read('complete',rid)
