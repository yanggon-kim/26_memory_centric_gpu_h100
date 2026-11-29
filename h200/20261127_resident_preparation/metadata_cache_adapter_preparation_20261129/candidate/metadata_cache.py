"""Explicit exact-byte package METADATA cache; no installed package edits.

Prospective startup adapter. Default Python behavior is unchanged until install
is called. Actual rental/version/device/output qualification remains external.
"""
import email.parser
import hashlib
import importlib.metadata as metadata
import io
import json
import os
from pathlib import Path
import stat
import threading

SOURCE_AT_IMPORT=Path(__file__).read_bytes()


def canonical(path):return os.path.realpath(os.fspath(path))


class Cache:
    def __init__(self,spec,emit=None):
        assert spec['schema_version']==1
        original=Path(spec['original_path']);copy=Path(spec['verified_copy'])
        assert original.name=='METADATA' and original.parent.name.endswith('.dist-info')
        current=original.stat();expected=spec['source_stat']
        assert stat.S_ISREG(current.st_mode)
        for key,actual in [('inode',current.st_ino),('size',current.st_size),
                           ('mtime_ns',current.st_mtime_ns),('uid',current.st_uid)]:
            assert expected[key]==actual, 'installed metadata identity changed: '+key
        info=copy.lstat();assert stat.S_ISREG(info.st_mode) and info.st_uid==os.getuid()
        data=copy.read_bytes();assert len(data)==spec['bytes']
        assert hashlib.sha256(data).hexdigest()==spec['sha256'], 'metadata cache hash mismatch'
        # Match PathDistribution's UTF8 text/universal-newline semantics.
        self.text=io.TextIOWrapper(io.BytesIO(data),encoding='utf-8').read()
        parsed=email.parser.Parser().parsestr(self.text)
        assert parsed['Version']==spec['version']
        assert parsed['Name'].replace('-','_').lower()==spec['package'].replace('-','_').lower()
        self.path=canonical(original.parent);self.basename=original.parent.name
        self.spec=spec;self.emit=emit;self.hits=0;self.original=None;self.wrapper=None
        self.lock=threading.Lock()

    def install(self):
        assert self.original is None, 'cache already installed'
        assert not getattr(metadata.PathDistribution.read_text,'_h200_metadata_cache',False), 'another cache is installed'
        original=metadata.PathDistribution.read_text;self.original=original
        def read_text(distribution,filename):
            try:path=distribution._path
            except AttributeError:return original(distribution,filename)
            # Other distributions/filenames take the original route. No source
            # METADATA data read is performed for the exact verified target.
            try:matches=filename=='METADATA' and Path(path).name==self.basename and canonical(path)==self.path
            except TypeError:matches=False
            if not matches:return original(distribution,filename)
            with self.lock:
                self.hits+=1;first=self.hits==1
            if first and self.emit is not None:
                self.emit(dict(event='verified_metadata_cache_hit',pid=os.getpid(),
                    original_path=self.spec['original_path'],sha256=self.spec['sha256'],
                    helper_sha256=hashlib.sha256(SOURCE_AT_IMPORT).hexdigest(),
                    scope='Exact metadata bytes from cache; no GPU operations or installed package changes'))
            return self.text
        read_text._h200_metadata_cache=True
        self.wrapper=read_text;metadata.PathDistribution.read_text=read_text
        return self

    def restore(self):
        assert self.original is not None
        assert metadata.PathDistribution.read_text is self.wrapper, 'foreign metadata replacement retained'
        metadata.PathDistribution.read_text=self.original;self.original=None;self.wrapper=None


def activate(path,emit=None):
    return Cache(json.loads(Path(path).read_text()),emit).install()
