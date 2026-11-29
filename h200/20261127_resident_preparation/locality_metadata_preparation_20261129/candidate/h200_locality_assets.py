"""Verified runtime/model storage relocation; never install new package versions."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tarfile
import time

MANIFEST='_H200_ASSET_MANIFEST.json'
SOURCE_AT_IMPORT=Path(__file__).read_bytes()
COPY_BUFFER_BYTES=8*1024**2


class HashReader:
    def __init__(self,stream,size=None):
        self.stream=stream;self.sha=hashlib.sha256();self.git=hashlib.sha1()
        if size is not None:self.git.update(b'blob '+str(size).encode()+b'\0')
    def read(self,size=-1):
        data=self.stream.read(size);self.sha.update(data);self.git.update(data);return data


def files(source,kind):
    allowed={'bin','lib','lib64','include','share','pyvenv.cfg'}
    for folder,dirs,names in os.walk(source,followlinks=False):
        relative=Path(folder).relative_to(source)
        if kind=='runtime' and relative==Path('.'):
            dirs[:]=[d for d in dirs if d in allowed]
            names=[n for n in names if n in allowed]
        dirs[:]=sorted(d for d in dirs if d!='__pycache__')
        for name in sorted([*names,*[d for d in dirs if (Path(folder)/d).is_symlink()]]):
            path=Path(folder)/name
            if path.suffix in ('.pyc','.pyo'):continue
            yield path


def build(source,output,kind,max_bytes):
    source=Path(source).resolve();output=Path(output)
    assert kind in ('runtime','model') and source.is_dir() and max_bytes>0
    assert not output.resolve().is_relative_to(source),'bundle cannot be inside its source'
    if kind=='runtime':assert (source/'pyvenv.cfg').is_file() and (source/'bin/python').exists()
    else:assert (source/'config.json').is_file()
    assert not output.exists() and not output.with_suffix(output.suffix+'.partial').exists()
    output.parent.mkdir(parents=True,exist_ok=True)
    partial=output.with_suffix(output.suffix+'.partial');rows=[];total=0;began=time.monotonic();next_update=began+30
    with partial.open('xb',buffering=COPY_BUFFER_BYTES) as output_stream, tarfile.open(fileobj=output_stream,mode='w',copybufsize=COPY_BUFFER_BYTES) as archive:
        for path in files(source,kind):
            relative=path.relative_to(source).as_posix();before=path.lstat()
            assert relative!=MANIFEST and len(rows)<200000
            if stat.S_ISLNK(before.st_mode) and kind=='runtime':
                target=os.readlink(path);info=tarfile.TarInfo(relative);info.type=tarfile.SYMTYPE;info.linkname=target
                archive.addfile(info);rows.append(dict(path=relative,type='symlink',target=target));continue
            target=path.resolve() if stat.S_ISLNK(before.st_mode) else path
            if stat.S_ISLNK(before.st_mode):before=target.stat()
            assert stat.S_ISREG(before.st_mode)
            assert before.st_size<=8*1024**3, 'unexpected oversized member'
            total+=before.st_size;assert total<=max_bytes,'declared asset byte limit exceeded'
            assert shutil.disk_usage(output.parent).free>=before.st_size+20*1024**3,'archive storage reserve exhausted'
            info=tarfile.TarInfo(relative);info.size=before.st_size;info.mode=stat.S_IMODE(before.st_mode)&0o777;info.mtime=before.st_mtime
            with target.open('rb',buffering=COPY_BUFFER_BYTES) as stream:
                opened=os.fstat(stream.fileno())
                assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(opened.st_dev,opened.st_ino,opened.st_size,opened.st_mtime_ns), 'source changed before copy'
                reader=HashReader(stream,before.st_size);archive.addfile(info,reader)
            after=target.stat();assert (before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns),'source changed during copy'
            digest=reader.sha.hexdigest();upstream=None
            if kind=='model' and path.is_symlink() and target.parent.name=='blobs':
                oid=target.name
                if len(oid)==64:assert digest==oid,'HF LFS blob mismatch';upstream='HF_LFS_SHA256_verified'
                elif len(oid)==40:assert reader.git.hexdigest()==oid,'HF Git blob mismatch';upstream='HF_Git_blob_SHA1_verified'
            rows.append(dict(path=relative,type='file',bytes=before.st_size,sha256=digest,mode=info.mode,upstream_check=upstream))
            if time.monotonic()>=next_update:
                print(json.dumps(dict(stage='building',kind=kind,files=len(rows),bytes=total,current=relative,elapsed_s=time.monotonic()-began)),flush=True);next_update=time.monotonic()+30
        manifest=dict(schema_version=1,kind=kind,source=str(source),entries=rows,total_file_bytes=total,
            scope='Captured source bytes; package versions/model precision unchanged. Runtime bytecode excluded and external symlinks retained explicitly. GPU/runtime qualification remains mandatory.')
        data=(json.dumps(manifest,separators=(',',':'))+'\n').encode();assert len(data)<=32*1024**2
        info=tarfile.TarInfo(MANIFEST);info.size=len(data);archive.addfile(info,io.BytesIO(data))
    with partial.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hash_stream(stream)
    partial.replace(output)
    receipt=dict(status='asset_bundle_built',kind=kind,archive=str(output),archive_sha256=digest,archive_bytes=output.stat().st_size,
        source=str(source),file_bytes=total,entries=len(rows),manifest_sha256=hashlib.sha256(data).hexdigest(),
        elapsed_s=time.monotonic()-began,builder_sha256=hashlib.sha256(SOURCE_AT_IMPORT).hexdigest())
    receipt['copy_buffer_bytes']=COPY_BUFFER_BYTES
    output.with_suffix(output.suffix+'.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt


def hash_stream(stream):
    digest=hashlib.sha256()
    for chunk in iter(lambda:stream.read(8*1024**2),b''):digest.update(chunk)
    return digest.hexdigest()


def extract(bundle,destination,expected_sha256,max_bytes):
    bundle=Path(bundle);destination=Path(destination)
    assert not destination.exists() and not destination.is_symlink() and max_bytes>0
    assert len(expected_sha256)==64 and all(c in '0123456789abcdef' for c in expected_sha256)
    temporary=destination.with_name(destination.name+'.partial');assert not temporary.exists()
    temporary.mkdir(parents=True);observed={};total=0;manifest=None
    with bundle.open('rb') as stream:
        reader=HashReader(stream)
        with tarfile.open(fileobj=reader,mode='r|') as archive:
            for member in archive:
                name=PurePosixPath(member.name)
                assert not name.is_absolute() and '..' not in name.parts and str(name)==member.name and member.name not in observed,'unsafe/duplicate asset path'
                if member.name==MANIFEST:
                    assert manifest is None and member.isfile() and member.size<=32*1024**2
                    manifest=json.loads(archive.extractfile(member).read());continue
                target=temporary/str(name)
                assert len(observed)<200000
                assert all(not p.is_symlink() for p in target.parents if p==temporary or p.is_relative_to(temporary)),'symlink parent traversal'
                target.parent.mkdir(parents=True,exist_ok=True)
                if member.issym():
                    target.symlink_to(member.linkname);observed[member.name]=dict(type='symlink',target=member.linkname)
                else:
                    assert member.isfile(),'only regular files and recorded symlinks supported'
                    total+=member.size;assert total<=max_bytes,'declared extraction byte limit exceeded'
                    assert shutil.disk_usage(temporary).free>=member.size+10*1024**3,'node storage reserve exhausted'
                    with target.open('xb') as out:shutil.copyfileobj(archive.extractfile(member),out,8*1024**2)
                    target.chmod(member.mode&0o777)
                    with target.open('rb') as copied:digest=hash_stream(copied)
                    observed[member.name]=dict(type='file',bytes=target.stat().st_size,sha256=digest,mode=member.mode&0o777)
        # Tar can stop before end-of-file padding; include all actual bytes.
        while reader.read(8*1024**2):pass
        assert reader.sha.hexdigest()==expected_sha256,'asset archive hash mismatch'
    assert manifest is not None and manifest['schema_version']==1
    assert len(manifest['entries'])==len(observed) and manifest['total_file_bytes']==total
    assert {e['path'] for e in manifest['entries']}==set(observed),'manifest membership mismatch'
    for entry in manifest['entries']:
        actual=observed[entry['path']]
        assert all(actual[k]==entry[k] for k in actual),'extracted member mismatch'
    temporary.rename(destination)
    return dict(status='asset_extraction_verified',destination=str(destination),archive_sha256=expected_sha256,
        file_bytes=total,entries=len(observed),kind=manifest['kind'],source=manifest['source'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    b=sub.add_parser('build');b.add_argument('--source',type=Path,required=True);b.add_argument('--output',type=Path,required=True);b.add_argument('--kind',choices=('runtime','model'),required=True);b.add_argument('--max-bytes',type=int,required=True)
    e=sub.add_parser('extract');e.add_argument('--bundle',type=Path,required=True);e.add_argument('--destination',type=Path,required=True);e.add_argument('--expected-sha256',required=True);e.add_argument('--max-bytes',type=int,required=True)
    a=p.parse_args();result=build(a.source,a.output,a.kind,a.max_bytes) if a.action=='build' else extract(a.bundle,a.destination,a.expected_sha256,a.max_bytes)
    print(json.dumps(result),flush=True)
