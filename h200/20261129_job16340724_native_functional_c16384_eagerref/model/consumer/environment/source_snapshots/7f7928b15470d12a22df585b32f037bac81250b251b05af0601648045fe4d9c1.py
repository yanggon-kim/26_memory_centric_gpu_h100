"""Byte-preserving local assets, including HF blobs and malicious archive paths."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import h200_locality_assets as assets


class Assets(unittest.TestCase):
    def runtime(self,p):
        root=p/'env';(root/'bin').mkdir(parents=True);(root/'lib/python3.10/site-packages/pkg').mkdir(parents=True)
        (root/'pyvenv.cfg').write_text('include-system-site-packages = false\n')
        (root/'bin/python').symlink_to(sys.executable)
        (root/'lib/python3.10/site-packages/pkg/__init__.py').write_text('value=1\n')
        (root/'lib/python3.10/site-packages/pkg/__pycache__').mkdir()
        (root/'lib/python3.10/site-packages/pkg/__pycache__/ignored.pyc').write_bytes(b'bytecode')
        (root/'unrelated').write_text('not an environment component')
        return root

    def test_runtime_preserves_sources_and_symlinks_without_copying_bytecode(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);source=self.runtime(p);bundle=p/'runtime.tar'
            result=assets.build(source,bundle,'runtime',1024**2)
            out=p/'node';verified=assets.extract(bundle,out,result['archive_sha256'],1024**2)
            self.assertEqual(verified['status'],'asset_extraction_verified')
            self.assertEqual((out/'lib/python3.10/site-packages/pkg/__init__.py').read_bytes(),b'value=1\n')
            self.assertEqual((out/'bin/python').readlink(),Path(sys.executable))
            self.assertFalse((out/'unrelated').exists());self.assertFalse(list(out.rglob('*.pyc')))
            self.assertEqual((source/'lib/python3.10/site-packages/pkg/__init__.py').read_bytes(),b'value=1\n')

    def test_model_dereferences_and_verifies_real_HF_LFS_and_Git_blob_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);source=p/'snapshot';source.mkdir();blobs=p/'blobs';blobs.mkdir()
            for name,data,kind in [('weights.safetensors',b'BF16bytes','sha256'),('config.json',b'{}','git')]:
                oid=hashlib.sha256(data).hexdigest() if kind=='sha256' else hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
                (blobs/oid).write_bytes(data);(source/name).symlink_to(blobs/oid)
            bundle=p/'model.tar';result=assets.build(source,bundle,'model',1024)
            out=p/'node';assets.extract(bundle,out,result['archive_sha256'],1024)
            self.assertTrue((out/'weights.safetensors').is_file());self.assertFalse((out/'weights.safetensors').is_symlink())
            self.assertEqual((out/'weights.safetensors').read_bytes(),b'BF16bytes')

    def test_corrupt_HF_blob_is_not_published_as_ready(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);source=p/'snapshot';source.mkdir();(source/'config.json').write_text('{}');blobs=p/'blobs';blobs.mkdir()
            target=blobs/('a'*64);target.write_bytes(b'wrong');(source/'weights.safetensors').symlink_to(target)
            with self.assertRaisesRegex(AssertionError,'blob mismatch'):assets.build(source,p/'bad.tar','model',1024)
            self.assertFalse((p/'bad.tar').exists())

    def test_byte_limits_and_wrong_archive_hash_leave_no_ready_destination(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);source=self.runtime(p);result=assets.build(source,p/'runtime.tar','runtime',1024**2)
            with self.assertRaisesRegex(AssertionError,'byte limit'):assets.extract(p/'runtime.tar',p/'too_small',result['archive_sha256'],1)
            with self.assertRaisesRegex(AssertionError,'archive hash'):assets.extract(p/'runtime.tar',p/'wrong_hash','0'*64,1024**2)
            self.assertFalse((p/'too_small').exists());self.assertFalse((p/'wrong_hash').exists())

    def test_existing_outputs_and_source_nested_archive_are_never_replaced(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);source=self.runtime(p);output=p/'existing';output.write_bytes(b'keep')
            with self.assertRaises(AssertionError):assets.build(source,output,'runtime',1024**2)
            with self.assertRaisesRegex(AssertionError,'inside its source'):assets.build(source,source/'bad.tar','runtime',1024**2)
            self.assertEqual(output.read_bytes(),b'keep')

    def test_archive_traversal_and_symlink_parent_writes_are_rejected(self):
        for attack in ('../outside','link/escape'):
            with self.subTest(attack=attack),tempfile.TemporaryDirectory() as folder:
                p=Path(folder);bundle=p/'bad.tar'
                with tarfile.open(bundle,'w') as tar:
                    if attack=='link/escape':
                        info=tarfile.TarInfo('link');info.type=tarfile.SYMTYPE;info.linkname=str(p);tar.addfile(info)
                    info=tarfile.TarInfo(attack);info.size=1;tar.addfile(info,io.BytesIO(b'x'))
                digest=hashlib.sha256(bundle.read_bytes()).hexdigest()
                with self.assertRaises(AssertionError):assets.extract(bundle,p/'out',digest,1024)
                self.assertFalse((p/'outside').exists());self.assertFalse((p/'escape').exists())


if __name__=='__main__':unittest.main()
