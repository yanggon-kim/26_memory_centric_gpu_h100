"""Exact metadata substitution and fail-closed startup; no Torch/GPU imports."""
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from metadata_cache import Cache


class Contracts(unittest.TestCase):
    def fixture(self,folder):
        root=Path(folder);dist=root/'hf_xet-1.7.0.dist-info';dist.mkdir()
        data=b'Metadata-Version: 2.4\r\nName: hf_xet\r\nVersion: 1.7.0\r\n\r\nDescription\r\n'
        original=dist/'METADATA';original.write_bytes(data);copy=root/'copy';copy.write_bytes(data)
        info=original.stat();spec=dict(schema_version=1,original_path=str(original),verified_copy=str(copy),
            source_stat=dict(inode=info.st_ino,size=info.st_size,mtime_ns=info.st_mtime_ns,uid=info.st_uid),
            bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),package='hf_xet',version='1.7.0')
        return dist,copy,spec

    def test_exact_target_uses_cache_without_original_data_read_and_keeps_text_semantics(self):
        with tempfile.TemporaryDirectory() as folder:
            dist,_,spec=self.fixture(folder);expected=(dist/'METADATA').read_text();events=[]
            def blocked(distribution,filename):raise OSError('simulated Lustre data-read stall')
            with patch.object(metadata.PathDistribution,'read_text',blocked):
                cache=Cache(spec,events.append).install()
                try:
                    value=metadata.PathDistribution(dist).read_text('METADATA')
                    self.assertEqual(value,expected)
                    self.assertEqual(metadata.PathDistribution(dist).version,'1.7.0')
                    self.assertEqual(cache.hits,2);self.assertEqual(len(events),1)
                finally:cache.restore()

    def test_other_distributions_and_filenames_keep_original_reader(self):
        with tempfile.TemporaryDirectory() as folder:
            dist,_,spec=self.fixture(folder);other=Path(folder)/'other-2.dist-info';other.mkdir()
            (other/'METADATA').write_text('Name: other\nVersion: 2\n');(dist/'entry_points.txt').write_text('[group]\n')
            original=metadata.PathDistribution.read_text
            cache=Cache(spec).install()
            try:
                self.assertEqual(metadata.PathDistribution(other).version,'2')
                self.assertEqual(metadata.PathDistribution(dist).read_text('entry_points.txt'),'[group]\n')
                self.assertEqual(cache.hits,0)
            finally:cache.restore()
            self.assertIs(metadata.PathDistribution.read_text,original)

    def test_corrupt_copy_or_changed_source_identity_is_rejected_before_install(self):
        for failure in ('hash','size','inode','mtime_ns','version'):
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as folder:
                _,copy,spec=self.fixture(folder);original=metadata.PathDistribution.read_text
                if failure=='hash':copy.write_bytes(b'x'*spec['bytes'])
                elif failure=='version':spec['version']='9'
                else:spec['source_stat'][failure]+=1
                with self.assertRaises(AssertionError):Cache(spec).install()
                self.assertIs(metadata.PathDistribution.read_text,original)

    def test_copy_symlink_and_duplicate_install_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            dist,copy,spec=self.fixture(folder);link=Path(folder)/'link';link.symlink_to(copy)
            with self.assertRaises(AssertionError):Cache({**spec,'verified_copy':str(link)})
            first=Cache(spec).install()
            try:
                with self.assertRaisesRegex(AssertionError,'another cache'):Cache(spec).install()
            finally:first.restore()

    def test_sitecustomize_defaults_off_and_valid_opt_in_records_actual_hit(self):
        with tempfile.TemporaryDirectory() as folder:
            dist,_,spec=self.fixture(folder);path=Path(folder)/'spec.json';path.write_text(json.dumps(spec))
            env=os.environ.copy();env['PYTHONPATH']=str(Path(__file__).parent);env.pop('H200_RUNTIME_METADATA_SPEC',None)
            code='import importlib.metadata as m; from pathlib import Path; print(m.PathDistribution(Path('+repr(str(dist))+')).version)'
            default=subprocess.run([sys.executable,'-B','-c',code],env=env,text=True,capture_output=True,timeout=10)
            self.assertEqual(default.returncode,0);self.assertEqual(default.stdout.strip(),'1.7.0');self.assertNotIn('H200_METADATA_CACHE',default.stderr)
            env['H200_RUNTIME_METADATA_SPEC']=str(path)
            enabled=subprocess.run([sys.executable,'-B','-c',code],env=env,text=True,capture_output=True,timeout=10)
            self.assertEqual(enabled.returncode,0);self.assertEqual(enabled.stdout.strip(),'1.7.0')
            self.assertIn('verified_metadata_cache_hit',enabled.stderr)

    def test_invalid_opt_in_aborts_before_target_program(self):
        with tempfile.TemporaryDirectory() as folder:
            _,copy,spec=self.fixture(folder);copy.write_bytes(b'wrong')
            path=Path(folder)/'spec.json';path.write_text(json.dumps(spec));env=os.environ.copy()
            env.update(PYTHONPATH=str(Path(__file__).parent),H200_RUNTIME_METADATA_SPEC=str(path))
            result=subprocess.run([sys.executable,'-B','-c','print("TARGET_EXECUTED")'],env=env,text=True,capture_output=True,timeout=10)
            self.assertNotEqual(result.returncode,0);self.assertNotIn('TARGET_EXECUTED',result.stdout)
            self.assertIn('H200_METADATA_CACHE_REJECTED',result.stderr)

    def test_concurrent_reads_return_same_text_and_emit_first_hit_once(self):
        with tempfile.TemporaryDirectory() as folder:
            dist,_,spec=self.fixture(folder);events=[];cache=Cache(spec,events.append).install()
            try:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    values=list(pool.map(lambda _:metadata.PathDistribution(dist).read_text('METADATA'),range(64)))
                self.assertEqual(len(set(values)),1);self.assertEqual(cache.hits,64);self.assertEqual(len(events),1)
            finally:cache.restore()

    def test_restore_never_overwrites_foreign_metadata_reader(self):
        with tempfile.TemporaryDirectory() as folder:
            _,_,spec=self.fixture(folder);original=metadata.PathDistribution.read_text
            cache=Cache(spec).install();foreign=lambda *args:'foreign'
            try:
                metadata.PathDistribution.read_text=foreign
                with self.assertRaisesRegex(AssertionError,'foreign'):cache.restore()
                self.assertIs(metadata.PathDistribution.read_text,foreign)
            finally:metadata.PathDistribution.read_text=original


if __name__=='__main__':unittest.main()
