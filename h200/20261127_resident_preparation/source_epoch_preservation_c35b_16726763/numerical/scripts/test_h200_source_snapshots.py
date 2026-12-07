"""Source-provenance cache concurrency, corruption and archive contracts."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from h200_source_snapshots import store,pool_for_root
from archive_h200_priority import archive


class Snapshots(unittest.TestCase):
    def test_identical_sources_share_inode_and_preserve_every_run_path(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=store(p/'runA',b'source',p/'pool');b=store(p/'runB',b'source',p/'pool')
            self.assertEqual(a.stat().st_ino,b.stat().st_ino);self.assertEqual(a.read_bytes(),b'source')
            self.assertEqual(a.stat().st_mode & 0o222,0);self.assertEqual(a.name,hashlib.sha256(b'source').hexdigest()+'.py')
    def test_changed_source_gets_new_object_without_changing_old(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=store(p/'run',b'old',p/'pool');before=a.stat();b=store(p/'run',b'new',p/'pool')
            self.assertNotEqual(a.stat().st_ino,b.stat().st_ino);self.assertEqual(a.read_bytes(),b'old')
            self.assertEqual(a.stat().st_mtime_ns,before.st_mtime_ns)
    def test_corrupt_pool_fails_before_a_run_link_is_created(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'pool').mkdir();obj=p/'pool'/(hashlib.sha256(b'ok').hexdigest()+'.py');obj.write_bytes(b'wrong')
            with self.assertRaisesRegex(AssertionError,'hash mismatch'):store(p/'run',b'ok',p/'pool')
            self.assertFalse(list((p/'run').glob('*.py')))
    def test_corrupt_existing_run_object_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'run').mkdir();target=p/'run'/(hashlib.sha256(b'ok').hexdigest()+'.py');target.write_bytes(b'wrong')
            with self.assertRaisesRegex(AssertionError,'hash mismatch'):store(p/'run',b'ok',p/'pool')
            self.assertEqual(target.read_bytes(),b'wrong')
    def test_concurrent_writers_never_link_partial_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);data=b'full source bytes\n'*10000
            with ThreadPoolExecutor(max_workers=8) as executor:
                paths=list(executor.map(lambda i:store(p/str(i),data,p/'pool'),range(16)))
            self.assertEqual(len({x.stat().st_ino for x in paths}),1);self.assertTrue(all(x.read_bytes()==data for x in paths))
            self.assertFalse(list((p/'pool').glob('*.tmp')))
    def test_pool_or_run_symlink_is_rejected(self):
        for position in ('pool','run'):
            with self.subTest(position=position),tempfile.TemporaryDirectory() as d:
                p=Path(d);(p/'outside').mkdir();(p/position).symlink_to(p/'outside',target_is_directory=True)
                with self.assertRaisesRegex(AssertionError,'symlink'):store(p/'run',b'ok',p/'pool')
    def test_file_symlinks_are_not_followed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'pool').mkdir();(p/'outside').write_bytes(b'ok');obj=p/'pool'/(hashlib.sha256(b'ok').hexdigest()+'.py');obj.symlink_to(p/'outside')
            with self.assertRaisesRegex(AssertionError,'regular file'):store(p/'run',b'ok',p/'pool')
    def test_archive_expands_all_hardlinks_into_independently_verified_regular_members(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);root=p/'evidence';a=store(root/'role0',b'source',p/'pool');b=store(root/'role1',b'source',p/'pool')
            result=archive(root,p/'archives');self.assertTrue(result['every_archive_member_verified'])
            with tarfile.open(result['archive'],'r:gz') as tar:
                members=[m for m in tar.getmembers() if m.name.endswith('.py')]
                self.assertEqual(len(members),2);self.assertTrue(all(m.isfile() and not m.islnk() for m in members))
                self.assertEqual([tar.extractfile(m).read() for m in members],[b'source',b'source'])
            before=result['source_content_identity'];store(p/'later',b'source',p/'pool')
            self.assertEqual(archive(root,p/'archives')['source_content_identity'],before)
    def test_case_pool_is_shared_across_nested_roles_and_fixture_pool_is_local(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=p/'h200/run/model/producer';b=p/'h200/run/gpu0'
            self.assertEqual(pool_for_root(a),pool_for_root(b))
            self.assertEqual(pool_for_root(p/'fixture'),p/'.source_snapshot_pool')


if __name__=='__main__':unittest.main()
