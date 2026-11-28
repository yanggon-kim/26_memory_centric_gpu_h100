import subprocess
import tempfile
import unittest
import threading
from unittest.mock import patch
from pathlib import Path
from checkpoint_h200 import scan_staged
import checkpoint_h200


def git(root,*args):
    return subprocess.check_output(['git',*args],cwd=root,stderr=subprocess.DEVNULL)


class IndexScanner(unittest.TestCase):
    def test_index_secret_is_rejected_even_after_working_copy_is_cleaned(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);git(root,'init','-q')
            p=root/'evidence with space.json'
            p.write_bytes(b'{"synthetic_test": "'+b'hf_'+b'A'*30+b'"}')
            git(root,'add','--',p.name);p.write_bytes(b'clean working copy')
            with self.assertRaisesRegex(RuntimeError,'publication refused'):
                scan_staged(root)

    def test_deletion_rename_binary_and_unusual_paths_keep_index_semantics(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);git(root,'init','-q')
            git(root,'config','user.name','CPU contract');git(root,'config','user.email','cpu@example.invalid')
            (root/'removed').write_text('old');(root/'old name').write_text('retained')
            git(root,'add','.');git(root,'commit','-qm','CPU fixture')
            git(root,'rm','-q','removed');git(root,'mv','old name','new\nname')
            (root/'binary').write_bytes(b'\0clean\xff');git(root,'add','binary')
            # Unstaged content cannot change what the index gate actually scans.
            (root/'binary').write_bytes(b'ghp_'+b'B'*40)
            scan_staged(root)
            git(root,'add','binary')
            with self.assertRaisesRegex(RuntimeError,'publication refused'):
                scan_staged(root)

    def test_empty_index_has_no_reader_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);git(root,'init','-q');scan_staged(root)


class GitIndexContention(unittest.TestCase):
    def test_real_temporary_index_lock_released_by_its_owner(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);git(root,'init','-q')
            (root/'result.json').write_text('{"passed":true}')
            lock=root/'.git/index.lock';lock.write_text('fixture owner')
            release=threading.Timer(.15,lock.unlink);release.start()
            try:
                with patch.object(checkpoint_h200,'PACKAGE',root):
                    checkpoint_h200.git('add','result.json')
                self.assertIn(b'result.json',git(root,'ls-files'))
            finally:release.join()

    def test_persistent_lock_fails_bounded_without_removing_it(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);git(root,'init','-q')
            (root/'result.json').write_text('{}')
            lock=root/'.git/index.lock';lock.write_text('fixture owner')
            with patch.object(checkpoint_h200,'PACKAGE',root), patch.object(
                    checkpoint_h200.time,'monotonic',side_effect=[0,61]):
                with self.assertRaises(subprocess.CalledProcessError):
                    checkpoint_h200.git('add','result.json')
            self.assertEqual(lock.read_text(),'fixture owner')

    def test_other_git_failure_is_not_retried(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);git(root,'init','-q')
            with patch.object(checkpoint_h200,'PACKAGE',root), patch.object(
                    checkpoint_h200.time,'sleep') as sleeping:
                with self.assertRaises(subprocess.CalledProcessError):
                    checkpoint_h200.git('add','missing.json')
                sleeping.assert_not_called()


if __name__=='__main__':unittest.main()
