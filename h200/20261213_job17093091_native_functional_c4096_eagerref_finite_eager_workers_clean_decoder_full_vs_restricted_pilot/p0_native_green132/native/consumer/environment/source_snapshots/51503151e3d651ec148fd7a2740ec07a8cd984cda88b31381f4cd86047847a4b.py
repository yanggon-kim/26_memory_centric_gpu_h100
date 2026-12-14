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


class RemoteVerification(unittest.TestCase):
    def response(self,sha):return subprocess.CompletedProcess(['git','ls-remote'],0,sha+'\trefs/heads/codex/h200-phase01\n','')

    def test_exact_remote_is_required_and_uses_only_read_commands(self):
        with patch.object(checkpoint_h200.subprocess,'run',return_value=self.response('wanted')) as run:
            observations=checkpoint_h200.verify_remote_commit('wanted')
        self.assertEqual(len(observations),1)
        self.assertEqual(run.call_args.args[0],['git','ls-remote','origin','refs/heads/codex/h200-phase01'])
        self.assertEqual(run.call_args.kwargs['timeout'],10)

    def test_stale_read_then_exact_match_retries_only_the_read(self):
        with patch.object(checkpoint_h200.subprocess,'run',side_effect=[self.response('stale'),self.response('wanted')]) as run,patch.object(checkpoint_h200.time,'sleep'):
            observations=checkpoint_h200.verify_remote_commit('wanted')
        self.assertEqual([r['remote'] for r in observations],['stale','wanted'])
        self.assertTrue(all(c.args[0][1]=='ls-remote' for c in run.call_args_list))

    def test_persistent_mismatch_is_bounded_and_records_actual_values(self):
        with patch.object(checkpoint_h200.subprocess,'run',return_value=self.response('other')) as run,patch.object(checkpoint_h200.time,'sleep'):
            with self.assertRaisesRegex(RuntimeError,'wanted.*observations.*other'):checkpoint_h200.verify_remote_commit('wanted')
        self.assertEqual(run.call_count,8)

    def test_four_stale_reads_then_exact_match_are_retained_without_write_retry(self):
        with patch.object(checkpoint_h200.subprocess,'run',side_effect=[self.response('stale')]*4+[self.response('wanted')]) as run,patch.object(checkpoint_h200.time,'sleep') as sleeping:
            observations=checkpoint_h200.verify_remote_commit('wanted')
        self.assertEqual([r['remote'] for r in observations],['stale']*4+['wanted'])
        self.assertEqual([c.args[0] for c in sleeping.call_args_list],[1,2,4,8])
        self.assertTrue(all(c.args[0][1]=='ls-remote' for c in run.call_args_list))

    def test_deadline_stops_reads_even_with_attempts_left(self):
        with patch.object(checkpoint_h200.time,'monotonic',side_effect=[0,0,60]),patch.object(checkpoint_h200.subprocess,'run',return_value=self.response('stale')) as run,patch.object(checkpoint_h200.time,'sleep') as sleeping:
            with self.assertRaisesRegex(RuntimeError,'remote verification failed'):
                checkpoint_h200.verify_remote_commit('wanted')
        self.assertEqual(run.call_count,1);sleeping.assert_not_called()

    def test_read_timeout_is_capped_by_remaining_deadline(self):
        with patch.object(checkpoint_h200.time,'monotonic',side_effect=[0,59]),patch.object(checkpoint_h200.subprocess,'run',return_value=self.response('wanted')) as run:
            checkpoint_h200.verify_remote_commit('wanted')
        self.assertEqual(run.call_args.kwargs['timeout'],1)

    def test_timeout_then_exact_match_retains_failed_observation(self):
        with patch.object(checkpoint_h200.subprocess,'run',side_effect=[subprocess.TimeoutExpired('CPU fixture',10),self.response('wanted')]),patch.object(checkpoint_h200.time,'sleep'):
            observed=checkpoint_h200.verify_remote_commit('wanted')
        self.assertEqual(observed[0]['error'],'TimeoutExpired');self.assertEqual(observed[1]['remote'],'wanted')


if __name__=='__main__':unittest.main()
