"""CPU regression: real publisher descendants must not outlive timeout/failure."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('publication', Path(__file__).parent/'candidate/publication.py')
pub = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pub)


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.receipt = self.root/'results/publications/one.json'

    def test_timeout_reaps_grandchild_without_retry(self):
        marker = self.root/'attempts'
        code = ('import subprocess,sys,time;'
                'open(sys.argv[1],"a").write("attempt\\n");'
                'subprocess.Popen([sys.executable,"-c","import time;time.sleep(60)"]);'
                'time.sleep(60)')
        with self.assertRaises(subprocess.TimeoutExpired):
            pub.run_tree([sys.executable,'-c',code,str(marker)],self.receipt,timeout_s=.5,grace_s=1)
        state=json.loads(self.receipt.read_text())
        self.assertEqual(marker.read_text(),'attempt\n')
        self.assertTrue(state['cleanup_complete'])
        self.assertEqual(pub.group_members(state['pgid']),[])
        pub.assert_publishers_stopped([self.root])

    def test_failed_publisher_reaps_lingering_child(self):
        code=('import subprocess,sys;'
              'subprocess.Popen([sys.executable,"-c","import time;time.sleep(60)"]);'
              'sys.exit(7)')
        with self.assertRaises(subprocess.CalledProcessError):
            pub.run_tree([sys.executable,'-c',code],self.receipt,timeout_s=5,grace_s=1)
        self.assertTrue(json.loads(self.receipt.read_text())['cleanup_complete'])

    def test_success_with_orphan_is_failure(self):
        code='import subprocess,sys;subprocess.Popen([sys.executable,"-c","import time;time.sleep(60)"])'
        with self.assertRaisesRegex(RuntimeError,'live descendants'):
            pub.run_tree([sys.executable,'-c',code],self.receipt,timeout_s=5,grace_s=1)
        self.assertTrue(json.loads(self.receipt.read_text())['cleanup_complete'])

    def test_success_records_single_completed_attempt(self):
        state=pub.run_tree([sys.executable,'-c','pass'],self.receipt,timeout_s=5,grace_s=1)
        self.assertEqual(state['status'],'completed')
        self.assertEqual(state['attempts'],1)
        self.assertTrue(state['cleanup_complete'])
        with self.assertRaises(FileExistsError):
            pub.run_tree([sys.executable,'-c','pass'],self.receipt,timeout_s=5)

    def test_invalid_budget_has_no_side_effect(self):
        with self.assertRaises(ValueError):
            pub.run_tree([sys.executable,'-c','pass'],self.receipt,timeout_s=0)
        self.assertFalse(self.receipt.exists())

    def test_local_journal_does_not_launch_publication(self):
        pub.journal(self.root,'completed arm, comparison incomplete')
        row=json.loads((self.root/'results/publication_journal.jsonl').read_text())
        self.assertEqual(row['status'],'retained_locally_pending_comparison_boundary')
        self.assertFalse((self.root/'results/publications').exists())

    def test_receipt_write_failure_still_reaps_publisher(self):
        original=pub.write
        calls=[]
        def fail_second(path,data):
            calls.append(1)
            if len(calls)==2:raise OSError('injected receipt write failure')
            original(path,data)
        with patch.object(pub,'write',fail_second):
            with self.assertRaisesRegex(OSError,'injected receipt'):
                pub.run_tree([sys.executable,'-c','import time;time.sleep(60)'],
                             self.receipt,timeout_s=5,grace_s=1)
        self.assertTrue(json.loads(self.receipt.read_text())['cleanup_complete'])

    def test_archive_guard_and_sigterm_cleanup(self):
        helper=str(Path(pub.__file__).resolve())
        code=('import importlib.util,sys;'
              's=importlib.util.spec_from_file_location("p",sys.argv[1]);'
              'p=importlib.util.module_from_spec(s);s.loader.exec_module(p);'
              'p.run_tree([sys.executable,"-c","import time;time.sleep(60)"],'
              'sys.argv[2],timeout_s=30,grace_s=1)')
        wrapper=subprocess.Popen([sys.executable,'-B','-c',code,helper,str(self.receipt)])
        try:
            deadline=time.monotonic()+10
            while time.monotonic()<deadline:
                if self.receipt.exists() and json.loads(self.receipt.read_text()).get('status')=='running':break
                time.sleep(.02)
            else:self.fail('publisher did not become ready')
            with self.assertRaisesRegex(AssertionError,'live publisher'):
                pub.assert_publishers_stopped([self.root])
            wrapper.terminate()
            self.assertEqual(wrapper.wait(timeout=5),143)
            state=json.loads(self.receipt.read_text())
            self.assertTrue(state['cleanup_complete'])
            pub.assert_publishers_stopped([self.root])
        finally:
            if wrapper.poll() is None:
                wrapper.terminate();wrapper.wait(timeout=5)


if __name__=='__main__':
    unittest.main()
