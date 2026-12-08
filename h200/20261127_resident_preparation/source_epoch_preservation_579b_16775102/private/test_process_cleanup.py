"""Real-process regression for launcher exit before descendant log flush."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

REPO = next(p for p in Path(__file__).resolve().parents if (p / '.git').is_dir())
sys.path.insert(0, str(REPO / 'scripts'))
from h200_process_group import members, stop


class Cleanup(unittest.TestCase):
    def launch(self, stream, child):
        code = "import os,signal,time\npid=os.fork()\nif pid==0:\n" + child + "\nelse:\n print('ready',flush=True)\n time.sleep(30)\n"
        process = subprocess.Popen([sys.executable, '-u', '-c', code],
                                   stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        self.addCleanup(lambda: stop(process, .2, 2) if members(process.pid) else process.poll())
        return process

    def test_waits_for_child_shutdown_write(self):
        child = " def end(*args):\n  time.sleep(.15)\n  print('child-shutdown',flush=True)\n  raise SystemExit(0)\n signal.signal(signal.SIGTERM,end)\n print('child-ready',flush=True)\n time.sleep(30)"
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'out.log'
            with log.open('w') as stream:
                process = self.launch(stream, child)
                deadline = time.monotonic() + 5
                while 'child-ready' not in log.read_text() and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertIn('child-ready', log.read_text())
                receipt = stop(process, 2, 2)
            self.assertTrue(receipt['cleanup_complete'])
            self.assertIn('child-shutdown', log.read_text())
            sealed = hashlib.sha256(log.read_bytes()).hexdigest()
            time.sleep(.3)
            self.assertEqual(sealed, hashlib.sha256(log.read_bytes()).hexdigest())
            self.assertFalse(members(process.pid))

    def test_kills_resistant_orphan_after_launcher_exit(self):
        child = " signal.signal(signal.SIGTERM,signal.SIG_IGN)\n print('child-ready',flush=True)\n while True:\n  print('live-write',flush=True)\n  time.sleep(.05)"
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'out.log'
            with log.open('w') as stream:
                process = self.launch(stream, child)
                deadline = time.monotonic() + 5
                while 'child-ready' not in log.read_text() and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertIn('child-ready', log.read_text())
                receipt = stop(process, .1, 2)
            self.assertIn(9, receipt['signals'])
            sealed = log.read_bytes()
            time.sleep(.7)
            self.assertEqual(sealed, log.read_bytes())
            self.assertFalse(members(process.pid))

    def test_refuses_current_group(self):
        with self.assertRaises(ValueError):
            members(os.getpgrp())

    def test_supervisor_hash_after_whole_group_cleanup(self):
        import h200_session as supervisor
        supervisor.SESSION = {}
        supervisor.LAUNCH_CUTOFF = time.time() + 120
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root / 'logs').mkdir()
            child = "import os,signal,time\nif os.fork()==0:\n def end(*args):\n  time.sleep(.15)\n  print('supervised-final-write',flush=True)\n  raise SystemExit(0)\n signal.signal(signal.SIGTERM,end)\n time.sleep(30)\nelse:\n time.sleep(30)"
            row = supervisor.run(root, 'timeout', [sys.executable, '-u', '-c', child],
                                 timeout=3, env=dict(os.environ))
            self.assertEqual(row['status'], 'timeout')
            self.assertTrue(row['process_group_cleanup']['cleanup_complete'])
            log = root / row['log']
            self.assertIn('supervised-final-write', log.read_text())
            self.assertEqual(row['log_sha256'], hashlib.sha256(log.read_bytes()).hexdigest())
            time.sleep(.3)
            self.assertEqual(row['log_sha256'], hashlib.sha256(log.read_bytes()).hexdigest())


if __name__ == '__main__':
    unittest.main(verbosity=2)
