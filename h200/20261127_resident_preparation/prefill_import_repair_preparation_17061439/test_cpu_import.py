"""Real bounded CPU subprocess checks; no model or GPU allocation required."""
from pathlib import Path
import importlib.util,json,os,subprocess,sys,tempfile,unittest
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('prospective_import_driver',ROOT/'candidate/prefill1k.py');driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
class Cases(unittest.TestCase):
 def worker(self,root):
  (root/'logs').mkdir();(root/'results/processes').mkdir(parents=True)
  return SimpleNamespace(root=root,hs=SimpleNamespace(environment=lambda:dict(os.environ)))
 def test_real_success_hash_and_closure(self):
  with tempfile.TemporaryDirectory(dir=ROOT/'results') as name:
   worker=self.worker(Path(name));record=driver.cpu_import(worker,'success',['/usr/bin/python3','-B','-c',"import os;assert os.environ['CUDA_VISIBLE_DEVICES']==''; print('CPU report export fixture')"],5)
   self.assertEqual(record['status'],'complete');self.assertEqual(record['returncode'],0);self.assertTrue(record['cleanup']['cleanup_complete']);self.assertEqual(record['cleanup']['remaining_live_pids'],[])
   self.assertEqual(record['private_driver_sha256'],driver.sha(ROOT/'candidate/prefill1k.py'));self.assertEqual(record['log_sha256'],driver.sha(worker.root/'logs/success.log'))
   self.assertEqual(json.loads((worker.root/'results/processes/success.json').read_text()),record)
 def test_nonzero_retains_failure_and_closed_process(self):
  with tempfile.TemporaryDirectory(dir=ROOT/'results') as name:
   worker=self.worker(Path(name));record=driver.cpu_import(worker,'failure',['/usr/bin/python3','-B','-c','raise SystemExit(7)'],5)
   self.assertEqual(record['status'],'failed');self.assertEqual(record['returncode'],7);self.assertTrue(record['cleanup']['cleanup_complete'])
 def test_timeout_propagates_and_records_closed_failure(self):
  with tempfile.TemporaryDirectory(dir=ROOT/'results') as name:
   worker=self.worker(Path(name))
   with self.assertRaises(subprocess.TimeoutExpired):driver.cpu_import(worker,'timeout',['/usr/bin/python3','-B','-c','import time;time.sleep(30)'],.2)
   record=json.loads((worker.root/'results/processes/timeout.json').read_text());self.assertEqual(record['status'],'failed');self.assertIn('TimeoutExpired',record['error']);self.assertTrue(record['cleanup']['cleanup_complete']);self.assertEqual(record['cleanup']['remaining_live_pids'],[]);self.assertLess(record['returncode'],0)
if __name__=='__main__':unittest.main(verbosity=2)
