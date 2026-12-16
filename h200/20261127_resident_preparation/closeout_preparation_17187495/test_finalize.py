import unittest
import finalize as f
class Gates(unittest.TestCase):
 def raw(self,state='FAILED',devices=2):
  return '\n'.join('|'.join([key,state,'1:0','2026-12-15T18:58:08','2026-12-15T19:33:25','2117',f'gres/gpu={devices},gres/gpu:h200={devices}']) for key in (f.JOB,f.JOB+'.batch',f.JOB+'.extern',f.JOB+'.0'))
 def test_actual_two_gpu_hours(self):self.assertAlmostEqual(f.accounting(self.raw())['allocated_gpu_hours'],4234/3600)
 def test_nonterminal_rejected(self):
  with self.assertRaises(AssertionError):f.accounting(self.raw('RUNNING'))
 def test_missing_step_rejected(self):
  with self.assertRaises(AssertionError):f.accounting('\n'.join(self.raw().splitlines()[:-1]))
 def test_wrong_device_count_rejected(self):
  with self.assertRaises(AssertionError):f.accounting(self.raw(devices=1))
 def test_failed_publisher_requires_positive_cleanup(self):
  d=dict(status='partial_or_failed',returncode=-15,cleanup=dict(cleanup_complete=True,remaining_live_pids=[]));f.closed(d)
  d['cleanup']['remaining_live_pids']=[99]
  with self.assertRaises(AssertionError):f.closed(d)
 def test_uncertain_publisher_rejected(self):
  with self.assertRaises(AssertionError):f.closed(dict(status='starting',returncode=None,cleanup=dict(cleanup_complete=True,remaining_live_pids=[])))
 def test_success_requires_remote_identity(self):
  with self.assertRaises(AssertionError):f.closed(dict(status='remote_verified_after_closed_publisher',returncode=0,remote_commit='',cleanup=dict(cleanup_complete=True,remaining_live_pids=[])))
if __name__=='__main__':unittest.main()
