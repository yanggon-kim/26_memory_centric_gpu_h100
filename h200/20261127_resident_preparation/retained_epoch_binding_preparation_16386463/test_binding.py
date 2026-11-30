"""CPU ownership/admission contracts; no GPU, Slurm or source execution."""
import copy
import datetime as dt
import unittest
from bind_epoch import admission,visibility_gate

class Admission(unittest.TestCase):
    def fixture(self):
        session=dict(slurm_job_id='45',expected_hostname='node.example',python='/runtime/python',gpu_uuid='GPU-a',launch_cutoff='2030-01-01T02:45:00+00:00')
        raw='JobId=45 JobState=RUNNING UserId=jkim4112(3449576) NodeList=node AllocTRES=cpu=16,gres/gpu:h200=2 EndTime=2030-01-01T03:00:00+00:00'
        now=dt.datetime(2030,1,1,tzinfo=dt.timezone.utc).timestamp()
        return [session,dict(status='idle'),raw,'45','node.example',3449576,'/runtime/python',now]
    def test_owned_current_idle_allocation_admitted(self):
        args=self.fixture();self.assertEqual(admission(*args)-args[-1],9900)
    def test_wrong_job_host_uid_python_or_active_producer_rejected(self):
        for index,value in [(1,dict(status='running')),(3,'46'),(4,'foreign'),(5,0),(6,'/other/python')]:
            args=self.fixture();args[index]=value
            with self.subTest(index=index):
                with self.assertRaises(AssertionError):admission(*args)
    def test_pending_wrong_gpu_count_or_short_budget_rejected(self):
        for before,after in [('JobState=RUNNING','JobState=PENDING'),('gres/gpu:h200=2','gres/gpu:h200=4'),('UserId=jkim4112(3449576)','UserId=other(99)')]:
            args=self.fixture();args[2]=args[2].replace(before,after)
            with self.assertRaises(AssertionError):admission(*args)
        args=self.fixture();args[-1]+=8000
        with self.assertRaises(AssertionError):admission(*args)
    def test_only_actual_pair_uuid_is_eligible(self):
        session=self.fixture()[0];visibility=dict(slurm_job_id='45',hostname='node.example',gpu_uuids=['GPU-a','GPU-b'])
        visibility_gate(visibility,session)
        for replacement in [dict(gpu_uuids=['GPU-b','GPU-c']),dict(gpu_uuids=['GPU-a','GPU-a']),dict(slurm_job_id='44'),dict(hostname='other')]:
            altered=dict(visibility,**replacement)
            with self.assertRaises(AssertionError):visibility_gate(altered,session)

if __name__=='__main__':unittest.main()
