import unittest
from review import accounting

class Accounting(unittest.TestCase):
    def row(self,state='COMPLETED',seconds='7200',gpus='2'):
        return f'16473859|{state}|0:0|start|end|{seconds}|cpu=16,gres/gpu={gpus},gres/gpu:h200={gpus}|\n'
    def test_live_parent_rejected(self):
        with self.assertRaisesRegex(AssertionError,'terminal'):accounting(self.row('RUNNING'))
    def test_other_job_rejected(self):
        with self.assertRaisesRegex(AssertionError,'exact parent'):accounting(self.row().replace('16473859','123'))
    def test_actual_time_and_two_devices(self):
        r=accounting(self.row(seconds='7259'))
        self.assertEqual(r['elapsed_s'],7259)
        self.assertEqual(r['allocated_gpu_hours'],7259*2/3600)
    def test_preemption_is_terminal_not_scientific_success(self):
        self.assertEqual(accounting(self.row('PREEMPTED'))['terminal_state'],'PREEMPTED')
    def test_other_GPU_count_rejected(self):
        with self.assertRaises(AssertionError):accounting(self.row(gpus='4'))

if __name__=='__main__':unittest.main()
