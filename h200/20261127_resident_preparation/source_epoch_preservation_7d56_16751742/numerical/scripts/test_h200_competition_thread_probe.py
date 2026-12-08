"""CPU diagnostic lifecycle contracts; no CUDA qualification."""
from contextlib import contextmanager,nullcontext
import threading,time,unittest
from h200_competition_thread_probe import run_binding
class Probe(unittest.TestCase):
    def test_action_runs_three_times_inside_one_owned_binding(self):
        events=[]
        @contextmanager
        def binding():
            events.append('enter')
            try:yield
            finally:events.append('leave')
        def action():events.append('action');return dict(ok=True)
        row=run_binding(binding,action)
        self.assertEqual(events,['enter','action','action','action','leave']);self.assertEqual(row['status'],'passed');self.assertFalse(row['thread_alive_after_join'])
    def test_binding_exception_retains_original_traceback(self):
        @contextmanager
        def binding():raise RuntimeError('fresh context missing');yield
        row=run_binding(binding,lambda:None);self.assertEqual(row['status'],'failed');self.assertIn('fresh context missing',row['traceback']);self.assertEqual(row['iterations'],[])
    def test_action_exception_still_restores_binding(self):
        restored=[]
        @contextmanager
        def binding():
            try:yield
            finally:restored.append(True)
        def action():raise ValueError('native proof failed')
        row=run_binding(binding,action);self.assertEqual(restored,[True]);self.assertIn('native proof failed',row['error']);self.assertFalse(row['thread_alive_after_join'])
    def test_timeout_is_failed_not_completed(self):
        done=threading.Event()
        row=run_binding(nullcontext,lambda:done.wait(.1),timeout_s=.01)
        self.assertEqual(row['status'],'failed');self.assertTrue(row['thread_alive_after_join']);done.set()
if __name__=='__main__':unittest.main()
