import copy,importlib.util
from pathlib import Path
import unittest
spec=importlib.util.spec_from_file_location('joint_review_candidate',Path(__file__).with_name('review_job.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Joint(unittest.TestCase):
 def fixture(self):
  p=dict(unresolved_API_kernel_records=[],outside_capture_launch_rowids=[],foreign_kernel_globalPids=[],
   worker_steps=dict(status='structural_worker_step_context_agreement'),all_observed_capture_kernels_full_context=True,
   semantic_launch_review=dict(all_core_callbacks_have_launch_correlated_kernels=True,profiler_diagnostics=dict(blocking_diagnostics=[])))
  return p,dict(passed=True)
 def test_green_consumer_requires_all_joint_observations(self):
  p,c=self.fixture();self.assertTrue(m.joint_observations(p,c,'consumer','green112'))
  for key in ('unresolved_API_kernel_records','outside_capture_launch_rowids','foreign_kernel_globalPids'):
   bad=copy.deepcopy(p);bad[key]=[1];self.assertFalse(m.joint_observations(bad,c,'consumer','green112'))
 def test_record_closure_does_not_override_actor_warning(self):
  p,c=self.fixture();p['semantic_launch_review']['profiler_diagnostics']['blocking_diagnostics']=[dict(message='Lost CUDA events')]
  self.assertFalse(m.joint_observations(p,c,'consumer','green112'))
 def test_context_failure_blocks_module_success(self):
  p,c=self.fixture();p['worker_steps']['status']='structural_worker_step_context_unresolved';self.assertFalse(m.joint_observations(p,c,'consumer','green112'))
 def test_full_context_failure_blocks_stock_producer(self):
  p,c=self.fixture();p['all_observed_capture_kernels_full_context']=False;self.assertFalse(m.joint_observations(p,c,'producer','stock'))
 def test_empty_model_callbacks_block_API_success(self):
  p,c=self.fixture();p['semantic_launch_review']['all_core_callbacks_have_launch_correlated_kernels']=False;self.assertFalse(m.joint_observations(p,c,'consumer','green112'))
 def test_reverse_API_gap_blocks_context_success(self):
  p,c=self.fixture();c['passed']=False;self.assertFalse(m.joint_observations(p,c,'consumer','green112'))
if __name__=='__main__':unittest.main()
