import importlib.util
from pathlib import Path
import sys
import unittest
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir());sys.path.insert(0,str(REPO/'scripts'))
spec=importlib.util.spec_from_file_location('semantic_launch_reader',HERE/'semantic_launches.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class LaunchProof(unittest.TestCase):
 def fixture(self):
  events=[dict(index=0,label='outer',parent=None,status='closed',pushed=True,layer=None,category='model_outer'),dict(index=1,label='layer0',parent=0,status='closed',pushed=True,layer=0,category='layer_other')]
  ranges=[dict(resolved_text='outer',start=10,end=90,globalTid=17),dict(resolved_text='layer0',start=20,end=60,globalTid=17)]
  kernel=dict(event_rowid=1,start=1000,end=2000,launch_API=dict(start=30,end=40,globalTid=17))
  return events,ranges,[kernel]
 def test_host_launch_correlation_despite_late_GPU_execution(self):
  result=m.correlate(*self.fixture());self.assertTrue(result['all_core_callbacks_have_launch_correlated_kernels']);self.assertEqual(result['launch_count_by_innermost_category'],{'layer_other':1})
 def test_missing_NVTX_callback_rejected(self):
  e,r,k=self.fixture()
  with self.assertRaises(AssertionError):m.correlate(e,r[:1],k)
 def test_duplicate_NVTX_label_rejected(self):
  e,r,k=self.fixture()
  with self.assertRaises(AssertionError):m.correlate(e,r+[r[0]],k)
 def test_wrong_host_thread_leaves_unmatched(self):
  e,r,k=self.fixture();k[0]['launch_API']['globalTid']=18
  result=m.correlate(e,r,k);self.assertFalse(result['all_core_callbacks_have_launch_correlated_kernels']);self.assertEqual(result['launch_unmatched_kernel_rowids'],[1])
 def test_GPU_time_inside_host_span_does_not_create_attribution(self):
  e,r,k=self.fixture();k[0].update(start=30,end=40);k[0]['launch_API'].update(start=100,end=110)
  self.assertFalse(m.correlate(e,r,k)['all_core_callbacks_have_launch_correlated_kernels'])
 def test_cross_thread_parent_child_rejected(self):
  e,r,k=self.fixture();r[1]['globalTid']=18
  with self.assertRaises(AssertionError):m.correlate(e,r,k)
 def test_ambiguous_innermost_scope_retained(self):
  e,r,k=self.fixture();r[1].update(start=10,end=90)
  result=m.correlate(e,r,k);self.assertEqual(result['launch_ambiguous_kernel_rowids'],[1]);self.assertFalse(result['all_core_callbacks_have_launch_correlated_kernels'])
if __name__=='__main__':unittest.main()
