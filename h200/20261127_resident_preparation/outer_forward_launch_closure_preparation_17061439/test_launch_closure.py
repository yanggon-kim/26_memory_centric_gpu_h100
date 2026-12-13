import copy,importlib.util
from pathlib import Path
import unittest
p=Path(__file__).with_name('launch_closure.py');spec=importlib.util.spec_from_file_location('launch_closure_candidate',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Closure(unittest.TestCase):
 def fixture(self):
  a=dict(table='RUNTIME',event_rowid=1,name='cudaLaunchKernel_v7000',correlationId=7,start=20,end=30,globalTid=1)
  k=dict(event_rowid=3,correlationId=7,start=1000,end=2000,graphNodeId=0)
  return [a],[k],dict(start=10,end=90)
 def test_late_GPU_work_has_host_launch_bijection(self):
  r=m.closure(*self.fixture());self.assertTrue(r['passed']);self.assertFalse(r['trace_completeness_qualified'])
 def test_launch_API_without_kernel_blocks(self):
  a,k,s=self.fixture();r=m.closure(a,[],s);self.assertFalse(r['passed']);self.assertEqual(len(r['launch_APIs_without_kernel']),1)
 def test_kernel_without_API_blocks(self):
  a,k,s=self.fixture();r=m.closure([],k,s);self.assertFalse(r['passed']);self.assertEqual(len(r['kernels_with_missing_or_ambiguous_API']),1)
 def test_two_kernel_records_for_one_API_block(self):
  a,k,s=self.fixture();k.append(dict(k[0],event_rowid=4));r=m.closure(a,k,s);self.assertFalse(r['passed']);self.assertEqual(len(r['launch_APIs_with_multiple_kernels']),1)
 def test_duplicate_driver_runtime_correlation_blocks(self):
  a,k,s=self.fixture();a.append(dict(a[0],table='DRIVER'));r=m.closure(a,k,s);self.assertFalse(r['passed']);self.assertTrue(r['ambiguous_API_correlations'])
 def test_GPU_time_inside_host_span_does_not_repair_outside_launch(self):
  a,k,s=self.fixture();a[0].update(start=100,end=110);k[0].update(start=20,end=30);r=m.closure(a,k,s);self.assertFalse(r['passed']);self.assertEqual(r['kernel_rowids_outside_capture_launch'],[3])
 def test_graph_node_blocks_eager_claim(self):
  a,k,s=self.fixture();k[0]['graphNodeId']=11;self.assertFalse(m.closure(a,k,s)['passed'])
 def test_graph_API_blocks_eager_claim(self):
  a,k,s=self.fixture();a.append(dict(a[0],event_rowid=2,correlationId=8,name='cudaGraphLaunch_v10000'));self.assertFalse(m.closure(a,k,s)['passed'])
 def test_unknown_launch_family_stays_explicit_and_blocking(self):
  a,k,s=self.fixture();a.append(dict(a[0],event_rowid=2,correlationId=8,name='futureLaunchKernel'));r=m.closure(a,k,s);self.assertFalse(r['passed']);self.assertEqual(r['unknown_selected_launch_APIs'][0]['name'],'futureLaunchKernel')
 def test_host_callback_API_does_not_require_GPU_kernel(self):
  a,k,s=self.fixture();a.append(dict(a[0],event_rowid=2,correlationId=8,name='cudaLaunchHostFunc_v10000'));self.assertTrue(m.closure(a,k,s)['passed'])
 def test_empty_capture_cannot_pass(self):self.assertFalse(m.closure([],[],dict(start=0,end=1))['passed'])
if __name__=='__main__':unittest.main()
