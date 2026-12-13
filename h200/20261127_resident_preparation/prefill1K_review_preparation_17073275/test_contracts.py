import copy,hashlib,importlib.util,json
from pathlib import Path
import tempfile,unittest
from unittest.mock import patch
spec=importlib.util.spec_from_file_location('prefill1K_reader',Path(__file__).with_name('read_physical.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Physical(unittest.TestCase):
 def test_pair_idle_rejects_missing_or_busy_allocated_device(self):
  valid=dict(required_s=10,samples=[dict(unix_ns=n,processes={'GPU-a':[],'GPU-b':[]}) for n in (1,2)])
  self.assertEqual(m.pair_idle(valid,['GPU-a','GPU-b'],3)['samples'],2)
  for changed in (dict(valid,required_s=1),dict(valid,samples=[dict(unix_ns=1,processes={'GPU-a':[]})]),dict(valid,samples=[dict(unix_ns=n,processes={'GPU-a':[],'GPU-b':[7]}) for n in (1,2)])):
   with self.assertRaises(AssertionError):m.pair_idle(changed,['GPU-a','GPU-b'],3)
 def rows(self):return [dict(acquisition=a,condition=c) for a in range(3) for c in ('whole','chunk256')]
 def test_complete_six_arms_required(self):
  self.assertTrue(m.complete_pairs(self.rows()));self.assertFalse(m.complete_pairs(self.rows()[:-1]))
 def test_duplicate_acquisition_cannot_replace_missing_pair(self):
  rows=self.rows();rows[-1]=copy.deepcopy(rows[0])
  with self.assertRaises(AssertionError):m.complete_pairs(rows)
 def test_unknown_arm_or_acquisition_rejected(self):
  for key,value in [('condition','chunk4096'),('acquisition',3),('acquisition',True)]:
   rows=self.rows();rows[0][key]=value
   with self.assertRaises(AssertionError):m.complete_pairs(rows)
 def test_counter_command_uses_actual_generic_frozen_entry(self):
  session=dict(cuda_home='/cuda',python='/python',frozen_source_root='/frozen',gpu_uuid='GPU-owned')
  command=m.counter_command(session,Path('/case'),'label',Path('/cfg'),1,'chunk256')
  self.assertEqual(command[:7],['/cuda/bin/ncu','--replay-mode','app-range','--clock-control','none','--cache-control','none'])
  self.assertIn('/frozen/scripts/h200_prefill_replay.py',command);self.assertIn('faulthandler',command)
  self.assertNotIn('/frozen/scripts/h200_startup_diagnostic.py',command)
  self.assertEqual(command[command.index('--gpu-uuid')+1],'GPU-owned');self.assertIn('--selected-condition-only',command)
 def test_counter_requires_physical_DRAM_L2_and_duration(self):
  valid={1:{'dram__bytes_read.sum':100,'dram__bytes_write.sum':0,'lts__t_bytes.sum':150,'gpu__time_duration.sum':20}}
  self.assertTrue(m.positive_metrics(valid))
  for key,value in [('dram__bytes_read.sum',0),('dram__bytes_write.sum',-1),('lts__t_bytes.sum',0),('gpu__time_duration.sum',0)]:
   changed=copy.deepcopy(valid);changed[1][key]=value
   with self.assertRaises(AssertionError):m.positive_metrics(changed)
 def test_multiple_ranges_not_silently_summed(self):
  with self.assertRaises(AssertionError):m.positive_metrics({1:{},2:{}})
 def test_closed_CPU_import_binds_driver_command_log_and_cleanup(self):
  with tempfile.TemporaryDirectory() as directory:
   log=Path(directory)/'import.log';log.write_text('raw report')
   receipt=dict(status='complete',returncode=0,GPU_execution=False,command=['ncu','--import','report'],private_driver_sha256='driver',cleanup=dict(cleanup_complete=True,remaining_live_pids=[]),log_sha256=m.sha(log))
   self.assertTrue(m.private_import(receipt,receipt['command'],log,'driver'))
   for field,value in [('private_driver_sha256','other'),('returncode',1),('log_sha256','wrong'),('cleanup',dict(cleanup_complete=False,remaining_live_pids=[7]))]:
    changed=copy.deepcopy(receipt);changed[field]=value
    with self.assertRaises(AssertionError):m.private_import(changed,receipt['command'],log,'driver')
 def test_live_parent_rejection_precedes_case_read(self):
  with patch.object(m,'module') as module:
   reviewer=module.return_value;reviewer.review_provenance.side_effect=AssertionError('parent is live')
   with patch.object(m,'load') as load,patch.object(m,'sha') as sha:
    with self.assertRaisesRegex(AssertionError,'parent is live'):m.review(Path('/missing'),Path('/missing'),Path('/missing'),closure_record=Path('/closure'))
    reviewer.review_provenance.assert_called_once_with(Path('/missing'),Path('/missing'),m.JOB,Path('/missing'),'stock',closure_path=Path('/closure'))
    load.assert_not_called();sha.assert_not_called()
if __name__=='__main__':unittest.main()
