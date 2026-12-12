import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys,unittest
import os,json,subprocess,tempfile,time
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir());sys.path.insert(0,str(REPO/'scripts'))
sys.path.insert(0,str(HERE/'candidate'))
def module(name):
 spec=importlib.util.spec_from_file_location(name,HERE/'candidate'/(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
m=module('prefill1k');owner=module('allocation_entrypoint');thermal=module('thermal_guard')
class Continuation(unittest.TestCase):
 def test_interrupt_cleanup_stops_actual_owned_CPU_fixture_group(self):
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory);(root/'results').mkdir()
   args=[sys.executable,'-c','import time; time.sleep(60)','h200_prefill_replay.py','--gpu-uuid','GPU-owned','--output',str(root/'runs/a')]
   process=subprocess.Popen(args,env=dict(os.environ,SLURM_JOB_ID='123'),start_new_session=True)
   try:
    (root/'results/current_process.json').write_text(json.dumps(dict(pid=process.pid,status='starting')))
    result=m.cleanup_current(root,dict(slurm_job_id='123',gpu_uuid='GPU-owned'))
    self.assertTrue(result['cleanup_complete']);self.assertEqual(result['status'],'owned_numerical_group_stopped')
    process.wait(timeout=5)
   finally:
    try:os.killpg(process.pid,9)
    except ProcessLookupError:pass
    process.wait(timeout=5)

 def test_profile_uses_generic_selected_replay_and_no_clock_changes(self):
  w=SimpleNamespace(cuda=Path('/cuda'),py='/runtime/python',script=Path('/frozen/scripts'),uuid='GPU-owned')
  command=list(map(str,m.counter_command(w,Path('/cfg'),Path('/out'),Path('/report'),2,'chunk256')))
  self.assertEqual(command[:7],['/cuda/bin/ncu','--replay-mode','app-range','--clock-control','none','--cache-control','none'])
  self.assertIn('/frozen/scripts/h200_prefill_replay.py',command);self.assertIn('--selected-condition-only',command)
  self.assertNotIn('h200_startup_diagnostic.py',' '.join(command));self.assertEqual(command[command.index('--gpu-uuid')+1],'GPU-owned')
 def test_physical_arms_reject_out_of_scope_conditions(self):
  for arm in ('chunk4096','stock','unknown'):
   with self.assertRaises(AssertionError):m.counter_command(None,None,None,None,0,arm)
 def test_non1K_context_rejected_before_worker_use(self):
  for context in (8192,16384,32704):
   with self.assertRaises(AssertionError):m.capture(None,context)
 def test_allocation_requires_two_actual_H200s_and_complete_first_bound(self):
  fields=dict(JobId='1',JobState='RUNNING',UserId='jkim4112(3449576)',NodeList='owned',AllocTRES='gres/gpu=2,gres/gpu:h200=2',EndTime='2026-12-12T20:00:00')
  import datetime as dt
  end=dt.datetime.fromisoformat(fields['EndTime']).timestamp()
  self.assertEqual(owner.allocation_gate(fields,'1','owned.test',3449576,end-6000),end)
  with self.assertRaises(AssertionError):owner.allocation_gate(fields,'1','owned.test',3449576,end-4900)
  fields['AllocTRES']='gres/gpu=4,gres/gpu:h200=4'
  with self.assertRaises(AssertionError):owner.allocation_gate(fields,'1','owned.test',3449576,end-6000)
 def test_thermal_stop_only_explicit_owned_target(self):
  args=['/runtime/python','/frozen/scripts/h200_prefill_replay.py','--gpu-uuid','GPU-owned','--output','/case/runs/a']
  self.assertTrue(thermal.target_gpu_matches(args,'GPU-owned'));self.assertFalse(thermal.target_gpu_matches(args,'GPU-other'))
  self.assertEqual(thermal.validate_target({'pid':12},args,{'SLURM_JOB_ID':'1'},3449576,12,'1',Path('/case'),3449576),12)
  with self.assertRaises(AssertionError):thermal.validate_target({'pid':12},args,{'SLURM_JOB_ID':'2'},3449576,12,'1',Path('/case'),3449576)
if __name__=='__main__':unittest.main()
