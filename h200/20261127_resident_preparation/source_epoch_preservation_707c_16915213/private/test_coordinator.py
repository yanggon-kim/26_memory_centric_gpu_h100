"""Reject invalid allocation, unsafe targets and dependent GPU work after CPU failure."""
import datetime as dt
from pathlib import Path
import tempfile
import time
import types
import unittest
from unittest.mock import patch
import allocation_entrypoint as entry
import budget_prefill_traffic as traffic
import compiler_flow
import thermal_guard
import startup_barrier
from h200_priority_campaign import write


class Coordinator(unittest.TestCase):
    def test_exact_owned_pair_and_complete_deadline(self):
        now=dt.datetime.fromisoformat('2026-12-10T00:00:00+00:00').timestamp()
        fields=dict(JobId='123',JobState='RUNNING',UserId='jkim4112(3449576)',NodeList='node',
            AllocTRES='gres/gpu=2,gres/gpu:h200=2',EndTime='2026-12-10T02:00:00+00:00')
        self.assertEqual(entry.allocation_gate(fields,'123','node.domain',3449576,now),now+6300)
        for change in ({'JobState':'PENDING'},{'NodeList':'other'}, {'UserId':'other(1)'},
                       {'AllocTRES':'gres/gpu=4,gres/gpu:h200=4'},{'JobId':'124'}):
            with self.assertRaises(AssertionError):
                entry.allocation_gate(dict(fields,**change),'123','node',3449576,now)
        with self.assertRaises(AssertionError):
            entry.allocation_gate(fields,'123','node',3449576,now+3000)

    def test_counter_command_uses_only_new_budget_and_explicit_wrapper(self):
        worker=types.SimpleNamespace(cuda=Path('/cuda'),py=Path('/python'),script=Path('/frozen/scripts'),uuid='GPU-owned')
        command=list(map(str,traffic.counter_command(worker,Path('/cfg'),Path('/out'),Path('/report'),2,'chunk4096')))
        self.assertIn('/frozen/scripts/h200_startup_diagnostic.py',command)
        self.assertEqual(command[command.index('--entry')+1],'h200_prefill_budget4096_replay.py')
        self.assertEqual(command[command.index('--profile-condition')+1],'chunk4096')
        self.assertIn('--selected-condition-only',command)
        for acquisition,condition in ((3,'chunk4096'),(0,'chunk1024')):
            with self.assertRaises(AssertionError):
                traffic.counter_command(worker,Path('/cfg'),Path('/out'),Path('/report'),acquisition,condition)

    def test_CPU_failure_hides_GPUs_and_prevents_GPU_pilot(self):
        calls=[]
        def run(root,label,command,timeout,gpu,env):
            calls.append(dict(timeout=timeout,gpu=gpu,env=env,command=command))
            return dict(status='failed')
        with tempfile.TemporaryDirectory() as tmp:
            hs=types.SimpleNamespace(verify_allocation=lambda:dict(effective_launch_cutoff_unix_s=time.time()+6000),
                environment=lambda:dict(CUDA_VISIBLE_DEVICES='GPU-owned'),run=run)
            worker=types.SimpleNamespace(root=Path(tmp),hs=hs,py=Path('/python'),script=Path('/frozen/scripts'))
            with self.assertRaisesRegex(AssertionError,'CPU configuration preflight failed'):
                compiler_flow.capture(worker)
            self.assertEqual(len(calls),1)
            self.assertIs(calls[0]['gpu'],False)
            self.assertEqual(calls[0]['env']['CUDA_VISIBLE_DEVICES'],'')
            self.assertEqual(calls[0]['timeout'],90)

    def test_thermal_targets_require_owned_job_group_and_explicit_uuid(self):
        args=['python','/frozen/h200_compiler_provenance_pilot.py','--gpu-uuid','GPU-owned','--output','/case/runs/pilot']
        self.assertEqual(thermal_guard.validate_target(dict(pid=123),args,dict(SLURM_JOB_ID='job'),
            3449576,123,'job',Path('/case'),3449576),123)
        self.assertTrue(thermal_guard.target_gpu_matches(args,'GPU-owned'))
        self.assertFalse(thermal_guard.target_gpu_matches(args,'GPU-other'))
        for group,job in ((124,'job'),(123,'other')):
            with self.assertRaises(AssertionError):
                thermal_guard.validate_target(dict(pid=123),args,dict(SLURM_JOB_ID='job'),
                    3449576,group,job,Path('/case'),3449576)

    def test_physical_start_requires_closed_own_reference_groups_and_idle_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            settings=dict(slurm_job_id='job',frozen_source_identity='NUM',
                protocol='independent_compiler_repair_prefill4096_v1',monitor_spool_protocol='node_local_jsonl_v1',prefill_context=16384)
            worker=types.SimpleNamespace(root=root,settings=settings,uuid='GPU-owned')
            write(root/'results/current_process.json',dict(status='idle'))
            for index,label in enumerate(('inventory','P4a_prefill_c16384_smoke','P4a_prefill_c16384_smoke_hf')):
                write(root/'results/processes'/(label+'.json'),dict(status='complete',exit_code=0,pid=100+index,
                    label=label,source_freeze_identity='NUM',allocation_verification=dict(job_id='job')))
            nv=types.SimpleNamespace(nvmlInit=lambda:None,nvmlShutdown=lambda:None,
                nvmlDeviceGetHandleByUUID=lambda value:value,nvmlDeviceGetComputeRunningProcesses=lambda h:[])
            import sys
            with patch('h200_process_group.members',return_value=[]),patch('publication.assert_publishers_stopped'),patch.dict(sys.modules,pynvml=nv):
                startup_barrier.await_own_reference_release(worker)
                with patch('h200_process_group.members',return_value=[999]):
                    with self.assertRaises(AssertionError):startup_barrier.await_own_reference_release(worker)
                nv.nvmlDeviceGetComputeRunningProcesses=lambda h:[999]
                with self.assertRaises(AssertionError):startup_barrier.await_own_reference_release(worker)
                nv.nvmlDeviceGetComputeRunningProcesses=lambda h:[]
                (root/'results/processes/P4a_prefill_c16384_smoke_hf.json').unlink()
                with self.assertRaises(AssertionError):startup_barrier.await_own_reference_release(worker)


if __name__=='__main__':
    unittest.main()
