import copy
import datetime as dt
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import allocation_entrypoint as entry
import test_budget_prefill as budget_fixture
from h200_prefill_budget_resident import condition_plan
from h200_prefill_budget_replay_review import qualify
from h200_priority_campaign import write
import startup_barrier as barrier

class PhysicalFirst(unittest.TestCase):
    def test_exact_pair_and_complete_time_required(self):
        now=dt.datetime.fromisoformat('2026-12-10T00:00:00+00:00').timestamp()
        fields=dict(JobId='123',JobState='RUNNING',UserId='jkim4112(3449576)',NodeList='node',
            AllocTRES='gres/gpu=2,gres/gpu:h200=2',EndTime='2026-12-10T02:00:00+00:00')
        self.assertEqual(entry.allocation_gate(fields,'123','node.domain',3449576,now),now+6300)
        for change in ({'JobState':'PENDING'},{'NodeList':'other'}, {'UserId':'other(1)'},
            {'AllocTRES':'gres/gpu=4,gres/gpu:h200=4'},{'JobId':'124'}):
            with self.assertRaises(AssertionError):entry.allocation_gate(dict(fields,**change),'123','node',3449576,now)
        with self.assertRaises(AssertionError):entry.allocation_gate(fields,'123','node',3449576,now+3000)

    def test_32k_plan_retains_history_and_budget(self):
        self.assertEqual(condition_plan(32704,True,'whole',False,False),[('whole',32704,True),('chunk1024',1024,False)])
        self.assertEqual(condition_plan(32704,True,'chunk1024',True,True),[('chunk1024',1024,False)])
        with self.assertRaises(AssertionError):condition_plan(32704,True,'chunk1024',True,False)

    def test_32k_replay_requires_last_short_chunk_and_full_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);native,out,manifest=budget_fixture.Budget().fixture(base)
            case=native['cases'][0];case.update(context_length=32704,prompt_ids=[[7]*32704])
            prefix=case['trials'][0]['prefill_and_first_token']
            prefix.update(input_prompt_tokens=32704,actual_prefill_steps=32,
                scheduler_rows=[dict(composition='prefill_only',any_preempted_request=False,post_prompt_input_queries=0,
                    requests=[dict(computed_tokens_before_step=i*1024,original_prompt_tokens=32704,prompt_input_queries=min(1024,32704-i*1024))]) for i in range(32)])
            for trial in case['trials']:trial['prefill_and_first_token']=copy.deepcopy(prefix)
            write(out/'chunk1024/run.json',native)
            interval=out/'chunk1024/prefill_interval_output.json'
            write(interval,dict(prefix='chunk1024_measured0',prefill=prefix,first_selected_ids=[[42]]))
            self.assertTrue(qualify(base,native,'chunk1024','GPU-CPU-fixture')['passed'])
            broken=copy.deepcopy(native);broken['cases'][0]['trials'][0]['output_ids']=[[42]*63]
            write(out/'chunk1024/run.json',broken)
            self.assertFalse(qualify(base,native,'chunk1024','GPU-CPU-fixture')['passed'])
            write(out/'chunk1024/run.json',native)
            bad=copy.deepcopy(prefix);bad['scheduler_rows'][-1]['requests'][0]['prompt_input_queries']=1024
            write(interval,dict(prefix='chunk1024_measured0',prefill=bad,first_selected_ids=[[42]]))
            self.assertFalse(qualify(base,native,'chunk1024','GPU-CPU-fixture')['passed'])

    def test_own_barrier_needs_both_closed_references_and_no_owned_gpu_process(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);settings=dict(slurm_job_id='123',frozen_source_identity='NUM',
                protocol='independent_physical_prefill_v1',monitor_spool_protocol='node_local_jsonl_v1',prefill_context=16384)
            worker=types.SimpleNamespace(root=root,settings=settings,uuid='GPU-owned')
            write(root/'results/current_process.json',dict(status='idle'))
            for index,label in enumerate(('inventory','P4a_prefill_c16384_smoke','P4a_prefill_c16384_smoke_hf')):
                write(root/'results/processes'/(label+'.json'),dict(status='complete',exit_code=0,pid=100+index,
                    label=label,source_freeze_identity='NUM',allocation_verification=dict(job_id='123')))
            nv=types.SimpleNamespace(nvmlInit=lambda:None,nvmlShutdown=lambda:None,
                nvmlDeviceGetHandleByUUID=lambda u:u,nvmlDeviceGetComputeRunningProcesses=lambda h:[])
            with patch('h200_process_group.members',return_value=[]),patch('publication.assert_publishers_stopped'),patch.dict(sys.modules,pynvml=nv):
                barrier.await_own_reference_release(worker)
                self.assertEqual(json.loads((root/'results/profiler_startup_barrier.json').read_text())['gpu_uuid'],'GPU-owned')
                with patch('h200_process_group.members',return_value=[9]):
                    with self.assertRaises(AssertionError):barrier.await_own_reference_release(worker)
                nv.nvmlDeviceGetComputeRunningProcesses=lambda h:[9]
                with self.assertRaises(AssertionError):barrier.await_own_reference_release(worker)
                nv.nvmlDeviceGetComputeRunningProcesses=lambda h:[]
                (root/'results/processes/P4a_prefill_c16384_smoke_hf.json').unlink()
                with self.assertRaises(AssertionError):barrier.await_own_reference_release(worker)
