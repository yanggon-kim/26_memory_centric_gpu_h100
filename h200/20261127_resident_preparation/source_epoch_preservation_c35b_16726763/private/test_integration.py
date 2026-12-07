"""CPU checks of actual future case, allocation and thermal dispatch; no GPU calls."""
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def module(name):
    spec=importlib.util.spec_from_file_location('R38_'+name,HERE/(name+'.py'))
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
case=module('case');pipeline=module('pipeline');parent=module('allocation_entrypoint');thermal=module('thermal_guard')

class Integration(unittest.TestCase):
    def test_allocation_requires_owned_running_two_H200s_and_full_bound(self):
        fields=dict(JobId='42',JobState='RUNNING',UserId='jkim4112(3449576)',NodeList='owned',
            AllocTRES='gres/gpu=2,gres/gpu:h200=2',EndTime='2100-01-01T01:00:00+00:00')
        cutoff=dt.datetime.fromisoformat(fields['EndTime']).timestamp()-900
        self.assertEqual(parent.allocation_gate(fields,'42','owned',3449576,cutoff-1380),cutoff)
        for change in ({'JobState':'PENDING'},{'NodeList':'foreign'},{'AllocTRES':'gres/gpu=1,gres/gpu:h200=1'}):
            with self.subTest(change=change),self.assertRaises(AssertionError):
                parent.allocation_gate(dict(fields,**change),'42','owned',3449576,cutoff-1380)
        with self.assertRaises(AssertionError):parent.allocation_gate(fields,'42','owned',3449576,cutoff-1379)

    def test_pipeline_admission_preserves_inventory_and_full_phase_budget(self):
        session={'launch_cutoff':'2100-01-01T00:00:00+00:00'}
        end=dt.datetime.fromisoformat(session['launch_cutoff']).timestamp()
        self.assertEqual(pipeline.admission(session,end-1380),1380)
        with self.assertRaises(AssertionError):pipeline.admission(session,end-1379)

    def test_native_runner_is_thermal_guarded_only_for_owned_UUID_job_case_and_group(self):
        args=['/python','/frozen/scripts/h200_producer_compute_phase.py','--gpu-uuid','GPU-owned','--output','/case/runs/a0']
        self.assertIn('h200_producer_compute_phase.py',thermal.ENTRIES)
        self.assertEqual(thermal.validate_target({'pid':42},args,{'SLURM_JOB_ID':'7'},10,42,'7',Path('/case'),10),42)
        self.assertTrue(thermal.target_gpu_matches(args,'GPU-owned'))
        self.assertFalse(thermal.target_gpu_matches(args,'GPU-foreign'))
        for env,uid,group,root in [({'SLURM_JOB_ID':'8'},10,42,Path('/case')),({'SLURM_JOB_ID':'7'},11,42,Path('/case')),({'SLURM_JOB_ID':'7'},10,1,Path('/case')),({'SLURM_JOB_ID':'7'},10,42,Path('/foreign'))]:
            with self.assertRaises(AssertionError):thermal.validate_target({'pid':42},args,env,uid,group,'7',root,10)

    def test_promoted_modules_match_preserved_private_sources(self):
        for name in ('h200_producer_compute_phase.py','h200_producer_compute_clock_pilot.py'):
            self.assertEqual((HERE/name).read_bytes(),(REPO/'scripts'/name).read_bytes())

    def exercise(self,failed=None):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);frozen=root/'frozen';scripts=frozen/'scripts';scripts.mkdir(parents=True)
            for name in ('h200_producer_compute_phase.py','h200_producer_compute_clock_pilot.py'):
                shutil.copyfile(HERE/name,scripts/name)
            spec=importlib.util.spec_from_file_location('fixture_phase',scripts/'h200_producer_compute_phase.py')
            phase=importlib.util.module_from_spec(spec);spec.loader.exec_module(phase)
            calls=[]
            def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
            def write(p,data):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(data))
            def execute(label,command,timeout):
                calls.append((label,list(map(str,command)),timeout));output=Path(command[command.index('--output')+1])
                if 'memory_control' in label:
                    for name in ('shoreline_native.py','shoreline_kernels.py','shoreline_green.py'):(scripts/name).write_text(name)
                    data=dict(status='complete',hardware={'uuid':'GPU-owned'},policy=dict(warmups=3,trials=10,seed=20261013),
                        source_sha256={n:sha(scripts/n) for n in ('shoreline_native.py','shoreline_kernels.py','shoreline_green.py')},
                        cases=[dict(id='stream_512mib',correctness='passed',metadata=dict(pattern='stream',footprint_bytes=512*1024**2),trials=[{'gpu_event_ms':1}]*10)])
                else:
                    a=int(command[command.index('--acquisition')+1]);data=dict(status='synthetic_pilot_complete_pending_independent_review',
                        protocol=phase.PROTOCOL,configuration=phase.configuration(),acquisition=a,gpu_uuid='GPU-owned',numerical_identity='epoch',
                        source_sha256=sha(scripts/'h200_producer_compute_phase.py'),clock_samples=[dict(gpu_uuid='GPU-owned',thermal_active=False)],
                        rows=[dict(arm=arm,trial=i,warmup=i<3,status='complete') for arm in phase.order(a) for i in range(6)],model_loaded=False,producer_timing_qualified=False)
                write(output/'run.json',data)
                return {'status':'failed' if label==failed else 'complete'}
            worker=SimpleNamespace(script=scripts,root=root/'case',settings={'frozen_source_root':str(frozen),'frozen_source_identity':'epoch'},
                uuid='GPU-owned',py='/python',execute=execute,hs=SimpleNamespace(verify_allocation=lambda:{'effective_launch_cutoff_unix_s':10**12}))
            helper=SimpleNamespace(load=lambda p:json.loads(Path(p).read_text()),write=write,sha=sha,limitation=lambda *a:None)
            with patch.dict(sys.modules,{'h200_priority_campaign':helper}):
                try:result=case.run_phase(worker);error=None
                except AssertionError as ex:result=None;error=ex
            retained=json.loads((worker.root/'results/producer_compute_phase_pilot.json').read_text())
            return result,error,calls,retained

    def test_actual_case_dispatches_frozen_controller_known_byte_then_three_processes(self):
        result,error,calls,retained=self.exercise()
        self.assertIsNone(error);self.assertEqual(len(calls),4)
        self.assertEqual([c[2] for c in calls],[240]*4)
        self.assertEqual(result['status'],'fixed_native_phase_pilot_captured_pending_independent_review')
        self.assertFalse(result['producer_timing_qualified']);self.assertEqual(len(retained['captures']),3)

    def test_actual_case_stops_and_retains_partial_on_middle_process_failure(self):
        result,error,calls,retained=self.exercise('producer_compute_phase_a1')
        self.assertIsNotNone(error);self.assertEqual(len(calls),3)
        self.assertEqual(retained['status'],'failed_or_partial');self.assertEqual(len(retained['captures']),1)

if __name__=='__main__':unittest.main()
