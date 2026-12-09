"""Actual frozen-controller dispatch and protection boundaries on CPU fixtures."""
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
import h200_priority_campaign as helper
import publication
import test_model_clock_case as model_fixture
import test_model_prefill_clock as reference_fixture

def module(name):
    spec=importlib.util.spec_from_file_location('R41_'+name,HERE/(name+'.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
case=module('case');parent=module('allocation_entrypoint');pipeline=module('pipeline');thermal=module('thermal_guard')

class Dispatch(unittest.TestCase):
    def test_batch_dispatches_this_exact_candidate(self):
        batch=(HERE/'paired_pipeline.sbatch.sh').read_text()
        self.assertIn(str(HERE.relative_to(REPO)/'allocation_entrypoint.py'),batch)
        self.assertNotIn('producer_model_clock_preparation_16775102',batch)
    def test_owned_allocation_and_remaining_case_bounds(self):
        fields=dict(JobId='42',JobState='RUNNING',UserId='jkim4112(3449576)',NodeList='owned',
            AllocTRES='gres/gpu=2,gres/gpu:h200=2',EndTime='2100-01-01T01:00:00+00:00')
        cutoff=dt.datetime.fromisoformat(fields['EndTime']).timestamp()-900
        self.assertEqual(parent.allocation_gate(fields,'42','owned',3449576,cutoff-2100),cutoff)
        for change in ({'JobState':'PENDING'},{'NodeList':'foreign'},{'AllocTRES':'gres/gpu=1,gres/gpu:h200=1'}):
            with self.assertRaises(AssertionError):parent.allocation_gate(dict(fields,**change),'42','owned',3449576,cutoff-2100)
        with self.assertRaises(AssertionError):parent.allocation_gate(fields,'42','owned',3449576,cutoff-2099)
        with self.assertRaises(AssertionError):pipeline.admission({'launch_cutoff':fields['EndTime']},cutoff+900-1859)
    def test_new_entries_thermal_ownership_is_not_broadened(self):
        for entry in ('h200_model_prefill_clock.py','h200_prefill_budget_replay.py','h200_prefill_budget_resident.py'):
            self.assertIn(entry,thermal.ENTRIES)
            args=['/python','/frozen/scripts/'+entry,'--gpu-uuid','GPU-owned','--output','/case/runs/a0']
            self.assertEqual(thermal.validate_target({'pid':42},args,{'SLURM_JOB_ID':'7'},10,42,'7',Path('/case'),10),42)
            self.assertFalse(thermal.target_gpu_matches(args,'GPU-foreign'))
            with self.assertRaises(AssertionError):thermal.validate_target({'pid':42},args,{'SLURM_JOB_ID':'8'},10,42,'7',Path('/case'),10)
    def test_actual_frozen_model_controller_keeps_clock_rejection_without_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);scripts=root/'frozen/scripts';scripts.mkdir(parents=True)
            (root/'analysis').mkdir();(root/'analysis/report.md').write_text('CPU fixture only\n')
            for name in ('model_clock_case.py','h200_model_prefill_clock.py','model_prefill_condition.py','h200_startup_diagnostic.py'):shutil.copyfile(HERE/name,scripts/name)
            cfg,smoke,cert=reference_fixture.Integration().fixture()
            smoke['versions']={'torch':'CPU-fixture'}
            calls=[];limits=[]
            def execute(label,cmd,timeout):
                calls.append(label);limits.append(timeout);out=Path(cmd[cmd.index('--output')+1])
                if label=='stock_full64_smoke':helper.write(out/'run.json',smoke)
                elif label.endswith('_hf'):
                    certificate=dict(cert,source_sha256=helper.sha(root/'runs/stock_full64_smoke/run.json'))
                    helper.write(out,certificate)
                elif label=='stock_model_phase_a0':
                    data=model_fixture.Controller().fixture();data['versions']=smoke['versions'];helper.write(out/'run.json',data)
                    helper.write(out/'model_prefill_clock.json',dict(status='full_model_phase_pilot_captured_pending_independent_review',
                        records=[dict(status='complete',result={'output_ids':[[42]*64]})]*6))
                monitor=root/'monitor.jsonl';monitor.write_text(json.dumps(dict(unix_ns=4,sm_clock_mhz=1250,memory_clock_mhz=3201))+'\n')
                return dict(status='complete',monitor={'source':str(monitor)})
            worker=NS(script=scripts,settings={'frozen_source_root':str(scripts.parent),'frozen_source_identity':'CPU-fixture'},
                root=root,uuid='GPU-CPU-fixture',py='/unused',execute=execute,hs=NS(verify_allocation=lambda:{'effective_launch_cutoff_unix_s':4102444800}))
            path=root/'config.json';helper.write(path,cfg)
            with patch.object(helper,'config',return_value=path),patch.object(helper,'limitation') as limitation,patch.object(publication,'journal'):
                result=case.run_model(worker)
            self.assertEqual(calls,['inventory','stock_full64_smoke','stock_full64_smoke_hf','stock_model_phase_a0'])
            self.assertEqual(limits,[180,420,660,480]);self.assertFalse(result['producer_timing_qualified'])
            self.assertEqual(result['status'],'stock_model_phase_pilot_clock_rejected');self.assertTrue(limitation.called)
            self.assertTrue((root/'results/model_phase_pilot.json').exists())

if __name__=='__main__':unittest.main()
