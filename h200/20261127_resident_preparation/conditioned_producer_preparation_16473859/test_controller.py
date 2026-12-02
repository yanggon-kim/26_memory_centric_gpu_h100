import copy
import datetime as dt
from pathlib import Path
import unittest
from allocation_entrypoint import allocation_gate,pilot_gate,quant_gate,source_identity,EXPECTED_NUM
from thermal_guard import target_gpu_matches,validate_target

class Controller(unittest.TestCase):
    def fields(self):
        return dict(JobId='123',JobState='RUNNING',UserId='jkim4112(3449576)',NodeList='fixture',AllocTRES='cpu=16,gres/gpu=2,gres/gpu:h200=2',EndTime='2026-12-02T20:00:00')
    def test_current_owned_pair_with_full_budget(self):
        fields=self.fields();now=dt.datetime.fromisoformat(fields['EndTime']).timestamp()-10800
        self.assertEqual(allocation_gate(fields,'123','fixture.example',3449576,now)-now,9900)
    def test_pending_foreign_node_uid_or_device_count_rejected(self):
        for key,value in [('JobState','PENDING'),('UserId','other(1)'),('NodeList','other'),('AllocTRES','gres/gpu=4,gres/gpu:h200=4')]:
            fields=self.fields();fields[key]=value
            with self.subTest(key=key),self.assertRaises(AssertionError):allocation_gate(fields,'123','fixture.example',3449576,0)
    def test_short_actual_budget_rejected(self):
        fields=self.fields();now=dt.datetime.fromisoformat(fields['EndTime']).timestamp()-5000
        with self.assertRaisesRegex(AssertionError,'do not fit'):allocation_gate(fields,'123','fixture.example',3449576,now)
    def pilot(self):
        return dict(status='pilot_review_passed',capture_complete_and_correct=True,clock_gate_passed=True,errors=[],same_GPU_stock_before_after_drift_ratio=1.02)
    def test_only_complete_correct_clock_and_drift_pilot_expands(self):
        self.assertTrue(pilot_gate(self.pilot()))
        for key,value in [('status','pilot_partial_or_rejected'),('capture_complete_and_correct',False),('clock_gate_passed',False),('errors',['failure']),('same_GPU_stock_before_after_drift_ratio',1.051)]:
            review=self.pilot();review[key]=value
            with self.subTest(key=key):self.assertFalse(pilot_gate(review))
    def test_missing_drift_cannot_expand(self):
        review=self.pilot();review.pop('same_GPU_stock_before_after_drift_ratio');self.assertFalse(pilot_gate(review))
    def test_complete_fixed_cohort_and_margin_required(self):
        estimate=dict(all_bounds_within_existing660second_watchdog=True,required_s=3000)
        self.assertTrue(quant_gate(estimate,3120));self.assertFalse(quant_gate(estimate,3119))
        estimate['all_bounds_within_existing660second_watchdog']=False;self.assertFalse(quant_gate(estimate,10000))
    def test_declared_full_source_matches_actual_freezer(self):self.assertEqual(source_identity(),EXPECTED_NUM)

class GPUSelection(unittest.TestCase):
    def test_both_explicit_GPU_argument_forms(self):
        self.assertTrue(target_gpu_matches(['--gpu-uuid','GPU-own'],'GPU-own'))
        self.assertTrue(target_gpu_matches(['--gpu-uuid=GPU-own'],'GPU-own'))
    def test_other_GPU_missing_and_incomplete_arguments_rejected(self):
        for args in [['--gpu-uuid','GPU-other'],[],['--gpu-uuid'],['--gpu-uuid=GPU-other']]:self.assertFalse(target_gpu_matches(args,'GPU-own'))
    def test_added_native_entry_still_requires_exact_job_UID_and_case(self):
        for entry in ['h200_native_transport_probe.py','h200_native_model_pilot.py','h200_producer_timing_role.py']:
            args=['python','/frozen/'+entry,'--output','/case/runs/model','--gpu-uuid','GPU-own']
            self.assertEqual(validate_target(dict(pid=123),args,{'SLURM_JOB_ID':'45'},99,123,'45',Path('/case'),99),123)
            with self.assertRaises(AssertionError):validate_target(dict(pid=123),args,{'SLURM_JOB_ID':'other'},99,123,'45',Path('/case'),99)

if __name__=='__main__':unittest.main()
