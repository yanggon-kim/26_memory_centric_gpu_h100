"""Synthetic statistical fixtures only; no GPU measurements or scope credit."""
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).parent))
from analyze_windows import analyze,CONDITIONS,NAMES


def clock(value=1980):return dict(passed=True,clocks={'sm_clock_mhz':dict(minimum=value,maximum=value),
    'memory_clock_mhz':dict(minimum=3201,maximum=3201)})


def fixture():
    rows=[]
    for acquisition in range(3):
        for condition in CONDITIONS:
            values={'whole_wall_ms':[1000.]*10,'whole_GPU_event_ms':[990.]*10}
            if condition in ('wall_control','event_treatment'):
                for name in NAMES:values[name+'_wall_ms']=[61. if condition=='wall_control' else 61.5]*10
            if condition!='wall_control':
                for name in NAMES:values[name+'_GPU_event_ms']=[60.6 if condition=='event_treatment' else 60.]*10
            rows.append(dict(acquisition=acquisition,condition=condition,values=values,
                strict_validation_passed=True,whole_clock=clock(),window_clocks={name:clock() for name in NAMES} if condition in ('wall_control','event_treatment') else {},
                signature={'synthetic_test_only':True},gpu_uuid='synthetic-device',source_identity='synthetic-source',job_id='synthetic-job'))
    return rows


class Analyze(unittest.TestCase):
    def result(self,rows):return analyze(rows,draws=100)

    def test_all_local_and_whole_tests_pass_without_qualifying_BW_or_coverage(self):
        result=self.result(fixture())
        self.assertEqual(result['status'],'intrusion_comparison_passed_coverage_join_pending')
        self.assertEqual(len(result['comparisons']),10)
        self.assertTrue(result['candidate_local_and_whole_intrusion_gate_passed'])
        self.assertFalse(result['actual_kernel_stream_coverage_verified'])
        self.assertFalse(result['matched_traffic_timing_qualified']);self.assertIsNone(result['clean_bandwidth_GB_s'])

    def test_missing_acquisition_or_short_trial_count_never_accepted(self):
        rows=fixture();rows.pop()
        self.assertFalse(self.result(rows)['complete_control_matrix'])
        rows=fixture();rows[0]['values']['whole_wall_ms'].pop()
        self.assertFalse(self.result(rows)['counts_gate'])

    def test_profile_rows_cannot_enter_estimator_even_with_ten_values(self):
        rows=fixture();rows[0]['profile_only']=True
        result=self.result(rows);self.assertFalse(result['counts_gate'])
        self.assertFalse(result['comparisons'])

    def test_changed_source_UUID_job_or_effective_settings_never_pooled(self):
        for key in ('source_identity','gpu_uuid','job_id','signature'):
            with self.subTest(key=key):
                rows=fixture();rows[-1][key]='different'
                result=self.result(rows);self.assertFalse(result['strict_source_output_scope_gate'])
                self.assertFalse(result['candidate_local_and_whole_intrusion_gate_passed'])
                self.assertFalse(result['comparisons'])

    def test_local_intrusion_rejected_even_when_whole_trial_is_flat(self):
        for metric in ('4_6_wall_ms','31_33_GPU_event_ms'):
            with self.subTest(metric=metric):
                rows=fixture()
                for row in rows:
                    if row['condition']=='event_treatment':row['values'][metric]=[90.]*10
                result=self.result(rows)
                self.assertEqual(result['status'],'intrusion_comparison_rejected')
                self.assertFalse(result['candidate_local_and_whole_intrusion_gate_passed'])

    def test_control_drift_clock_failure_and_pooled_clock_change_are_rejected(self):
        for mode in ('drift','endpoint','pooled'):
            with self.subTest(mode=mode):
                rows=fixture()
                if mode=='drift':rows[-1]['values']['whole_wall_ms']=[1200.]*10
                if mode=='endpoint':rows[2]['window_clocks']['4_6']['passed']=False
                if mode=='pooled':rows[-1]['whole_clock']=clock(2100)
                result=self.result(rows)
                self.assertFalse(result['candidate_local_and_whole_intrusion_gate_passed'])
                self.assertFalse(result['control_drift_gate'] if mode=='drift' else result['original_clock_gate'])


if __name__=='__main__':unittest.main(verbosity=2)
