"""CPU terminal/capture guards; no GPU execution or original-run writes."""
import argparse
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('single_recovery_finalizer',HERE/'finalize.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)

class CloseoutGuards(unittest.TestCase):
    def raw(self,state='COMPLETED',devices=1):
        return '\n'.join('|'.join([name,state,'0:0','2026-12-15T00:00:00','2026-12-15T00:30:00','1800',
            f'cpu=8,gres/gpu={devices},gres/gpu:h200={devices}']) for name in [M.JOB,M.JOB+'.batch',M.JOB+'.extern',M.JOB+'.0'])

    def cohort(self):
        traffic=dict(records=[dict(acquisition=a,condition=c,status='physical_capture_passed_pending_external_review',report_sha256='fixture') for a in range(3) for c in ('whole','chunk4096')])
        worker=dict(status='prefill_physical_complete_pending_external_review',numerical_cleanup=dict(cleanup_complete=True),thermal_block=None)
        return traffic,worker

    def test_actual_one_gpu_hours_not_prior_two_gpu_charge(self):
        accounting=M.terminal_accounting(self.raw())
        self.assertEqual(accounting['allocated_gpu_hours'],.5)
        self.assertEqual(accounting['allocated_gpu_count'],1)

    def test_live_parent_or_step_duplicate_and_missing_parent_rejected(self):
        raw=self.raw()
        for bad in [self.raw('PENDING'),raw.replace('COMPLETED','RUNNING',1),
                    raw.replace(M.JOB+'.0|COMPLETED',M.JOB+'.0|RUNNING'),raw+'\n'+raw.splitlines()[0],
                    '\n'.join(raw.splitlines()[1:])]:
            with self.subTest(raw=bad),self.assertRaises((AssertionError,ValueError)):M.terminal_accounting(bad)

    def test_failed_and_preempted_are_recordable_terminal_not_scientific_pass(self):
        for state in ['FAILED','PREEMPTED','TIMEOUT']:
            accounting=M.terminal_accounting(self.raw(state))
            self.assertEqual(accounting['state'],state)
            self.assertEqual(accounting['preempted'],state=='PREEMPTED')

    def test_wrong_gpu_count_or_truncated_columns_rejected(self):
        for raw in [self.raw(devices=2),'17172525|COMPLETED|0:0']:
            with self.assertRaises((AssertionError,ValueError)):M.terminal_accounting(raw)

    def test_six_complete_arms_still_require_external_scientific_review(self):
        result=M.case_disposition(*self.cohort())
        self.assertTrue(result['capture_complete'])
        self.assertFalse(result['independent_review_complete'])
        self.assertFalse(result['serving_qualified']);self.assertIsNone(result['bandwidth_GB_s'])

    def test_partial_failed_no_capture_and_bad_cleanup_never_count_complete(self):
        traffic,worker=self.cohort()
        self.assertFalse(M.case_disposition(None,worker)['capture_complete'])
        traffic['records'].pop();self.assertFalse(M.case_disposition(traffic,worker)['capture_complete'])
        traffic,worker=self.cohort();worker['numerical_cleanup']['cleanup_complete']=False
        self.assertFalse(M.case_disposition(traffic,worker)['capture_complete'])
        traffic,worker=self.cohort();worker['thermal_block']={'reason':'fixture'}
        self.assertFalse(M.case_disposition(traffic,worker)['capture_complete'])

    def test_duplicate_or_foreign_condition_rejected(self):
        traffic,worker=self.cohort();traffic['records'].append(traffic['records'][0])
        with self.assertRaises(AssertionError):M.case_disposition(traffic,worker)
        traffic,worker=self.cohort();traffic['records'][0]['condition']='chunk1024'
        with self.assertRaises(AssertionError):M.case_disposition(traffic,worker)

    def test_cleanup_false_or_live_writers_rejected(self):
        for cleanup in [dict(cleanup_complete=False),dict(cleanup_complete=True,remaining_live_pids=[123])]:
            with self.assertRaises(AssertionError):M.stopped(dict(cleanup=cleanup))
        M.stopped(dict(cleanup=dict(cleanup_complete=True,remaining_live_pids=[])))

    def test_pending_live_check_stops_before_plan_or_metadata_writes(self):
        stream=io.StringIO()
        with patch.object(M.subprocess,'check_output',return_value=self.raw('PENDING')), \
             patch.object(M,'plan',side_effect=AssertionError('must not read run inputs')) as plan,contextlib.redirect_stdout(stream):
            M.main(argparse.Namespace(check_only=True))
        plan.assert_not_called()
        self.assertEqual(json.loads(stream.getvalue())['status'],'not_terminal_no_run_reads_or_writes')

if __name__=='__main__':unittest.main(verbosity=2)
